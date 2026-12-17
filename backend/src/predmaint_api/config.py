"""API configuration, read from the environment and the repository ``.env`` file.

API-specific settings use the ``PDM_API_`` prefix. The database connection
reuses the ``POSTGRES_*`` variables that configure the Docker Compose service,
so there is one source of truth for credentials.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

from predmaint.config import find_project_root
from predmaint_api.db.enums import EventType
from predmaint_api.services.automation_policy import AutomationPolicy
from predmaint_api.services.mlops_policy import PerformancePolicy, RetrainPolicy
from predmaint_api.services.monitoring import (
    DEFAULT_SENSOR_LIMITS,
    ChannelLimit,
    InferencePolicy,
)

RiskName = Literal["warning", "high", "critical"]


class DatabaseSettings(BaseSettings):
    """How to reach PostgreSQL. Enough on its own to run migrations."""

    model_config = SettingsConfigDict(env_prefix="PDM_API_", extra="ignore", populate_by_name=True)

    project_root: Path = Field(default_factory=find_project_root)
    database_url: str | None = None
    """Full SQLAlchemy URL. When unset it is built from the POSTGRES_* variables."""
    postgres_user: str | None = Field(default=None, validation_alias=AliasChoices("POSTGRES_USER"))
    postgres_password: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("POSTGRES_PASSWORD")
    )
    postgres_db: str | None = Field(default=None, validation_alias=AliasChoices("POSTGRES_DB"))
    postgres_host: str = Field(default="127.0.0.1", validation_alias=AliasChoices("POSTGRES_HOST"))
    postgres_port: int = Field(default=5432, validation_alias=AliasChoices("POSTGRES_PORT"))
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=10, ge=0, le=100)

    @property
    def sqlalchemy_url(self) -> URL | str:
        """Connection URL for the psycopg 3 driver."""
        if self.database_url:
            return self.database_url
        missing = [
            name
            for name, value in (
                ("POSTGRES_USER", self.postgres_user),
                ("POSTGRES_PASSWORD", self.postgres_password),
                ("POSTGRES_DB", self.postgres_db),
            )
            if not value
        ]
        if missing:
            raise ValueError(
                f"Database is not configured: set {', '.join(missing)} or PDM_API_DATABASE_URL"
            )
        assert self.postgres_password is not None
        return URL.create(
            "postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


class ApiSettings(DatabaseSettings):
    """Settings of the API service. See ``.env.example`` for documentation."""

    environment: Literal["development", "test", "production"] = "development"

    # --- Authentication -------------------------------------------------------
    jwt_secret: SecretStr
    """Signing key of access tokens. Required; at least 32 characters."""
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    access_token_expire_minutes: int = Field(default=30, ge=1, le=24 * 60)
    allow_registration: bool = True
    """Self-registration creates viewer accounts. Disable to make accounts admin-created only."""

    # --- HTTP -----------------------------------------------------------------
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
    ]
    max_request_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    """Largest accepted request body (by declared Content-Length)."""
    rate_limit_enabled: bool = True
    auth_rate_limit_per_minute: int = Field(default=10, ge=1)
    """Login and registration attempts per client address per minute."""
    prediction_rate_limit_per_minute: int = Field(default=120, ge=1)
    """Model inference requests per user per minute."""

    # --- Behaviour ------------------------------------------------------------
    auto_ticket_min_risk: RiskName = "high"
    """Lowest assessed risk level that opens a maintenance ticket automatically."""
    auto_ticket_due_hours_critical: int = Field(default=24, ge=1)
    auto_ticket_due_hours_high: int = Field(default=72, ge=1)
    auto_ticket_due_hours_warning: int = Field(default=168, ge=1)
    warm_models_on_startup: bool = False
    """Load every model at startup so the first prediction request is fast."""

    # --- Streaming ------------------------------------------------------------
    stream_assess_every_n_readings: int = Field(default=10, ge=1)
    """Run the snapshot models on every n-th reading of a machine."""
    stream_rul_every_n_cycles: int = Field(default=5, ge=1)
    """Run the RUL model on every n-th engine cycle."""
    stream_rul_min_cycles: int = Field(default=30, ge=1)
    """Engine cycles needed before RUL is estimated (the model's input window)."""
    stream_min_readings_between_inference: int = Field(default=3, ge=1)
    """Cool-down between model runs, whatever triggers fire."""
    stream_change_trigger_sigma: float = Field(default=4.0, ge=0)
    """Run the models early when an input jumps this many standard deviations; 0 disables."""
    stream_predict_failure: bool = True
    stream_detect_anomaly: bool = True
    stream_predict_rul: bool = True
    stream_update_health: bool = True
    """Turn stream results into health assessments (risk level, events, tickets)."""
    stream_ticket_on_limit_alarm: bool = True
    """Open or escalate the automatic ticket when a sensor limit reaches alarm level."""
    stream_max_consecutive_errors: int = Field(default=25, ge=1)
    """Close an ingestion connection after this many invalid messages in a row."""
    stream_subscriber_queue_size: int = Field(default=500, ge=1)
    """Events buffered per event subscriber before the oldest are dropped."""
    sensor_limits: list[ChannelLimit] = Field(default_factory=lambda: list(DEFAULT_SENSOR_LIMITS))
    """Warning and alarm thresholds for monitored channels (JSON list)."""

    # --- Automation (n8n) ----------------------------------------------------
    automation_enabled: bool = False
    """Queue machine events in the outbox and deliver them to the workflow engine."""
    automation_ticket_mode: Literal["api", "n8n"] = "api"
    """Who opens maintenance tickets for risky machines. ``api``: the API itself, as
    soon as an assessment or a sensor alarm calls for it. ``n8n``: the workflow
    engine, through the automation endpoints and the risk policy (the API then
    opens none itself)."""
    automation_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("PDM_API_AUTOMATION_API_KEY", "AUTOMATION_API_KEY"),
    )
    """Shared secret the workflow engine sends in ``X-Automation-Key``. Required to
    use the automation endpoints; at least 32 characters."""
    automation_webhook_url: str | None = None
    """Where machine events are delivered, for example
    ``http://127.0.0.1:5678/webhook/predmaint/machine-event``."""
    automation_webhook_secret: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "PDM_API_AUTOMATION_WEBHOOK_SECRET", "AUTOMATION_WEBHOOK_SECRET"
        ),
    )
    """HMAC-SHA256 key that signs every delivery; at least 32 characters."""
    automation_event_types: list[EventType] = Field(
        default_factory=lambda: [
            EventType.HEALTH_CHANGED,
            EventType.CRITICAL_FAILURE_PREDICTED,
            EventType.ANOMALY_DETECTED,
            EventType.SENSOR_LIMIT_EXCEEDED,
        ]
    )
    """Machine events that are delivered to the workflow engine."""
    automation_policy: AutomationPolicy = Field(default_factory=AutomationPolicy)
    """Risk-level actions, planning rules and reminder window (JSON)."""
    automation_dispatch_in_process: bool = True
    """Run the outbox delivery loop inside the API process."""
    automation_dispatch_interval_seconds: float = Field(default=5.0, gt=0, le=300)
    """Fallback poll for due retries; new events are delivered as soon as they commit."""
    automation_delivery_timeout_seconds: float = Field(default=60.0, gt=0, le=300)
    """How long a delivery may take. Longer than the workflow's own retries (3 tries per
    backend call and per notification channel), so n8n answers before the API gives up."""
    automation_max_attempts: int = Field(default=10, ge=1, le=100)
    """Delivery attempts before an event is marked dead (an admin can retry it)."""
    automation_retry_base_seconds: float = Field(default=5.0, gt=0)
    automation_retry_max_seconds: float = Field(default=900.0, gt=0)
    """Exponential backoff between delivery attempts: base * 2^(attempt-1), capped."""

    # --- Observability --------------------------------------------------------
    metrics_enabled: bool = True
    """Serve Prometheus metrics at GET /metrics (no secrets; counts and timings only)."""

    # --- MLOps ----------------------------------------------------------------
    # MLflow, acceptance criteria, automatic promotion and drift thresholds are
    # settings of the ML package (PDM_MLFLOW_*, PDM_MLOPS_*, PDM_DRIFT_*).
    mlops_mlflow_ui_url: str | None = None
    """MLflow address as seen from a browser (the dashboard links to it). Defaults to
    the tracking URI, which inside Docker is an internal host name."""
    mlops_monitor_enabled: bool = False
    """Run scheduled drift checks (and the retraining policy) inside the API."""
    mlops_drift_interval_minutes: float = Field(default=60.0, ge=1, le=10_080)
    mlops_drift_window_hours: float = Field(default=24.0, gt=0, le=24 * 90)
    """Readings from this window are compared with the training reference."""
    mlops_drift_max_readings: int = Field(default=20_000, ge=100, le=500_000)
    """Most recent readings per scope used by one check (bounds its cost)."""
    mlops_retraining_enabled: bool = True
    """Allow retraining runs (started by an admin or by the policy)."""
    mlops_retraining_timeout_minutes: float = Field(default=180.0, ge=1, le=24 * 60)
    mlops_retrain_policy: RetrainPolicy = Field(default_factory=RetrainPolicy)
    mlops_performance: PerformancePolicy = Field(default_factory=PerformancePolicy)

    # --- Logging --------------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True

    @field_validator("jwt_secret")
    @classmethod
    def _strong_secret(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value()) < 32:
            raise ValueError("PDM_API_JWT_SECRET must be at least 32 characters long")
        return value

    @field_validator("automation_api_key", "automation_webhook_secret", mode="before")
    @classmethod
    def _empty_means_unset(cls, value: object) -> object:
        # `.env.example` ships these empty: an empty value means "not configured".
        return None if value == "" else value

    @field_validator("automation_api_key", "automation_webhook_secret")
    @classmethod
    def _strong_automation_secret(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and len(value.get_secret_value()) < 32:
            raise ValueError("automation secrets must be at least 32 characters long")
        return value

    @property
    def automation_delivery_configured(self) -> bool:
        return bool(
            self.automation_enabled
            and self.automation_webhook_url
            and self.automation_webhook_secret is not None
        )

    @property
    def inference_policy(self) -> InferencePolicy:
        return InferencePolicy(
            predict_failure=self.stream_predict_failure,
            detect_anomaly=self.stream_detect_anomaly,
            predict_rul=self.stream_predict_rul,
            update_health=self.stream_update_health,
            assess_every_n_readings=self.stream_assess_every_n_readings,
            rul_every_n_cycles=self.stream_rul_every_n_cycles,
            rul_min_cycles=self.stream_rul_min_cycles,
            min_readings_between_inference=self.stream_min_readings_between_inference,
            change_trigger_sigma=self.stream_change_trigger_sigma,
        )

    def due_hours_for(self, risk: str) -> int:
        return {
            "critical": self.auto_ticket_due_hours_critical,
            "high": self.auto_ticket_due_hours_high,
        }.get(risk, self.auto_ticket_due_hours_warning)


def load_api_settings(project_root: Path | None = None) -> ApiSettings:
    """Build settings from the environment plus ``<project_root>/.env``."""
    root = project_root or find_project_root()
    return ApiSettings(_env_file=root / ".env", _env_file_encoding="utf-8")  # type: ignore[call-arg]


def load_database_settings(project_root: Path | None = None) -> DatabaseSettings:
    """Database settings only; does not require the API secrets."""
    root = project_root or find_project_root()
    return DatabaseSettings(_env_file=root / ".env", _env_file_encoding="utf-8")  # type: ignore[call-arg]


@lru_cache(maxsize=1)
def get_api_settings() -> ApiSettings:
    """Process-wide cached settings."""
    return load_api_settings()
