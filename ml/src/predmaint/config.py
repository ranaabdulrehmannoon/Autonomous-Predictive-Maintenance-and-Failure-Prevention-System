"""Runtime configuration for the ML package, read from the environment.

Every setting uses the ``PDM_`` prefix and may also be placed in the ``.env``
file at the repository root. Real environment variables win over ``.env``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from predmaint.mlops.criteria import AcceptanceCriteria, DriftThresholds

_ROOT_MARKERS = ("pyproject.toml", "ml")


def find_project_root(start: Path | None = None) -> Path:
    """Return the monorepo root, searching upwards from ``start`` (default: cwd).

    The root is the first directory containing both ``pyproject.toml`` and the
    ``ml`` directory. Falls back to ``start`` itself so the tooling still works
    when the package is used outside the repository.
    """
    origin = (start or Path.cwd()).resolve()
    for candidate in (origin, *origin.parents):
        if all((candidate / marker).exists() for marker in _ROOT_MARKERS):
            return candidate
    return origin


class Settings(BaseSettings):
    """Settings for dataset tooling. See ``.env.example`` for documentation."""

    model_config = SettingsConfigDict(env_prefix="PDM_", extra="ignore")

    project_root: Path = Field(default_factory=find_project_root)
    datasets_dir: Path = Path("datasets")
    artifacts_dir: Path = Path("ml/artifacts")
    """Root of trained-model artifacts (the model registry lives in ``registry/``)."""
    reports_dir: Path = Path("reports")
    download_timeout_seconds: float = Field(default=60.0, gt=0)
    download_max_retries: int = Field(default=5, ge=0, le=20)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- MLOps ---
    mlflow_tracking_uri: str | None = None
    """MLflow tracking server, e.g. ``http://127.0.0.1:5000``. Unset: training
    and evaluation still work and are recorded in the local registry, but
    nothing is sent to MLflow."""
    mlflow_experiment_prefix: str = Field(default="predmaint", pattern=r"^[A-Za-z0-9_.-]{1,40}$")
    mlflow_timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    mlops_acceptance: AcceptanceCriteria = AcceptanceCriteria()
    """Criteria a candidate model must meet before promotion (JSON)."""
    mlops_auto_promote: bool = False
    """Promote a retrained candidate automatically when it passes every
    acceptance check. Off by default: an engineer promotes after review."""
    drift_thresholds: DriftThresholds = DriftThresholds()

    @model_validator(mode="after")
    def _resolve_paths(self) -> Settings:
        self.project_root = self.project_root.resolve()
        for name in ("datasets_dir", "artifacts_dir", "reports_dir"):
            path: Path = getattr(self, name)
            if not path.is_absolute():
                path = self.project_root / path
            setattr(self, name, path.resolve())
        return self

    @property
    def registry_dir(self) -> Path:
        """Versioned trained models, one sub-directory per task."""
        return self.artifacts_dir / "registry"

    @property
    def drift_dir(self) -> Path:
        """Reference distributions of training data, one file per dataset version."""
        return self.artifacts_dir / "drift"

    @property
    def raw_dir(self) -> Path:
        """Immutable original dataset files, one sub-directory per dataset."""
        return self.datasets_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        """Derived data produced by preprocessing pipelines."""
        return self.datasets_dir / "processed"


def load_settings(project_root: Path | None = None) -> Settings:
    """Build settings from the environment plus ``<project_root>/.env``."""
    root = project_root or find_project_root()
    return Settings(_env_file=root / ".env", _env_file_encoding="utf-8")  # type: ignore[call-arg]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide cached settings."""
    return load_settings()
