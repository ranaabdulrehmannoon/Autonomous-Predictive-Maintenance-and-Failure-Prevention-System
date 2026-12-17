"""Request and response bodies of the MLOps endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from predmaint_api.db.enums import (
    DriftStatus,
    LabelOrigin,
    RetrainingOutcome,
    RetrainingStatus,
    RetrainingTrigger,
)
from predmaint_api.schemas.common import ApiModel, InputModel, UtcDatetime

TASK_PATTERN = r"^(ai4i|cmapss_fd00[1-4])$"
VERSION_PATTERN = r"^[0-9a-f]{12}$"


class MlflowStatusOut(ApiModel):
    configured: bool
    reachable: bool
    uri: str | None
    ui_url: str | None = None
    error: str | None = None


class EvaluationSummaryOut(ApiModel):
    evaluation_id: str
    created_at: datetime
    passed: bool
    baseline: str | None
    failed_checks: list[str]


class LifecycleEventOut(ApiModel):
    action: Literal["baseline", "bootstrap", "promote", "rollback"]
    version: str
    previous: str | None
    at: datetime
    actor: str
    reason: str
    evaluation_id: str | None


class ModelVersionStageOut(ApiModel):
    version: str
    stage: Literal["production", "retired", "candidate", "rejected"]
    created_at: datetime | None
    selected_model: str | None
    dataset_version: str | None
    ok: bool
    problems: list[str]
    is_production: bool
    was_production: bool
    test_metrics: dict[str, Any]
    latest_evaluation: EvaluationSummaryOut | None


class TaskLifecycleOut(ApiModel):
    task: str
    managed: bool
    """False for a registry that predates lifecycle management (serves LATEST)."""
    production: str | None
    rollback_target: str | None
    versions: list[ModelVersionStageOut]
    history: list[LifecycleEventOut]


class EvaluationCheckOut(ApiModel):
    name: str
    passed: bool
    detail: str
    candidate: float | None
    baseline: float | None
    limit: float | None


class EvaluationOut(ApiModel):
    evaluation_id: str
    task: str
    created_at: datetime
    actor: str
    candidate: dict[str, Any]
    baseline: dict[str, Any] | None
    benchmark: dict[str, Any]
    metrics: dict[str, Any]
    criteria: dict[str, Any]
    checks: list[EvaluationCheckOut]
    passed: bool
    mlflow_run_id: str | None
    tags: dict[str, str] = Field(default_factory=dict)


class EvaluateIn(InputModel):
    version: str = Field(pattern=VERSION_PATTERN)


class PromoteIn(InputModel):
    version: str = Field(pattern=VERSION_PATTERN)
    reason: str = Field(min_length=5, max_length=500)
    evaluation_id: str | None = Field(default=None, max_length=100)


class RollbackIn(InputModel):
    to: str | None = Field(default=None, pattern=VERSION_PATTERN)
    """Earlier production version (default: the one before the current)."""
    reason: str = Field(min_length=5, max_length=500)


class LifecycleChangeOut(ApiModel):
    task: str
    event: LifecycleEventOut
    mlflow_synced: bool
    mlflow_error: str | None = None


class ExperimentRunOut(ApiModel):
    run_id: str
    experiment: str | None
    name: str | None
    status: str
    start_time: datetime | None
    end_time: datetime | None
    task: str | None
    model_version: str | None
    role: str | None
    metrics: dict[str, float]
    tags: dict[str, str]


class DriftFeatureBrief(ApiModel):
    status: DriftStatus
    n: int
    psi: float | None = None
    ks_statistic: float | None = None
    ks_pvalue: float | None = None
    mean_shift_std: float | None = None


class DriftReportBrief(ApiModel):
    id: int
    created_at: datetime
    scope: str
    status: DriftStatus
    model_version: str | None
    dataset_version: str | None
    window_start: datetime
    window_end: datetime
    samples: int
    machine_count: int
    data_origins: dict[str, Any]
    drifted_features: list[str]
    feature_summary: dict[str, DriftFeatureBrief]
    auxiliary_status: str | None
    recommendation: dict[str, Any]
    triggered_by: str
    machine_filter: list[int] | None


class DriftReportOut(DriftReportBrief):
    features: dict[str, Any]
    auxiliary: dict[str, Any]
    thresholds: dict[str, Any]


class DriftCheckIn(InputModel):
    scope: str | None = Field(default=None, pattern=TASK_PATTERN)
    """One model task; every task with a production model when omitted."""
    machine_ids: list[int] | None = Field(default=None, min_length=1, max_length=200)
    """Only readings of these machines (for example to check one line)."""
    window_hours: float | None = Field(default=None, gt=0, le=24 * 90)


class BaselineIn(InputModel):
    scope: Literal["ai4i"] = "ai4i"
    window_hours: float | None = Field(default=None, gt=0, le=24 * 90)
    machine_ids: list[int] | None = Field(default=None, min_length=1, max_length=200)


class BaselineOut(ApiModel):
    id: int
    created_at: datetime
    scope: str
    window_start: datetime
    window_end: datetime
    samples: int
    channels: list[str]


class OutcomeIn(InputModel):
    failure_prediction_id: int = Field(gt=0)
    failure_occurred: bool
    failure_mode: Literal["twf", "hdf", "pwf", "osf", "rnf"] | None = None
    """AI4I failure mode, when known: tool wear, heat dissipation, power, overstrain, random."""
    observed_at: UtcDatetime | None = None
    notes: str | None = Field(default=None, max_length=2000)


class OutcomeOut(ApiModel):
    id: int
    machine_id: int
    failure_prediction_id: int
    failure_occurred: bool
    failure_mode: str | None
    label_origin: LabelOrigin
    observed_at: datetime
    notes: str | None
    recorded_by_id: int | None
    created_at: datetime
    predicted_failure: bool
    failure_probability: float
    model_version: str


class ClassificationPerformanceOut(ApiModel):
    task: str
    model_version: str
    label_origin: str
    status: Literal["evaluated", "insufficient_ground_truth"]
    labels: int
    failures: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float | None
    recall: float | None
    f1: float | None
    reference: dict[str, Any]
    """The model's metrics on its held-out test set at training time."""
    degraded: bool | None
    """None when there is not enough ground truth for a verdict."""
    detail: str


class RulPerformanceOut(ApiModel):
    task: str
    model_version: str
    status: Literal["evaluated", "insufficient_ground_truth"]
    points: int
    engines: int
    held_out_points: int
    mae: float | None
    rmse: float | None
    held_out_mae: float | None
    held_out_rmse: float | None
    reference: dict[str, Any]
    degraded: bool | None
    detail: str


class PerformanceOut(ApiModel):
    window_days: float | None
    classification: list[ClassificationPerformanceOut]
    rul: list[RulPerformanceOut]
    note: str


class RetrainingIn(InputModel):
    task: str = Field(pattern=TASK_PATTERN)
    reason: str = Field(min_length=5, max_length=500)
    include_labels: bool = True
    """AI4I: add the validated labelled outcomes recorded so far."""
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    """Configuration overrides, e.g. {"lstm": {"epochs": 40}}."""
    run_now: bool = False
    """Execute the retraining synchronously in this request instead of queuing it."""


class RetrainingRunOut(ApiModel):
    id: int
    task: str
    trigger: RetrainingTrigger
    status: RetrainingStatus
    outcome: RetrainingOutcome | None
    reason: str
    overrides: dict[str, Any]
    snapshot_id: str | None
    data_validation: dict[str, Any]
    baseline_version: str | None
    candidate_version: str | None
    evaluation_id: str | None
    report: dict[str, Any]
    log_tail: str | None
    error: str | None
    requested_by_id: int | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class TaskOverviewOut(ApiModel):
    task: str
    managed: bool
    production_version: str | None
    selected_model: str | None
    trained_at: datetime | None
    test_metrics: dict[str, Any]
    latest_version: str | None
    latest_trained_at: datetime | None
    candidates: int
    rejected: int
    latest_evaluation: EvaluationSummaryOut | None
    last_change: LifecycleEventOut | None
    last_retraining: RetrainingRunOut | None
    drift: DriftReportBrief | None


class MlopsOverviewOut(ApiModel):
    tasks: list[TaskOverviewOut]
    mlflow: MlflowStatusOut
    monitor_enabled: bool
    drift_interval_minutes: float
    drift_window_hours: float
    auto_promote: bool
    retraining_enabled: bool
    retrain_policy: dict[str, Any]
    acceptance: dict[str, Any]
    drift_thresholds: dict[str, Any]
    last_drift_check: datetime | None
    last_retraining: datetime | None
