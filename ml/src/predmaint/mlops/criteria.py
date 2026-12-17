"""Configurable thresholds: when a candidate model is acceptable, and what counts as drift.

Both are plain Pydantic models so they can be set as JSON in the environment
(``PDM_MLOPS_ACCEPTANCE`` and ``PDM_DRIFT_THRESHOLDS``), recorded verbatim with
every evaluation or drift report, and validated before use.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Criteria(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ClassificationCriteria(_Criteria):
    """Failure classifier (and the anomaly detector in the same bundle).

    Absolute minimums apply to every candidate, including the first model of a
    task. Maximum drops apply when there is a production model to compare with;
    a candidate may be slightly worse on one metric (within the tolerance) but
    never worse by more.
    """

    min_pr_auc: float = Field(default=0.70, ge=0, le=1)
    min_recall: float = Field(default=0.60, ge=0, le=1)
    min_precision: float = Field(default=0.50, ge=0, le=1)
    max_pr_auc_drop: float = Field(default=0.01, ge=0, le=1)
    max_recall_drop: float = Field(default=0.03, ge=0, le=1)
    max_f1_drop: float = Field(default=0.02, ge=0, le=1)
    max_anomaly_auroc_drop: float = Field(default=0.03, ge=0, le=1)
    min_positive_samples: int = Field(default=20, ge=1)
    """The benchmark must contain at least this many failures, or no verdict is given."""


class RulCriteria(_Criteria):
    """Remaining-useful-life models (errors in cycles; lower is better)."""

    max_rmse: float = Field(default=25.0, gt=0)
    max_rmse_increase: float = Field(default=0.02, ge=0)
    """Allowed relative RMSE increase over production (0.02 = 2 %)."""
    max_mae_increase: float = Field(default=0.03, ge=0)
    max_critical_rmse_increase: float = Field(default=0.10, ge=0)
    """Allowed relative increase of RMSE on engines with true RUL <= 30 cycles,
    where an error matters most."""
    min_engines: int = Field(default=50, ge=1)


class AcceptanceCriteria(_Criteria):
    """Everything a candidate must pass before it may be promoted."""

    classification: ClassificationCriteria = ClassificationCriteria()
    rul: RulCriteria = RulCriteria()
    max_evaluation_age_hours: float = Field(default=168.0, gt=0)
    """An evaluation older than this no longer authorises a promotion."""


class DriftThresholds(_Criteria):
    """When a feature's production distribution counts as drifted.

    Population Stability Index (PSI) over reference quantile bins:
    below ``psi_warning`` is stable, from ``psi_warning`` a moderate shift, from
    ``psi_drift`` a significant shift (the conventional 0.1 / 0.25 bands).

    Two-sample Kolmogorov-Smirnov test: with thousands of readings even a
    negligible difference is "significant", so a p-value below ``ks_alpha``
    only counts together with an effect size (the KS statistic, the largest
    gap between the two cumulative distributions) of at least
    ``ks_warning_statistic`` / ``ks_drift_statistic``.
    """

    psi_warning: float = Field(default=0.10, gt=0)
    psi_drift: float = Field(default=0.25, gt=0)
    ks_alpha: float = Field(default=0.01, gt=0, lt=1)
    ks_warning_statistic: float = Field(default=0.10, gt=0, le=1)
    ks_drift_statistic: float = Field(default=0.20, gt=0, le=1)
    min_samples: int = Field(default=100, ge=10)
    """Fewer production values than this: no verdict (insufficient data)."""

    @model_validator(mode="after")
    def _ordered(self) -> DriftThresholds:
        if self.psi_warning >= self.psi_drift:
            raise ValueError("psi_warning must be below psi_drift")
        if self.ks_warning_statistic >= self.ks_drift_statistic:
            raise ValueError("ks_warning_statistic must be below ks_drift_statistic")
        return self
