"""Structured, validated Pydantic schemas for the Predictive Maintenance inference engine.

Risk categories are explicitly configurable via :class:`RiskThresholds`.
Instantaneous failure probability (from AI4I snapshot classification) and
Remaining Useful Life in operating cycles (from NASA C-MAPSS run-to-failure
degradation models) are kept strictly distinct and never equated.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RiskLevel = Literal["healthy", "warning", "high", "critical"]

RISK_ORDER: dict[RiskLevel, int] = {
    "healthy": 0,
    "warning": 1,
    "high": 2,
    "critical": 3,
}


class RiskThresholds(BaseModel):
    """Configurable operating thresholds mapping continuous model outputs to discrete risk tiers.

    Attributes:
        failure_prob_warning: Probability above which a machine enters ``warning`` risk.
        failure_prob_high: Probability above which a machine enters ``high`` risk (if ``None``,
            defaults to the classifier's validation-tuned operating threshold).
        failure_prob_critical: Probability above which a machine enters ``critical`` risk.
        anomaly_score_threshold: Optional override for the Isolation Forest normalized anomaly
            threshold (if ``None``, uses the detector's calibrated quantile threshold).
        rul_warning_cycles: Predicted RUL (cycles) at or below which an engine enters ``warning``.
        rul_high_cycles: Predicted RUL (cycles) at or below which an engine enters ``high`` risk.
        rul_critical_cycles: Predicted RUL (cycles) at or below which an engine enters ``critical``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    failure_prob_warning: float = Field(default=0.25, ge=0.0, le=1.0)
    failure_prob_high: float | None = Field(default=None, ge=0.0, le=1.0)
    failure_prob_critical: float = Field(default=0.75, ge=0.0, le=1.0)
    anomaly_score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    rul_warning_cycles: float = Field(default=75.0, gt=0.0)
    rul_high_cycles: float = Field(default=45.0, gt=0.0)
    rul_critical_cycles: float = Field(default=20.0, gt=0.0)

    def classify_failure_probability(
        self,
        probability: float,
        tuned_threshold: float,
    ) -> RiskLevel:
        """Map a predicted failure probability in ``[0, 1]`` to a discrete :data:`RiskLevel`."""
        high_cutoff = (
            self.failure_prob_high if self.failure_prob_high is not None else tuned_threshold
        )
        warn_cutoff = min(self.failure_prob_warning, high_cutoff * 0.65)
        crit_cutoff = max(self.failure_prob_critical, high_cutoff)
        if probability >= crit_cutoff:
            return "critical"
        if probability >= high_cutoff:
            return "high"
        if probability >= warn_cutoff:
            return "warning"
        return "healthy"

    def classify_rul_cycles(self, predicted_rul: float) -> RiskLevel:
        """Map a predicted Remaining Useful Life (cycles) to a discrete :data:`RiskLevel`."""
        if predicted_rul <= self.rul_critical_cycles:
            return "critical"
        if predicted_rul <= self.rul_high_cycles:
            return "high"
        if predicted_rul <= self.rul_warning_cycles:
            return "warning"
        return "healthy"


class FeatureFactor(BaseModel):
    """Single top-contributing feature explanation attached to a prediction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature: str
    description: str
    attribution: float
    abs_attribution: float = Field(ge=0.0)
    direction: str
    feature_value: float


class AnomalyDeviationFactor(BaseModel):
    """Single deviating feature contributing to an Isolation Forest anomaly score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature: str
    description: str
    abs_z_score: float = Field(ge=0.0)
    signed_z_score: float
    feature_value: float


class FailurePredictionResult(BaseModel):
    """Validated output of :func:`predmaint.inference.predict_failure_probability`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Literal["ai4i_failure_classification"] = "ai4i_failure_classification"
    failure_probability: float = Field(ge=0.0, le=1.0)
    is_failure_predicted: bool
    decision_threshold: float = Field(ge=0.0, le=1.0)
    risk_level: RiskLevel
    model_family: str
    imbalance_strategy: str
    model_version: str
    dataset_version: str
    top_factors: list[FeatureFactor]
    explainability_note: str


class AnomalyDetectionResult(BaseModel):
    """Validated output of :func:`predmaint.inference.detect_anomaly`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Literal["ai4i_anomaly_detection"] = "ai4i_anomaly_detection"
    anomaly_score: float = Field(ge=0.0, le=1.0)
    is_anomaly: bool
    anomaly_threshold: float = Field(ge=0.0, le=1.0)
    model_family: Literal["isolation_forest"] = "isolation_forest"
    model_version: str
    dataset_version: str
    top_deviating_features: list[AnomalyDeviationFactor]
    interpretation_note: str


class RulPredictionResult(BaseModel):
    """Validated output of :func:`predmaint.inference.predict_remaining_useful_life`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Literal["cmapss_rul_regression"] = "cmapss_rul_regression"
    subset: str
    unit_id: int = Field(ge=1)
    observed_cycles: int = Field(ge=1)
    predicted_rul_cycles: float = Field(ge=0.0)
    rul_upper_cap: int = Field(ge=1)
    risk_level: RiskLevel
    model_family: str
    model_version: str
    dataset_version: str
    top_factors: list[FeatureFactor]
    explainability_note: str


class MachineHealthAssessment(BaseModel):
    """Unified health assessment output of :func:`predmaint.inference.predict_machine_health`.

    Never conflates instantaneous failure probability (dimensionless probability in ``[0, 1]``)
    with Remaining Useful Life (future operating cycles until exhaustion).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    assessment_mode: Literal["ai4i_snapshot", "cmapss_degradation", "combined"]
    overall_risk_level: RiskLevel
    recommended_action: str
    failure_prediction: FailurePredictionResult | None = None
    anomaly_detection: AnomalyDetectionResult | None = None
    rul_prediction: RulPredictionResult | None = None
    methodology_note: str
