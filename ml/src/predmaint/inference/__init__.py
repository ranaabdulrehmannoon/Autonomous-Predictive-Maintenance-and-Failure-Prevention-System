"""Inference engine: failure probability, anomaly detection, RUL, and health assessment."""

from predmaint.inference.engine import (
    InferenceInputError,
    clear_inference_cache,
    detect_anomaly,
    predict_failure_probability,
    predict_machine_health,
    predict_remaining_useful_life,
    score_ai4i_batch,
    score_rul_batch,
)
from predmaint.inference.schemas import (
    AnomalyDetectionResult,
    AnomalyDeviationFactor,
    FailurePredictionResult,
    FeatureFactor,
    MachineHealthAssessment,
    RiskLevel,
    RiskThresholds,
    RulPredictionResult,
)

__all__ = [
    "AnomalyDetectionResult",
    "AnomalyDeviationFactor",
    "FailurePredictionResult",
    "FeatureFactor",
    "InferenceInputError",
    "MachineHealthAssessment",
    "RiskLevel",
    "RiskThresholds",
    "RulPredictionResult",
    "clear_inference_cache",
    "detect_anomaly",
    "predict_failure_probability",
    "predict_machine_health",
    "predict_remaining_useful_life",
    "score_ai4i_batch",
    "score_rul_batch",
]
