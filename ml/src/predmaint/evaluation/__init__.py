"""Model evaluation metrics, threshold optimization, explainability, and plotting."""

from predmaint.evaluation.explainability import (
    EXPLAINABILITY_DISCLAIMER,
    FeatureContribution,
    compute_global_shap_summary,
    compute_permutation_feature_importance,
    describe_feature,
    explain_single_sample,
    extract_native_importance,
)
from predmaint.evaluation.metrics import (
    ThresholdOptimization,
    evaluate_classification,
    evaluate_rul_regression,
    nasa_phm08_score,
    optimize_probability_threshold,
    select_best_classifier,
    select_best_rul_model,
)

__all__ = [
    "EXPLAINABILITY_DISCLAIMER",
    "FeatureContribution",
    "ThresholdOptimization",
    "compute_global_shap_summary",
    "compute_permutation_feature_importance",
    "describe_feature",
    "evaluate_classification",
    "evaluate_rul_regression",
    "explain_single_sample",
    "extract_native_importance",
    "nasa_phm08_score",
    "optimize_probability_threshold",
    "select_best_classifier",
    "select_best_rul_model",
]
