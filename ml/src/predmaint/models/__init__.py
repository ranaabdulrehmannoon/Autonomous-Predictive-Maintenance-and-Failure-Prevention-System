"""Machine learning model definitions, training routines, and artifact registry."""

from predmaint.models.anomaly import (
    AnomalyConfig,
    FittedAnomalyDetector,
    evaluate_anomaly_vs_failures,
    fit_isolation_forest,
)
from predmaint.models.classification import (
    Ai4iClassificationConfig,
    FittedClassifier,
    fit_single_classifier,
    train_and_compare_ai4i,
)
from predmaint.models.lstm import (
    FittedLstmModel,
    LstmConfig,
    RulLstmNetwork,
    evaluate_lstm_rul_model,
    resolve_torch_device,
    seed_everything,
    train_lstm,
)
from predmaint.models.registry import (
    ModelArtifactWriter,
    ModelEntry,
    ModelRegistryError,
    compute_model_version,
    is_model_built,
    list_registered_models,
    load_model_metadata,
    load_verified_entry,
    ml_environment_info,
    resolve_model_directory,
    validate_feature_alignment,
    verify_model_files,
)
from predmaint.models.regression import (
    CmapssRegressionConfig,
    FittedRulRegressor,
    evaluate_tabular_rul_model,
    fit_rul_regressor,
)

__all__ = [
    "Ai4iClassificationConfig",
    "AnomalyConfig",
    "CmapssRegressionConfig",
    "FittedAnomalyDetector",
    "FittedClassifier",
    "FittedLstmModel",
    "FittedRulRegressor",
    "LstmConfig",
    "ModelArtifactWriter",
    "ModelEntry",
    "ModelRegistryError",
    "RulLstmNetwork",
    "compute_model_version",
    "evaluate_anomaly_vs_failures",
    "evaluate_lstm_rul_model",
    "evaluate_tabular_rul_model",
    "fit_isolation_forest",
    "fit_rul_regressor",
    "fit_single_classifier",
    "is_model_built",
    "list_registered_models",
    "load_model_metadata",
    "load_verified_entry",
    "ml_environment_info",
    "resolve_model_directory",
    "resolve_torch_device",
    "seed_everything",
    "train_and_compare_ai4i",
    "train_lstm",
    "validate_feature_alignment",
    "verify_model_files",
]
