"""Reusable inference engine for failure probability, anomaly detection, RUL, and machine health.

Loads verified artifacts from the model registry (checking SHA-256 digests on first load and
caching bundles in memory for low-latency repeated calls), applies the exact fitted preprocessing
pipeline saved during training, validates inputs, and returns structured Pydantic responses.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd

from predmaint.config import Settings, get_settings
from predmaint.data import schemas
from predmaint.evaluation.explainability import (
    EXPLAINABILITY_DISCLAIMER,
    describe_feature,
    explain_single_sample,
)
from predmaint.features.ai4i import Ai4iPreprocessor, engineer_features
from predmaint.features.sequences import make_windows
from predmaint.inference.schemas import (
    RISK_ORDER,
    AnomalyDetectionResult,
    AnomalyDeviationFactor,
    FailurePredictionResult,
    FeatureFactor,
    MachineHealthAssessment,
    RiskLevel,
    RiskThresholds,
    RulPredictionResult,
)
from predmaint.models.anomaly import FittedAnomalyDetector
from predmaint.models.classification import FittedClassifier
from predmaint.models.lstm import FittedLstmModel
from predmaint.models.registry import (
    load_verified_entry,
    serving_version,
    validate_feature_alignment,
)
from predmaint.models.regression import FittedRulRegressor
from predmaint.pipelines.cmapss import CmapssPreprocessor

AI4I_RAW_REQUIRED_FIELDS: tuple[str, ...] = (
    schemas.AI4I_TYPE,
    *schemas.AI4I_SENSORS,
)

AI4I_COLUMN_ALIASES: dict[str, str] = {
    **schemas.AI4I_RENAME,
    "air_temp_k": "air_temperature_k",
    "process_temp_k": "process_temperature_k",
}


class InferenceInputError(ValueError):
    """Raised when an inference request has missing, non-finite, or physically invalid values."""


SERVING_VERSION_TTL_SECONDS = 2.0
"""How long a resolved serving version is reused. A promotion or rollback takes
effect for predictions within this time (the lookup reads ``lifecycle.json``,
which costs several milliseconds on a container bind mount)."""
_serving_cache: dict[tuple[str, str], tuple[float, str]] = {}
_serving_lock = threading.Lock()


def forget_serving_versions() -> None:
    """Drop resolved serving versions (called after a promotion or rollback)."""
    with _serving_lock:
        _serving_cache.clear()


def _serving(cfg: Settings, task: str) -> str:
    key = (str(cfg.registry_dir), task)
    now = time.monotonic()
    with _serving_lock:
        cached = _serving_cache.get(key)
        if cached is not None and now - cached[0] < SERVING_VERSION_TTL_SECONDS:
            return cached[1]
    version = serving_version(cfg.registry_dir, task)
    with _serving_lock:
        _serving_cache[key] = (now, version)
    return version


def _ai4i_bundle(cfg: Settings, version: str | None) -> dict[str, Any]:
    """The AI4I bundle for ``version``, or the serving version when ``None``.

    The serving version is re-read from ``lifecycle.json`` at most every
    :data:`SERVING_VERSION_TTL_SECONDS`, so a promotion or rollback reaches
    predictions without a restart. The bundle cache is keyed by the concrete
    version, so a request already running keeps the model it started with.
    """
    resolved = version or _serving(cfg, "ai4i")
    return _load_ai4i_bundle(str(cfg.registry_dir), resolved)


def _cmapss_bundle(cfg: Settings, subset: str, version: str | None) -> dict[str, Any]:
    resolved = version or _serving(cfg, f"cmapss_{subset.lower()}")
    return _load_cmapss_bundle(str(cfg.registry_dir), subset, resolved)


@lru_cache(maxsize=16)
def _load_ai4i_bundle(registry_root_str: str, version: str | None) -> dict[str, Any]:
    entry = load_verified_entry(Path(registry_root_str), "ai4i", version=version)
    bundle_dir = entry.directory
    preprocessor: Ai4iPreprocessor = joblib.load(bundle_dir / "preprocessor.joblib")
    best_classifier: FittedClassifier = joblib.load(bundle_dir / "best_classifier.joblib")
    anomaly_detector: FittedAnomalyDetector = joblib.load(bundle_dir / "anomaly_detector.joblib")

    candidates: dict[str, FittedClassifier] = {}
    candidates_path = bundle_dir / "all_classifiers.joblib"
    if candidates_path.exists():
        candidates = joblib.load(candidates_path)

    return {
        "entry": entry,
        "preprocessor": preprocessor,
        "best_classifier": best_classifier,
        "all_classifiers": candidates,
        "anomaly_detector": anomaly_detector,
    }


@lru_cache(maxsize=16)
def _load_cmapss_bundle(
    registry_root_str: str,
    subset: str,
    version: str | None,
) -> dict[str, Any]:
    task = f"cmapss_{subset.lower()}"
    entry = load_verified_entry(Path(registry_root_str), task, version=version)
    bundle_dir = entry.directory
    preprocessor: CmapssPreprocessor = joblib.load(bundle_dir / "preprocessor.joblib")
    tabular_models: dict[str, FittedRulRegressor] = joblib.load(
        bundle_dir / "tabular_regressors.joblib"
    )
    lstm_model = FittedLstmModel.load_checkpoint(bundle_dir / "lstm_checkpoint.pt")
    return {
        "entry": entry,
        "preprocessor": preprocessor,
        "tabular_models": tabular_models,
        "lstm_model": lstm_model,
    }


def clear_inference_cache() -> None:
    """Clear the in-memory model caches (tests, or to apply a promotion at once)."""
    _load_ai4i_bundle.cache_clear()
    _load_cmapss_bundle.cache_clear()
    with _serving_lock:
        _serving_cache.clear()


def _normalize_ai4i_input_frame(
    sample: Mapping[str, Any] | pd.DataFrame,
    expected_features: list[str],
    preprocessor: Ai4iPreprocessor,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Convert raw AI4I sensor input or pre-engineered row into a scaled feature frame."""
    if isinstance(sample, pd.DataFrame):
        if len(sample) != 1:
            raise InferenceInputError(
                f"Single-sample inference expects 1 row, got {len(sample)} rows."
            )
        raw_dict: dict[str, Any] = {str(k): v for k, v in sample.iloc[0].to_dict().items()}
    elif isinstance(sample, Mapping):
        raw_dict = {str(k): v for k, v in sample.items()}
    else:
        raise InferenceInputError(
            f"Unsupported input type {type(sample).__name__}; expected dict or 1-row DataFrame."
        )

    normalized: dict[str, Any] = {}
    for k, v in raw_dict.items():
        canon = AI4I_COLUMN_ALIASES.get(str(k), str(k))
        normalized[canon] = v

    # Case 1: Pre-engineered feature vector already containing all expected_features
    if all(feat in normalized for feat in expected_features):
        vals: dict[str, float] = {}
        for feat in expected_features:
            val = normalized[feat]
            if val is None or isinstance(val, bool):
                raise InferenceInputError(f"Invalid value for feature '{feat}': {val!r}")
            try:
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise InferenceInputError(
                    f"Non-numeric value for feature '{feat}': {val!r}"
                ) from exc
            if not np.isfinite(fval):
                raise InferenceInputError(f"Non-finite value (NaN/Inf) for feature '{feat}'.")
            vals[feat] = fval
        df_feat = pd.DataFrame([vals], columns=expected_features)
        validate_feature_alignment(list(df_feat.columns), expected_features)
        return df_feat, vals

    # Case 2: Raw sensor input -> validate physical bounds and run fitted Ai4iPreprocessor
    missing_raw = [f for f in AI4I_RAW_REQUIRED_FIELDS if f not in normalized]
    if missing_raw:
        raise InferenceInputError(
            f"Missing required AI4I sensor fields: {missing_raw}. "
            f"Required fields: {list(AI4I_RAW_REQUIRED_FIELDS)}"
        )

    product_type = str(normalized[schemas.AI4I_TYPE]).strip().upper()
    if product_type not in schemas.AI4I_TYPE_VALUES:
        raise InferenceInputError(
            f"Invalid product type {normalized[schemas.AI4I_TYPE]!r}; must be one of 'L', 'M', 'H'."
        )

    parsed_num: dict[str, float] = {}
    for field_name in schemas.AI4I_SENSORS:
        raw_val = normalized[field_name]
        if raw_val is None or isinstance(raw_val, bool):
            raise InferenceInputError(f"Invalid value for '{field_name}': {raw_val!r}")
        try:
            fval = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise InferenceInputError(f"Non-numeric value for '{field_name}': {raw_val!r}") from exc
        if not np.isfinite(fval):
            raise InferenceInputError(f"Non-finite value (NaN/Inf) for '{field_name}'.")
        parsed_num[field_name] = fval

    if parsed_num["air_temperature_k"] <= 0.0 or parsed_num["process_temperature_k"] <= 0.0:
        raise InferenceInputError(
            "Temperatures in Kelvin ('air_temperature_k', 'process_temperature_k') "
            "must be strictly positive."
        )
    if parsed_num["rotational_speed_rpm"] <= 0.0:
        raise InferenceInputError("'rotational_speed_rpm' must be strictly positive.")
    if parsed_num["torque_nm"] < 0.0:
        raise InferenceInputError("'torque_nm' must be non-negative.")
    if parsed_num["tool_wear_min"] < 0.0:
        raise InferenceInputError("'tool_wear_min' must be non-negative.")

    raw_df = pd.DataFrame(
        [
            {
                schemas.AI4I_TYPE: product_type,
                **parsed_num,
            }
        ]
    )

    unscaled_engineered = engineer_features(raw_df)
    unscaled_values: dict[str, float] = {
        col: float(unscaled_engineered.iloc[0][col]) for col in unscaled_engineered.columns
    }
    for lvl in schemas.AI4I_TYPE_ORDER:
        unscaled_values[f"type_{lvl}"] = 1.0 if product_type == lvl else 0.0

    transformed = preprocessor.transform(raw_df)
    feature_df = transformed[expected_features].copy()
    validate_feature_alignment(list(feature_df.columns), expected_features)
    return feature_df, unscaled_values


def predict_failure_probability(
    sensor_input: Mapping[str, Any] | pd.DataFrame,
    *,
    settings: Settings | None = None,
    version: str | None = None,
    model_key: str | None = None,
    thresholds: RiskThresholds | None = None,
    top_k_factors: int = 5,
) -> FailurePredictionResult:
    """Predict machine failure probability and risk tier from AI4I sensor readings."""
    cfg = settings or get_settings()
    risk_cfg = thresholds or RiskThresholds()
    bundle = _ai4i_bundle(cfg, version)
    entry = bundle["entry"]
    preprocessor: Ai4iPreprocessor = bundle["preprocessor"]

    if model_key is not None and model_key in bundle["all_classifiers"]:
        clf: FittedClassifier = bundle["all_classifiers"][model_key]
    else:
        clf = bundle["best_classifier"]

    feature_df, raw_feature_values = _normalize_ai4i_input_frame(
        sensor_input, clf.feature_columns, preprocessor
    )
    prob = float(clf.predict_proba(feature_df)[0])
    is_failure = bool(prob >= clf.threshold)
    risk_level = risk_cfg.classify_failure_probability(prob, clf.threshold)

    raw_factors = explain_single_sample(
        clf.estimator,
        feature_df.to_numpy(dtype=np.float64)[0],
        raw_feature_values,
        clf.feature_columns,
        model_family=clf.name,
        task_type="classification",
        top_k=top_k_factors,
    )
    factors = [FeatureFactor.model_validate(item) for item in raw_factors]

    return FailurePredictionResult(
        failure_probability=round(prob, 6),
        is_failure_predicted=is_failure,
        decision_threshold=round(float(clf.threshold), 6),
        risk_level=risk_level,
        model_family=clf.name,
        imbalance_strategy=clf.imbalance_strategy,
        model_version=str(entry.metadata["model_version"]),
        dataset_version=str(entry.metadata["dataset_version"]),
        top_factors=factors,
        explainability_note=EXPLAINABILITY_DISCLAIMER,
    )


def score_ai4i_batch(
    frame: pd.DataFrame,
    *,
    settings: Settings | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    """Score many raw AI4I observations with one bundle (for model evaluation).

    ``frame`` has the raw input columns (``type`` and the five sensors). The
    bundle's own fitted preprocessor, selected classifier and anomaly detector
    are applied exactly as in single-sample inference, without explanations.
    Returns probabilities, decisions and anomaly scores with the thresholds
    and the version that produced them.
    """
    cfg = settings or get_settings()
    bundle = _ai4i_bundle(cfg, version)
    preprocessor: Ai4iPreprocessor = bundle["preprocessor"]
    clf: FittedClassifier = bundle["best_classifier"]
    detector: FittedAnomalyDetector = bundle["anomaly_detector"]
    missing = [c for c in AI4I_RAW_REQUIRED_FIELDS if c not in frame.columns]
    if missing:
        raise InferenceInputError(f"Missing required AI4I columns: {missing}")
    raw = frame[list(AI4I_RAW_REQUIRED_FIELDS)].copy()
    raw[schemas.AI4I_TYPE] = raw[schemas.AI4I_TYPE].astype(str).str.strip().str.upper()
    transformed = preprocessor.transform(raw)
    features = transformed[clf.feature_columns]
    validate_feature_alignment(list(features.columns), clf.feature_columns)
    probabilities = np.asarray(clf.predict_proba(features), dtype=np.float64)
    anomaly_features = transformed[detector.feature_columns]
    anomaly_scores = np.asarray(detector.anomaly_score(anomaly_features), dtype=np.float64)
    entry = bundle["entry"]
    return {
        "model_version": str(entry.metadata["model_version"]),
        "failure_probability": probabilities,
        "decision_threshold": float(clf.threshold),
        "is_failure_predicted": probabilities >= float(clf.threshold),
        "anomaly_score": anomaly_scores,
        "anomaly_threshold": float(detector.threshold),
        "model_family": clf.name,
    }


def detect_anomaly(
    sensor_input: Mapping[str, Any] | pd.DataFrame,
    *,
    settings: Settings | None = None,
    version: str | None = None,
    threshold_override: float | None = None,
    top_k_features: int = 5,
) -> AnomalyDetectionResult:
    """Score abnormal operating conditions using the registered Isolation Forest detector."""
    cfg = settings or get_settings()
    bundle = _ai4i_bundle(cfg, version)
    entry = bundle["entry"]
    preprocessor: Ai4iPreprocessor = bundle["preprocessor"]
    detector: FittedAnomalyDetector = bundle["anomaly_detector"]

    feature_df, raw_feature_values = _normalize_ai4i_input_frame(
        sensor_input, detector.feature_columns, preprocessor
    )
    active_threshold = (
        float(threshold_override) if threshold_override is not None else float(detector.threshold)
    )
    if not 0.0 < active_threshold < 1.0:
        raise InferenceInputError(f"anomaly threshold must be in (0, 1), got {active_threshold}.")
    detection = detector.detect(feature_df, threshold=active_threshold)
    score = float(detection["anomaly_score"][0])
    is_anom = bool(detection["is_anomaly"][0])

    scaled_row = feature_df.to_numpy(dtype=np.float64)[0]
    abs_z = np.abs(scaled_row)
    top_idx = np.argsort(abs_z)[::-1][:top_k_features]
    deviations: list[AnomalyDeviationFactor] = []
    for idx in top_idx:
        fname = detector.feature_columns[int(idx)]
        deviations.append(
            AnomalyDeviationFactor(
                feature=fname,
                description=describe_feature(fname),
                abs_z_score=round(float(abs_z[int(idx)]), 4),
                signed_z_score=round(float(scaled_row[int(idx)]), 4),
                feature_value=round(float(raw_feature_values.get(fname, scaled_row[int(idx)])), 4),
            )
        )

    return AnomalyDetectionResult(
        anomaly_score=round(score, 6),
        is_anomaly=is_anom,
        anomaly_threshold=round(active_threshold, 6),
        model_version=str(entry.metadata["model_version"]),
        dataset_version=str(entry.metadata["dataset_version"]),
        top_deviating_features=deviations,
        interpretation_note=(
            "Isolation Forest measures how unusual the multi-sensor operating state is relative "
            "to baseline operation. An operating anomaly is not automatically a breakdown, and "
            "cumulative wear failures can occur within normal instant operating envelopes."
        ),
    )


def _normalize_cmapss_trajectory_frame(
    engine_cycles: Sequence[Mapping[str, Any]] | pd.DataFrame,
    preprocessor: CmapssPreprocessor,
    subset: str,
) -> pd.DataFrame:
    """Validate and standardize a single engine's cycle history for C-MAPSS RUL inference."""
    if isinstance(engine_cycles, pd.DataFrame):
        df = engine_cycles.copy()
    elif isinstance(engine_cycles, Sequence) and len(engine_cycles) > 0:
        df = pd.DataFrame(list(engine_cycles))
    else:
        raise InferenceInputError(
            "C-MAPSS RUL inference requires a non-empty DataFrame or sequence of cycle records."
        )

    if len(df) == 0:
        raise InferenceInputError("Engine cycle trajectory cannot be empty.")

    # Support aliases unit_id -> unit_number and cycle -> time_cycles
    rename_map: dict[str, str] = {}
    if "unit_id" in df.columns and schemas.CMAPSS_UNIT not in df.columns:
        rename_map["unit_id"] = schemas.CMAPSS_UNIT
    if "cycle" in df.columns and schemas.CMAPSS_CYCLE not in df.columns:
        rename_map["cycle"] = schemas.CMAPSS_CYCLE
    if rename_map:
        df = df.rename(columns=rename_map)

    if schemas.CMAPSS_UNIT not in df.columns:
        df[schemas.CMAPSS_UNIT] = 1

    required_cols = [
        schemas.CMAPSS_CYCLE,
        *schemas.CMAPSS_SETTING_COLUMNS,
        *preprocessor.sensors,
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise InferenceInputError(
            f"Missing required C-MAPSS columns for subset {subset}: {missing}"
        )

    for col in [schemas.CMAPSS_UNIT, *required_cols]:
        series = pd.to_numeric(df[col], errors="coerce")
        if series.isna().any() or not np.all(np.isfinite(series.to_numpy(dtype=np.float64))):
            raise InferenceInputError(f"Column '{col}' contains NaN, Inf, or non-numeric values.")
        df[col] = series

    if (df[schemas.CMAPSS_CYCLE] <= 0).any():
        raise InferenceInputError("Engine cycle values must be positive integers >= 1.")

    unit_ids = df[schemas.CMAPSS_UNIT].unique()
    if len(unit_ids) != 1:
        raise InferenceInputError(
            "predict_remaining_useful_life expects history for a single engine unit, "
            f"got {list(unit_ids)}."
        )

    for dropped_col in preprocessor.dropped_sensors:
        if dropped_col not in df.columns:
            df[dropped_col] = 0.0

    df = df.sort_values(schemas.CMAPSS_CYCLE, kind="mergesort").reset_index(drop=True)
    return df


def predict_remaining_useful_life(
    engine_cycles: Sequence[Mapping[str, Any]] | pd.DataFrame,
    *,
    subset: str = "FD001",
    settings: Settings | None = None,
    version: str | None = None,
    model_family: str | None = None,
    thresholds: RiskThresholds | None = None,
    top_k_factors: int = 5,
) -> RulPredictionResult:
    """Predict Remaining Useful Life (in cycles) for a turbofan engine trajectory."""
    subset_upper = str(subset).upper()
    if subset_upper not in schemas.CMAPSS_SUBSET_NAMES:
        raise InferenceInputError(
            f"Unknown C-MAPSS subset {subset!r}; choose from {schemas.CMAPSS_SUBSET_NAMES}."
        )

    cfg = settings or get_settings()
    risk_cfg = thresholds or RiskThresholds()
    bundle = _cmapss_bundle(cfg, subset_upper, version)
    entry = bundle["entry"]
    preprocessor: CmapssPreprocessor = bundle["preprocessor"]
    tabular_models: dict[str, FittedRulRegressor] = bundle["tabular_models"]
    lstm_model: FittedLstmModel = bundle["lstm_model"]

    raw_df = _normalize_cmapss_trajectory_frame(engine_cycles, preprocessor, subset_upper)
    unit_id = int(raw_df[schemas.CMAPSS_UNIT].iloc[-1])
    observed_cycles = len(raw_df)

    transformed_df = preprocessor.transform(raw_df)
    last_row = transformed_df.iloc[[-1]].reset_index(drop=True)

    selected_family = model_family or str(entry.metadata["selected_model"])
    rul_cap = int(entry.metadata.get("rul_upper_cap", 125))

    fallback_tab_key = (
        selected_family if selected_family in tabular_models else next(iter(tabular_models.keys()))
    )
    tab_model = tabular_models[fallback_tab_key]
    x_tab = last_row[tab_model.feature_columns]
    validate_feature_alignment(list(x_tab.columns), tab_model.feature_columns)

    if selected_family == "lstm":
        # Add dummy target column for make_windows
        seq_frame = transformed_df.assign(_dummy_target=0.0)
        seq_set = make_windows(
            seq_frame,
            lstm_model.feature_columns,
            "_dummy_target",
            window=lstm_model.sequence_window,
            mode="last",
            pad_short=True,
        )
        pred_rul = float(lstm_model.predict_sequences(seq_set)[0])
    elif selected_family in tabular_models:
        active_tab = tabular_models[selected_family]
        pred_rul = float(active_tab.predict(last_row[active_tab.feature_columns])[0])
    else:
        raise InferenceInputError(
            f"Unknown RUL model_family {selected_family!r}; available: "
            f"{[*tabular_models.keys(), 'lstm']}"
        )

    pred_rul = float(np.clip(pred_rul, 0.0, float(rul_cap)))
    risk_level = risk_cfg.classify_rul_cycles(pred_rul)

    raw_vals_dict = {col: float(x_tab.iloc[0][col]) for col in tab_model.feature_columns}
    raw_factors = explain_single_sample(
        tab_model.estimator,
        x_tab.to_numpy(dtype=np.float64)[0],
        raw_vals_dict,
        tab_model.feature_columns,
        model_family=tab_model.name,
        task_type="regression",
        top_k=top_k_factors,
    )
    factors = [FeatureFactor.model_validate(item) for item in raw_factors]

    return RulPredictionResult(
        subset=subset_upper,
        unit_id=unit_id,
        observed_cycles=observed_cycles,
        predicted_rul_cycles=round(pred_rul, 3),
        rul_upper_cap=rul_cap,
        risk_level=risk_level,
        model_family=selected_family,
        model_version=str(entry.metadata["model_version"]),
        dataset_version=str(entry.metadata["dataset_version"]),
        top_factors=factors,
        explainability_note=EXPLAINABILITY_DISCLAIMER,
    )


def score_rul_batch(
    engines: Mapping[int, pd.DataFrame],
    *,
    subset: str,
    settings: Settings | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    """Predict the RUL at the last cycle of each engine with one bundle (for evaluation).

    Each frame is one engine's raw cycle history. The bundle's preprocessor
    and selected model family are applied exactly as in single-engine
    inference, including the clip to the model's RUL cap; no explanations.
    """
    subset_upper = str(subset).upper()
    cfg = settings or get_settings()
    bundle = _cmapss_bundle(cfg, subset_upper, version)
    entry = bundle["entry"]
    preprocessor: CmapssPreprocessor = bundle["preprocessor"]
    tabular_models: dict[str, FittedRulRegressor] = bundle["tabular_models"]
    lstm_model: FittedLstmModel = bundle["lstm_model"]
    family = str(entry.metadata["selected_model"])
    rul_cap = int(entry.metadata.get("rul_upper_cap", 125))
    predictions: dict[int, float] = {}
    for unit, frame in engines.items():
        raw_df = _normalize_cmapss_trajectory_frame(frame, preprocessor, subset_upper)
        transformed = preprocessor.transform(raw_df)
        if family == "lstm":
            windows = make_windows(
                transformed.assign(_dummy_target=0.0),
                lstm_model.feature_columns,
                "_dummy_target",
                window=lstm_model.sequence_window,
                mode="last",
                pad_short=True,
            )
            value = float(lstm_model.predict_sequences(windows)[0])
        else:
            model = tabular_models[family]
            value = float(model.predict(transformed.iloc[[-1]][model.feature_columns])[0])
        predictions[int(unit)] = float(np.clip(value, 0.0, float(rul_cap)))
    return {
        "model_version": str(entry.metadata["model_version"]),
        "model_family": family,
        "rul_upper_cap": rul_cap,
        "predictions": predictions,
    }


def _recommend_action(
    risk: RiskLevel,
    *,
    is_failure: bool,
    is_anomaly: bool,
    rul_cycles: float | None,
) -> str:
    if risk == "critical":
        if rul_cycles is not None and rul_cycles <= 20.0:
            return (
                f"IMMEDIATE MAINTENANCE: Predicted remaining useful life is {rul_cycles:.1f} "
                "cycles (critical exhaustion zone). Schedule controlled shutdown and overhaul "
                "before next run."
            )
        return (
            "IMMEDIATE MAINTENANCE: High predicted failure probability and/or severe operating "
            "stress. Inspect cutting tool wear, heat dissipation, and shaft torque load "
            "immediately."
        )
    if risk == "high":
        if rul_cycles is not None:
            return (
                f"PRIORITY INSPECTION: Predicted RUL is {rul_cycles:.1f} cycles. "
                "Order replacement assemblies and schedule maintenance within the next "
                "maintenance window."
            )
        return (
            "PRIORITY INSPECTION: Failure probability exceeds validated decision threshold. "
            "Perform targeted inspection of top contributing sensors."
        )
    if risk == "warning":
        if is_anomaly and not is_failure:
            return (
                "OPERATING ENVELOPE ALERT: Unsupervised Isolation Forest detected an unusual "
                "multi-sensor operating state while supervised failure risk remains below alarm "
                "threshold. Verify process settings and monitor closely."
            )
        return (
            "ELEVATED MONITORING: Early degradation or moderate stress detected. Increase "
            "telemetry sampling frequency and review upcoming preventive maintenance schedule."
        )
    return "NORMAL OPERATION: Telemetry is within nominal operating envelope and risk thresholds."


def predict_machine_health(
    *,
    sensor_input: Mapping[str, Any] | pd.DataFrame | None = None,
    engine_cycles: Sequence[Mapping[str, Any]] | pd.DataFrame | None = None,
    subset: str = "FD001",
    settings: Settings | None = None,
    thresholds: RiskThresholds | None = None,
) -> MachineHealthAssessment:
    """Produce a composite machine health assessment without conflating failure prob and RUL."""
    if sensor_input is None and engine_cycles is None:
        raise InferenceInputError(
            "predict_machine_health requires at least one of 'sensor_input' (AI4I snapshot) "
            "or 'engine_cycles' (C-MAPSS trajectory)."
        )

    risk_cfg = thresholds or RiskThresholds()
    failure_res: FailurePredictionResult | None = None
    anomaly_res: AnomalyDetectionResult | None = None
    rul_res: RulPredictionResult | None = None

    candidate_risks: list[RiskLevel] = ["healthy"]

    if sensor_input is not None:
        failure_res = predict_failure_probability(
            sensor_input, settings=settings, thresholds=risk_cfg
        )
        anomaly_res = detect_anomaly(
            sensor_input,
            settings=settings,
            threshold_override=risk_cfg.anomaly_score_threshold,
        )
        candidate_risks.append(failure_res.risk_level)
        if anomaly_res.is_anomaly:
            if failure_res.is_failure_predicted:
                candidate_risks.append("critical")
            else:
                candidate_risks.append("warning")

    if engine_cycles is not None:
        rul_res = predict_remaining_useful_life(
            engine_cycles,
            subset=subset,
            settings=settings,
            thresholds=risk_cfg,
        )
        candidate_risks.append(rul_res.risk_level)

    overall_risk = max(candidate_risks, key=lambda r: RISK_ORDER[r])

    mode: Literal["ai4i_snapshot", "cmapss_degradation", "combined"]
    if sensor_input is not None and engine_cycles is not None:
        mode = "combined"
    elif sensor_input is not None:
        mode = "ai4i_snapshot"
    else:
        mode = "cmapss_degradation"

    action = _recommend_action(
        overall_risk,
        is_failure=bool(failure_res and failure_res.is_failure_predicted),
        is_anomaly=bool(anomaly_res and anomaly_res.is_anomaly),
        rul_cycles=rul_res.predicted_rul_cycles if rul_res is not None else None,
    )

    return MachineHealthAssessment(
        assessment_mode=mode,
        overall_risk_level=overall_risk,
        recommended_action=action,
        failure_prediction=failure_res,
        anomaly_detection=anomaly_res,
        rul_prediction=rul_res,
        methodology_note=(
            "Failure probability (AI4I supervised classifier), operating anomaly score "
            "(Isolation Forest), and Remaining Useful Life in cycles (C-MAPSS run-to-failure "
            "regression) measure distinct physical aspects of equipment health and are evaluated "
            "independently without equating probability to cycles."
        ),
    )
