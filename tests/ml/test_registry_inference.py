"""Integration and edge-case tests for the model registry, training, and inference engine."""

from __future__ import annotations

import pandas as pd
import pytest

from predmaint.config import Settings
from predmaint.data import schemas
from predmaint.inference import (
    InferenceInputError,
    RiskThresholds,
    clear_inference_cache,
    detect_anomaly,
    predict_failure_probability,
    predict_machine_health,
    predict_remaining_useful_life,
)
from predmaint.models.anomaly import AnomalyConfig
from predmaint.models.classification import Ai4iClassificationConfig
from predmaint.models.lstm import LstmConfig
from predmaint.models.registry import (
    ModelRegistryError,
    list_registered_models,
    load_verified_entry,
    validate_feature_alignment,
)
from predmaint.models.regression import CmapssRegressionConfig
from predmaint.pipelines import ai4i as ai4i_pipeline
from predmaint.pipelines import cmapss as cmapss_pipeline
from predmaint.pipelines import train_cli
from predmaint.pipelines.config import Ai4iConfig, CmapssConfig
from predmaint.pipelines.training import train_ai4i_pipeline, train_cmapss_pipeline

from . import fake_raw


@pytest.fixture(scope="module")
def trained_fixture_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("phase3_e2e")
    raw_dir = root / "datasets" / "raw"
    fake_raw.write_ai4i(raw_dir)
    fake_raw.write_cmapss(raw_dir, subsets=("FD001",))

    settings = Settings(project_root=root)

    ai4i_pipeline.run(settings, Ai4iConfig(seed=42), force=True)
    cmapss_pipeline.run(
        settings,
        CmapssConfig(
            subset="FD001",
            sequence_window=10,
            rolling_windows=(3, 6),
            trend_window=6,
            val_fraction=0.25,
            rul_clip=40,
        ),
        force=True,
    )

    train_ai4i_pipeline(
        settings,
        classification_config=Ai4iClassificationConfig(
            rf_n_estimators=25,
            xgb_n_estimators=25,
        ),
        anomaly_config=AnomalyConfig(n_estimators=40, contamination=0.08),
        force=True,
        verbose=False,
    )
    train_cmapss_pipeline(
        settings,
        "FD001",
        regression_config=CmapssRegressionConfig(
            rf_n_estimators=25,
            xgb_n_estimators=25,
            rul_clip=40.0,
        ),
        lstm_config=LstmConfig(
            hidden_size=16,
            num_layers=1,
            dropout=0.0,
            batch_size=32,
            epochs=3,
            patience=2,
            rul_clip=40.0,
            device="cpu",
        ),
        force=True,
        verbose=False,
    )
    clear_inference_cache()
    return settings


def test_end_to_end_registry_and_inference_engine(trained_fixture_settings: Settings) -> None:
    settings = trained_fixture_settings

    # 1. Verify registry entries and generated reports/figures
    registered = list_registered_models(settings.registry_dir)
    tasks = {r["task"] for r in registered}
    assert {"ai4i", "cmapss_fd001"}.issubset(tasks)

    assert (settings.reports_dir / "models" / "ai4i" / "SUMMARY.md").exists()
    assert (
        settings.reports_dir / "models" / "ai4i" / "figures" / "01_pr_and_roc_curves.png"
    ).exists()
    assert (settings.reports_dir / "models" / "cmapss" / "FD001" / "SUMMARY.md").exists()
    assert (
        settings.reports_dir
        / "models"
        / "cmapss"
        / "FD001"
        / "figures"
        / "01_actual_vs_predicted_rul.png"
    ).exists()

    # 2. Failure probability inference on nominal vs. stressed raw telemetry
    nominal_input = {
        "type": "M",
        "air_temperature_k": 299.5,
        "process_temperature_k": 309.8,
        "rotational_speed_rpm": 1550.0,
        "torque_nm": 38.0,
        "tool_wear_min": 40.0,
    }
    stressed_input = {
        "type": "L",
        "air_temperature_k": 303.2,
        "process_temperature_k": 310.5,
        "rotational_speed_rpm": 1280.0,
        "torque_nm": 68.5,
        "tool_wear_min": 225.0,
    }

    nom_res = predict_failure_probability(nominal_input, settings=settings)
    stress_res = predict_failure_probability(stressed_input, settings=settings)
    assert 0.0 <= nom_res.failure_probability <= 1.0
    assert 0.0 <= stress_res.failure_probability <= 1.0
    assert stress_res.failure_probability >= nom_res.failure_probability
    assert len(stress_res.top_factors) == 5

    # 3. Anomaly detection with default and overridden thresholds
    anom_res = detect_anomaly(stressed_input, settings=settings)
    assert 0.0 <= anom_res.anomaly_score <= 1.0
    assert len(anom_res.top_deviating_features) == 5

    anom_strict = detect_anomaly(stressed_input, settings=settings, threshold_override=0.95)
    assert anom_strict.anomaly_threshold == pytest.approx(0.95)

    # 4. Remaining Useful Life inference on full trajectory and short trajectory (3 < window 10)
    raw_test_txt = pd.read_csv(
        settings.raw_dir / "nasa_cmapss" / "extracted" / "test_FD001.txt",
        sep=r"\s+",
        header=None,
        names=list(schemas.CMAPSS_COLUMNS),
    )
    unit1_df = raw_test_txt.loc[raw_test_txt[schemas.CMAPSS_UNIT] == 1].reset_index(drop=True)

    for fam in ("random_forest", "xgboost", "lstm"):
        rul_res = predict_remaining_useful_life(
            unit1_df,
            subset="FD001",
            settings=settings,
            model_family=fam,
        )
        assert 0.0 <= rul_res.predicted_rul_cycles <= 125.0
        assert rul_res.observed_cycles == len(unit1_df)
        assert rul_res.model_family == fam
        assert len(rul_res.top_factors) == 5

    # Short engine trajectory edge case (only 3 cycles, padded cleanly for LSTM and rolling stats)
    short_df = unit1_df.iloc[:3].copy()
    short_rul = predict_remaining_useful_life(
        short_df,
        subset="FD001",
        settings=settings,
        model_family="lstm",
    )
    assert short_rul.observed_cycles == 3
    assert 0.0 <= short_rul.predicted_rul_cycles <= 125.0

    # 5. Composite machine health assessment (verifying failure prob & RUL are kept separate)
    combined_health = predict_machine_health(
        sensor_input=stressed_input,
        engine_cycles=unit1_df,
        subset="FD001",
        settings=settings,
        thresholds=RiskThresholds(
            rul_warning_cycles=90.0, rul_high_cycles=50.0, rul_critical_cycles=20.0
        ),
    )
    assert combined_health.assessment_mode == "combined"
    assert combined_health.failure_prediction is not None
    assert combined_health.anomaly_detection is not None
    assert combined_health.rul_prediction is not None
    assert "without equating probability to cycles" in combined_health.methodology_note
    assert train_cli.main(["status"]) == 0


def test_inference_edge_cases_and_invalid_inputs(trained_fixture_settings: Settings) -> None:
    settings = trained_fixture_settings

    # Missing required column
    with pytest.raises(InferenceInputError, match="Missing required AI4I sensor fields"):
        predict_failure_probability({"type": "L", "air_temperature_k": 300.0}, settings=settings)

    # NaN / Inf values
    with pytest.raises(InferenceInputError, match="Non-finite value"):
        predict_failure_probability(
            {
                "type": "L",
                "air_temperature_k": float("nan"),
                "process_temperature_k": 310.0,
                "rotational_speed_rpm": 1500.0,
                "torque_nm": 40.0,
                "tool_wear_min": 10.0,
            },
            settings=settings,
        )

    # Negative Kelvin temperature
    with pytest.raises(InferenceInputError, match="strictly positive"):
        predict_failure_probability(
            {
                "type": "L",
                "air_temperature_k": -5.0,
                "process_temperature_k": 310.0,
                "rotational_speed_rpm": 1500.0,
                "torque_nm": 40.0,
                "tool_wear_min": 10.0,
            },
            settings=settings,
        )

    # Invalid product type
    with pytest.raises(InferenceInputError, match="Invalid product type"):
        predict_failure_probability(
            {
                "type": "Z",
                "air_temperature_k": 300.0,
                "process_temperature_k": 310.0,
                "rotational_speed_rpm": 1500.0,
                "torque_nm": 40.0,
                "tool_wear_min": 10.0,
            },
            settings=settings,
        )

    # Empty C-MAPSS trajectory
    with pytest.raises(InferenceInputError, match="non-empty"):
        predict_remaining_useful_life([], subset="FD001", settings=settings)

    # Missing both inputs to predict_machine_health
    with pytest.raises(InferenceInputError, match="requires at least one"):
        predict_machine_health(settings=settings)


def test_registry_tamper_detection_and_feature_alignment(
    trained_fixture_settings: Settings,
) -> None:
    settings = trained_fixture_settings

    # Feature alignment checks
    validate_feature_alignment(["a", "b"], ["a", "b"])
    with pytest.raises(ModelRegistryError, match="Feature mismatch"):
        validate_feature_alignment(["b", "a"], ["a", "b"])
    with pytest.raises(ModelRegistryError, match="Feature mismatch"):
        validate_feature_alignment(["a"], ["a", "b"])

    # Corrupt a byte in an artifact and verify load_verified_entry refuses it
    entry = load_verified_entry(settings.registry_dir, "ai4i")
    target_file = entry.directory / "feature_names.json"
    original_bytes = target_file.read_bytes()
    try:
        target_file.write_bytes(original_bytes + b"\n")
        with pytest.raises(ModelRegistryError, match="Refusing to load corrupted model"):
            load_verified_entry(settings.registry_dir, "ai4i")
    finally:
        target_file.write_bytes(original_bytes)
