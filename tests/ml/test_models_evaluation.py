"""Unit tests for the models, evaluation metrics, threshold optimization, and explainability."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predmaint.evaluation.explainability import (
    EXPLAINABILITY_DISCLAIMER,
    compute_global_shap_summary,
    compute_permutation_feature_importance,
    describe_feature,
    explain_single_sample,
    extract_native_importance,
)
from predmaint.evaluation.metrics import (
    evaluate_classification,
    evaluate_rul_regression,
    nasa_phm08_score,
    optimize_probability_threshold,
    select_best_classifier,
    select_best_rul_model,
)
from predmaint.features.sequences import SequenceSet
from predmaint.models.anomaly import (
    AnomalyConfig,
    evaluate_anomaly_vs_failures,
    fit_isolation_forest,
)
from predmaint.models.classification import (
    Ai4iClassificationConfig,
    fit_single_classifier,
    train_and_compare_ai4i,
)
from predmaint.models.lstm import (
    FittedLstmModel,
    LstmConfig,
    evaluate_lstm_rul_model,
    resolve_torch_device,
    train_lstm,
)
from predmaint.models.regression import (
    CmapssRegressionConfig,
    evaluate_tabular_rul_model,
    fit_rul_regressor,
)


def _make_classification_data(
    n_samples: int = 300,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n_samples)
    x2 = rng.normal(0.0, 1.0, size=n_samples)
    x3 = rng.normal(0.0, 1.0, size=n_samples)
    logits = 2.1 * x1 - 1.7 * x2 + 0.4 * x3 - 2.2
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (probs > 0.55).astype(np.int64)
    if int(np.sum(y)) < 12:
        top_idx = np.argsort(logits)[-15:]
        y[top_idx] = 1
    df = pd.DataFrame(
        {
            "torque_nm": x1,
            "temperature_difference_k": x2,
            "tool_wear_min": x3,
        }
    )
    return df, y


def test_classification_metrics_and_threshold_optimization() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    y_prob = np.array(
        [0.05, 0.10, 0.15, 0.22, 0.35, 0.42, 0.48, 0.72, 0.85, 0.94], dtype=np.float64
    )

    opt = optimize_probability_threshold(y_true, y_prob, beta=1.0)
    assert 0.35 < opt.threshold <= 0.48
    assert opt.f_beta == pytest.approx(1.0)
    assert opt.precision == pytest.approx(1.0)
    assert opt.recall == pytest.approx(1.0)

    metrics = evaluate_classification(y_true, y_prob, threshold=opt.threshold)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["majority_baseline_accuracy"] == pytest.approx(0.6)
    assert metrics["confusion_matrix"]["tn"] == 6
    assert metrics["confusion_matrix"]["fp"] == 0
    assert metrics["confusion_matrix"]["fn"] == 0
    assert metrics["confusion_matrix"]["tp"] == 4
    assert "failure" in metrics["classification_report"]


def test_nasa_phm08_asymmetric_scoring_penalizes_overprediction_more() -> None:
    y_true = np.array([50.0], dtype=np.float64)
    early_pred = np.array([40.0], dtype=np.float64)  # d = -10 (early by 10 cycles)
    late_pred = np.array([60.0], dtype=np.float64)  # d = +10 (late by 10 cycles)

    early_score = nasa_phm08_score(y_true, early_pred)
    late_score = nasa_phm08_score(y_true, late_pred)

    assert early_score == pytest.approx(float(np.exp(10.0 / 13.0) - 1.0))
    assert late_score == pytest.approx(float(np.exp(10.0 / 10.0) - 1.0))
    assert late_score > early_score


def test_rul_regression_evaluation_and_per_engine_breakdown() -> None:
    y_true = np.array([15.0, 25.0, 60.0, 110.0], dtype=np.float64)
    y_pred = np.array([18.0, 20.0, 70.0, 100.0], dtype=np.float64)
    units = np.array([1, 2, 3, 4], dtype=np.int64)

    result = evaluate_rul_regression(y_true, y_pred, units=units)
    assert result["samples"] == 4
    assert result["rmse"] > 0.0
    assert result["mae"] == pytest.approx((3.0 + 5.0 + 10.0 + 10.0) / 4.0)
    assert result["critical_rul_le_30"]["count"] == 2
    assert result["late_prediction_share"] == pytest.approx(0.5)
    assert result["per_engine"]["count"] == 4
    assert len(result["per_engine"]["worst_5_engines"]) == 4


def test_model_selection_uses_validation_metrics_not_accuracy() -> None:
    val_clf = {
        "model_a": {
            "val": {
                "pr_auc": 0.45,
                "f1": 0.40,
                "roc_auc": 0.80,
                "precision": 0.5,
                "recall": 0.33,
                "threshold": 0.5,
                "accuracy": 0.97,
            }
        },
        "model_b": {
            "val": {
                "pr_auc": 0.82,
                "f1": 0.78,
                "roc_auc": 0.95,
                "precision": 0.8,
                "recall": 0.76,
                "threshold": 0.4,
                "accuracy": 0.95,
            }
        },
    }
    winner_clf, summary_clf = select_best_classifier(val_clf)
    assert winner_clf == "model_b"
    assert summary_clf["ranking"][0]["model"] == "model_b"

    val_rul = {
        "rf": {"val": {"rmse": 18.4, "mae": 13.5, "r2": 0.78, "nasa_phm08_score": 420.0}},
        "xgb": {"val": {"rmse": 15.1, "mae": 11.2, "r2": 0.85, "nasa_phm08_score": 310.0}},
    }
    winner_rul, summary_rul = select_best_rul_model(val_rul)
    assert winner_rul == "xgb"
    assert summary_rul["ranking"][0]["model"] == "xgb"


def test_ai4i_classifiers_and_imbalance_strategies() -> None:
    x_train, y_train = _make_classification_data(240, seed=11)
    x_val, y_val = _make_classification_data(100, seed=22)
    x_test, y_test = _make_classification_data(100, seed=33)

    cfg = Ai4iClassificationConfig(
        rf_n_estimators=30,
        xgb_n_estimators=30,
        compare_imbalance_strategies=True,
    )
    comparison = train_and_compare_ai4i(x_train, y_train, x_val, y_val, x_test, y_test, config=cfg)
    assert set(comparison["models"].keys()) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
    }
    assert set(comparison["imbalance_comparison"].keys()) == {
        "unweighted",
        "class_weighted",
        "minority_oversampled",
    }
    selected_name = comparison["selected_model"]
    selected_model = comparison["models"][selected_name]
    probs = selected_model.predict_proba(x_test)
    preds = selected_model.predict(x_test)
    assert probs.shape == (100,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert set(np.unique(preds)).issubset({0, 1})

    native = extract_native_importance(selected_model.estimator, list(x_train.columns))
    assert set(native.keys()) == set(x_train.columns)
    assert sum(native.values()) == pytest.approx(1.0, abs=1e-4)

    perm = compute_permutation_feature_importance(
        selected_model.estimator,
        x_test,
        y_test,
        scoring="average_precision",
        n_repeats=3,
    )
    assert set(perm.keys()) == set(x_train.columns)

    shap_summary = compute_global_shap_summary(
        selected_model.estimator,
        x_train,
        x_test,
        model_family=selected_model.name,
    )
    assert shap_summary["disclaimer"] == EXPLAINABILITY_DISCLAIMER
    assert len(shap_summary["top_features"]) == 3

    local_exp = explain_single_sample(
        selected_model.estimator,
        x_test.to_numpy(dtype=np.float64)[0],
        {c: float(x_test.iloc[0][c]) for c in x_test.columns},
        list(x_test.columns),
        model_family=selected_model.name,
        task_type="classification",
        top_k=3,
    )
    assert len(local_exp) == 3
    assert all("attribution" in item for item in local_exp)
    assert "Sensor 11" in describe_feature("sensor_11_roll_mean_5")


def test_isolation_forest_anomaly_detection_and_explanations() -> None:
    x_train, y_train = _make_classification_data(220, seed=101)
    x_test, y_test = _make_classification_data(80, seed=202)
    x_test_mod = x_test.copy()
    x_test_mod.iloc[0, 0] = 8.5
    x_test_mod.iloc[1, 1] = -7.2

    detector = fit_isolation_forest(
        x_train,
        y_train,
        config=AnomalyConfig(n_estimators=50, contamination=0.08, fit_on_normal_only=True),
    )
    scores = detector.anomaly_score(x_test_mod)
    assert scores.shape == (80,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    assert scores[0] > float(np.median(scores))

    high_flags = detector.detect(x_test_mod, threshold=0.95)["is_anomaly"]
    low_flags = detector.detect(x_test_mod, threshold=0.20)["is_anomaly"]
    assert int(np.sum(low_flags)) >= int(np.sum(high_flags))

    eval_report = evaluate_anomaly_vs_failures(detector, x_test_mod, y_test)
    assert "false_positive_analysis" in eval_report
    assert "false_negative_analysis" in eval_report
    assert eval_report["false_positive_analysis"]["explanation"]
    assert eval_report["false_negative_analysis"]["explanation"]


def test_tabular_rul_regressors_and_pytorch_lstm_checkpointing(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    n_rows = 80
    df = pd.DataFrame(
        {
            "unit_number": np.repeat(np.arange(1, 9), 10),
            "time_cycles": np.tile(np.arange(1, 11), 8),
            "f1": rng.normal(0.0, 1.0, size=n_rows),
            "f2": rng.normal(0.0, 1.0, size=n_rows),
            "rul": np.tile(np.linspace(140.0, 5.0, 10), 8),
            "rul_target": np.tile(np.minimum(np.linspace(140.0, 5.0, 10), 125.0), 8),
            "is_last_cycle": np.tile([False] * 9 + [True], 8),
        }
    )
    feature_cols = ["f1", "f2"]
    reg_cfg = CmapssRegressionConfig(rf_n_estimators=20, xgb_n_estimators=20, rul_clip=125.0)
    for fam in ("random_forest", "xgboost"):
        reg = fit_rul_regressor(
            fam,
            df[feature_cols],
            df["rul_target"],
            config=reg_cfg,
        )
        preds = reg.predict(df[feature_cols])
        assert preds.shape == (n_rows,)
        assert np.all((preds >= 0.0) & (preds <= 125.0))
        metrics = evaluate_tabular_rul_model(reg, train_frame=df, val_frame=df, test_frame=df)
        assert metrics["test"]["samples"] == 8

    windows = rng.normal(0.0, 1.0, size=(32, 10, 3)).astype(np.float32)
    lengths = np.array([3, 5, 8, 10] * 8, dtype=np.int64)
    for i, length in enumerate(lengths):
        if length < 10:
            windows[i, : 10 - length, :] = windows[i, 10 - length, :]
    targets = np.linspace(100.0, 10.0, 32).astype(np.float32)
    unit_ids = np.repeat(np.arange(1, 9, dtype=np.int64), 4)
    cycles = np.tile(np.array([1, 2, 3, 4], dtype=np.int64), 8)

    seq_set = SequenceSet(
        x=windows,
        y=targets,
        unit=unit_ids,
        cycle=cycles,
        length=lengths,
    )

    device_obj, msg = resolve_torch_device("cpu")
    assert device_obj.type == "cpu"
    assert "CPU" in msg

    lstm_cfg = LstmConfig(
        hidden_size=16,
        num_layers=1,
        dropout=0.0,
        batch_size=8,
        epochs=4,
        patience=2,
        device="cpu",
    )
    lstm_model = train_lstm(
        seq_set,
        seq_set,
        feature_columns=["s1", "s2", "s3"],
        config=lstm_cfg,
        subset_label="TEST",
        verbose=False,
    )
    assert len(lstm_model.history) == 4
    assert 1 <= lstm_model.best_epoch <= 4

    ckpt_path = tmp_path / "lstm_ckpt.pt"
    lstm_model.save_checkpoint(ckpt_path)
    reloaded = FittedLstmModel.load_checkpoint(ckpt_path)
    preds_before = lstm_model.predict_sequences(seq_set)
    preds_after = reloaded.predict_sequences(seq_set)
    np.testing.assert_allclose(preds_before, preds_after, atol=1e-5)

    lstm_eval = evaluate_lstm_rul_model(
        reloaded,
        train_sequences=seq_set,
        val_sequences=seq_set,
        test_sequences=seq_set,
    )
    assert lstm_eval["test"]["samples"] == 32


def test_fit_single_classifier_rejects_unknown_family() -> None:
    x_df, y = _make_classification_data(60, seed=5)
    with pytest.raises(ValueError, match="Unknown classifier kind"):
        fit_single_classifier(
            "unknown_model",  # type: ignore[arg-type]
            x_df,
            y,
            x_df,
            y,
            config=Ai4iClassificationConfig(),
        )
