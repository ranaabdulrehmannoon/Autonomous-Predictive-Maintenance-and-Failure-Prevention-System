"""End-to-end training, evaluation, explainability, and artifact registration pipelines.

Orchestrates:
1. AI4I 2020 failure classification (Logistic Regression, Random Forest, XGBoost across imbalance
   strategies) and Isolation Forest anomaly detection.
2. NASA C-MAPSS Remaining Useful Life prediction (Random Forest Regressor, XGBoost Regressor,
   and PyTorch LSTM degradation forecasting across FD001-FD004).
3. Unified validation-driven model selection, SHAP/permutation explainability, evaluation figures,
   and SHA-256 verified model registry bundles.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import numpy.typing as npt

from predmaint.config import Settings
from predmaint.data import schemas
from predmaint.evaluation.explainability import (
    EXPLAINABILITY_DISCLAIMER,
    compute_global_shap_summary,
    compute_permutation_feature_importance,
    extract_native_importance,
)
from predmaint.evaluation.metrics import select_best_rul_model
from predmaint.evaluation.plots import (
    plot_ai4i_anomaly_distributions,
    plot_ai4i_confusion_matrices,
    plot_ai4i_pr_and_roc_curves,
    plot_ai4i_threshold_optimization,
    plot_cmapss_actual_vs_predicted,
    plot_cmapss_engine_trajectories,
    plot_feature_importance_and_shap,
    plot_lstm_training_history,
)
from predmaint.features.sequences import SequenceSet
from predmaint.inference.engine import clear_inference_cache
from predmaint.models.anomaly import (
    AnomalyConfig,
    evaluate_anomaly_vs_failures,
    fit_isolation_forest,
)
from predmaint.models.classification import (
    Ai4iClassificationConfig,
    FittedClassifier,
    train_and_compare_ai4i,
)
from predmaint.models.lstm import (
    LstmConfig,
    evaluate_lstm_rul_model,
    train_lstm,
)
from predmaint.models.registry import (
    ModelArtifactWriter,
    ModelEntry,
    compute_model_version,
    is_model_built,
    load_verified_entry,
)
from predmaint.models.regression import (
    REGRESSOR_KINDS,
    CmapssRegressionConfig,
    FittedRulRegressor,
    evaluate_tabular_rul_model,
    fit_rul_regressor,
)
from predmaint.pipelines import ai4i as ai4i_pipeline
from predmaint.pipelines import cmapss as cmapss_pipeline
from predmaint.pipelines.config import Ai4iConfig, CmapssConfig

logger = logging.getLogger(__name__)


def _write_ai4i_markdown_report(summary: dict[str, Any], output_path: Path) -> Path:
    sel_name = summary["selected_model"]
    evals = summary["classification"]["evaluations"]
    sel_val = evals[sel_name]["val"]
    sel_test = evals[sel_name]["test"]
    anom_test = summary["anomaly_detection"]["test_evaluation"]

    lines = [
        "# AI4I 2020 — Machine Failure & Anomaly Detection Evaluation Report",
        "",
        f"- **Model Version:** `{summary['model_version']}`",
        f"- **Dataset Version:** `{summary['dataset_version']}`",
        (
            f"- **Selected Classifier (by Validation PR-AUC):** `{sel_name}` "
            f"(`{summary['selected_imbalance_strategy']}`)"
        ),
        f"- **Validation-Tuned Operating Threshold:** `{sel_test['threshold']:.4f}`",
        "",
        "## 1. Classifier Comparison (Held-Out Test Split, n = 1,500, 51 Failures)",
        "",
        (
            "| Model Family | Strategy | Threshold | Val PR-AUC | Test PR-AUC | "
            "Test ROC-AUC | Precision | Recall | F1 | Brier | Accuracy (vs 96.60% baseline) |"
        ),
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind, ev in evals.items():
        vm = ev["val"]
        tm = ev["test"]
        marker = " **(Selected)**" if kind == sel_name else ""
        lines.append(
            f"| `{kind}`{marker} | `{ev['imbalance_strategy']}` | {tm['threshold']:.3f} | "
            f"{vm['pr_auc']:.4f} | {tm['pr_auc']:.4f} | {tm['roc_auc']:.4f} | "
            f"{tm['precision']:.4f} | {tm['recall']:.4f} | {tm['f1']:.4f} | "
            f"{tm['brier_score']:.4f} | {tm['accuracy']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Class Imbalance Strategy Comparison (Validation Split)",
            "",
            (
                "| Imbalance Strategy | Classifier | Val PR-AUC | Val ROC-AUC | "
                "Val F1 (Tuned) | Val Recall (Tuned) | Val F1 (@ 0.50) |"
            ),
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for strat, strat_models in summary["classification"]["imbalance_comparison"].items():
        for kind, sm in strat_models.items():
            lines.append(
                f"| `{strat}` | `{kind}` | {sm['val_pr_auc']:.4f} | {sm['val_roc_auc']:.4f} | "
                f"{sm['val_f1_tuned']:.4f} | {sm['val_recall_tuned']:.4f} | "
                f"{sm['val_f1_at_0_5']:.4f} |"
            )

    cm = sel_test["confusion_matrix"]
    ov = anom_test["overlap_counts"]
    lines.extend(
        [
            "",
            "## 3. Selected Classifier Performance & Justification",
            "",
            f"- **Selection rationale:** {summary['classification']['selection']['rationale']}",
            (
                f"- **Test Confusion Matrix:** TN = `{cm['tn']}`, FP = `{cm['fp']}`, "
                f"FN = `{cm['fn']}`, TP = `{cm['tp']}`."
            ),
            (
                f"- **Minority Failure Class Recall:** `{sel_test['recall']:.2%}` "
                f"(`{cm['tp']}/{cm['tp'] + cm['fn']}` failures caught) "
                f"at `{sel_test['precision']:.2%}` precision "
                f"(`Val PR-AUC = {sel_val['pr_auc']:.4f}`)."
            ),
            "",
            "## 4. Unsupervised Isolation Forest Anomaly Detection",
            "",
            (
                f"- **Calibrated Anomaly Threshold:** `{anom_test['threshold']:.4f}` "
                f"(target contamination = "
                f"`{summary['anomaly_detection']['config']['contamination']:.3f}`)"
            ),
            (
                f"- **Mean Anomaly Score (Normal vs. Failure):** "
                f"`{anom_test['mean_score_normal']:.4f}` vs. "
                f"`{anom_test['mean_score_failure']:.4f}` "
                f"(AUROC against failure labels = `{anom_test['roc_auc_vs_failure']:.4f}`, "
                f"failure rate enrichment = `{anom_test['failure_rate_enrichment_factor']:.2f}x`)"
            ),
            (
                f"- **Overlap vs. Failure Labels:** TP = `{ov['anomalous_and_failed_tp']}`, "
                f"FP (anomalous non-failures) = `{ov['anomalous_but_healthy_fp']}`, "
                f"FN (normal-envelope failures) = `{ov['normal_envelope_but_failed_fn']}`, "
                f"TN = `{ov['normal_and_healthy_tn']}`."
            ),
            f"- **Why FP occur:** {anom_test['false_positive_analysis']['explanation']}",
            f"- **Why FN occur:** {anom_test['false_negative_analysis']['explanation']}",
            "",
            "## 5. Top Global Feature Attributions (SHAP & Permutation Importance)",
            "",
            (
                "| Rank | Feature | Description | Mean \\|SHAP\\| | "
                "Permutation Importance | Direction |"
            ),
            "| ---: | :--- | :--- | ---: | ---: | :--- |",
        ]
    )
    perm_map = summary["explainability"]["permutation_importance"]
    for idx, item in enumerate(
        summary["explainability"]["shap_summary"]["top_features"][:10], start=1
    ):
        fname = item["feature"]
        lines.append(
            f"| {idx} | `{fname}` | {item['description']} | {item['mean_abs_shap']:.5f} | "
            f"{perm_map.get(fname, 0.0):.4f} | `{item['direction']}` |"
        )

    lines.extend(
        [
            "",
            f"> **Methodology Note:** {EXPLAINABILITY_DISCLAIMER}",
            "",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def train_ai4i_pipeline(
    settings: Settings,
    *,
    classification_config: Ai4iClassificationConfig | None = None,
    anomaly_config: AnomalyConfig | None = None,
    dataset_config: Ai4iConfig | None = None,
    force: bool = False,
    verbose: bool = True,
    track: bool = True,
    tags: dict[str, str] | None = None,
) -> ModelEntry:
    """Train, evaluate, explain, and register AI4I failure classification and anomaly models.

    The new bundle is a candidate: training never changes which version is in
    production (see ``predmaint.mlops.lifecycle``). With ``track`` and an
    MLflow tracking URI configured, the run is logged to MLflow; ``tags`` are
    added to that run (for example the retraining run that started it).
    """
    built = ai4i_pipeline.run(settings, dataset_config, force=False)
    dataset = ai4i_pipeline.load_processed(settings, built.version)
    dataset_version = str(dataset.metadata["version"])

    clf_cfg = classification_config or Ai4iClassificationConfig()
    anom_cfg = anomaly_config or AnomalyConfig()

    version_config = {
        "classification_config": clf_cfg.model_dump(mode="json"),
        "anomaly_config": anom_cfg.model_dump(mode="json"),
    }
    model_version = compute_model_version(
        task="ai4i",
        dataset_version=dataset_version,
        config=version_config,
    )

    if not force and is_model_built(settings.registry_dir, "ai4i", model_version):
        if verbose:
            print(f"[AI4I] Verified model bundle {model_version} already registered.", flush=True)
        entry = load_verified_entry(settings.registry_dir, "ai4i", model_version)
        _after_training(settings, entry, track=track, tags=tags, verbose=verbose)
        return entry

    t0 = time.perf_counter()
    feature_cols = dataset.feature_columns

    x_train = dataset.features("train")
    y_train: npt.NDArray[np.int64] = np.asarray(
        dataset.target("train").to_numpy(dtype=np.int64), dtype=np.int64
    )
    x_val = dataset.features("val")
    y_val: npt.NDArray[np.int64] = np.asarray(
        dataset.target("val").to_numpy(dtype=np.int64), dtype=np.int64
    )
    x_test = dataset.features("test")
    y_test: npt.NDArray[np.int64] = np.asarray(
        dataset.target("test").to_numpy(dtype=np.int64), dtype=np.int64
    )

    if verbose:
        print(
            f"[AI4I] Training & comparing Logistic Regression, Random Forest, and XGBoost "
            f"on {len(x_train):,} train / {len(x_val):,} val / {len(x_test):,} test rows...",
            flush=True,
        )

    clf_results = train_and_compare_ai4i(
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
        config=clf_cfg,
    )
    selected_name: str = clf_results["selected_model"]
    models_dict: dict[str, FittedClassifier] = clf_results["models"]
    evals_dict: dict[str, dict[str, Any]] = clf_results["evaluations"]
    best_classifier = models_dict[selected_name]

    if verbose:
        best_val = evals_dict[selected_name]["val"]
        best_test = evals_dict[selected_name]["test"]
        print(
            f"[AI4I] Selected winner: {selected_name} "
            f"(Val PR-AUC={best_val['pr_auc']:.4f}, Test PR-AUC={best_test['pr_auc']:.4f}, "
            f"Test F1={best_test['f1']:.4f}, Recall={best_test['recall']:.4f}, "
            f"Precision={best_test['precision']:.4f})",
            flush=True,
        )

    if verbose:
        print("[AI4I] Training Isolation Forest anomaly detector...", flush=True)
    anomaly_detector = fit_isolation_forest(x_train, y_train, config=anom_cfg)
    mode_cols = [c for c in ai4i_pipeline.MODE_LABEL_COLUMNS if c in dataset.frames["test"].columns]
    mode_labels_test = dataset.frames["test"][mode_cols] if mode_cols else None
    anom_val_eval = evaluate_anomaly_vs_failures(anomaly_detector, x_val, y_val)
    anom_test_eval = evaluate_anomaly_vs_failures(
        anomaly_detector, x_test, y_test, mode_labels=mode_labels_test
    )

    if verbose:
        print("[AI4I] Computing SHAP attributions & permutation feature importance...", flush=True)
    native_imp = extract_native_importance(best_classifier.estimator, feature_cols)
    perm_imp = compute_permutation_feature_importance(
        best_classifier.estimator,
        x_test,
        y_test,
        scoring="average_precision",
        random_state=clf_cfg.seed,
    )
    shap_summary = compute_global_shap_summary(
        best_classifier.estimator,
        x_train,
        x_test,
        model_family=best_classifier.name,
        random_state=clf_cfg.seed,
    )

    # Generate evaluation plots under reports/models/ai4i/figures/
    report_dir = settings.reports_dir / "models" / "ai4i"
    figures_dir = report_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    family_probs_test = {kind: models_dict[kind].predict_proba(x_test) for kind in models_dict}
    family_thresholds = {kind: float(models_dict[kind].threshold) for kind in models_dict}
    family_test_metrics = {kind: evals_dict[kind]["test"] for kind in evals_dict}

    fig_pr_roc = plot_ai4i_pr_and_roc_curves(
        y_test,
        family_probs_test,
        family_thresholds,
        family_test_metrics,
        figures_dir / "01_pr_and_roc_curves.png",
    )
    fig_thresh = plot_ai4i_threshold_optimization(
        y_val,
        best_classifier.predict_proba(x_val),
        best_classifier.threshold,
        selected_name,
        figures_dir / "02_threshold_optimization.png",
    )
    fig_cm = plot_ai4i_confusion_matrices(
        family_test_metrics,
        figures_dir / "03_confusion_matrices.png",
    )
    fig_anom = plot_ai4i_anomaly_distributions(
        anomaly_detector.anomaly_score(x_test),
        y_test,
        anomaly_detector.threshold,
        figures_dir / "04_anomaly_score_distributions.png",
    )
    fig_shap = plot_feature_importance_and_shap(
        perm_imp,
        shap_summary,
        figures_dir / "05_feature_importance_and_shap.png",
        title=f"AI4I 2020 — Global Explainability ({selected_name})",
        subtitle=(
            "Left: Permutation importance on test PR-AUC. Right: Mean absolute SHAP attribution "
            "across test records. Attributions reflect statistical model association, not "
            "causation."
        ),
    )

    elapsed_sec = round(time.perf_counter() - t0, 3)

    explainability_payload = {
        "selected_model": selected_name,
        "native_importance": native_imp,
        "permutation_importance": perm_imp,
        "shap_summary": shap_summary,
        "disclaimer": EXPLAINABILITY_DISCLAIMER,
    }

    summary_payload: dict[str, Any] = {
        "task": "ai4i",
        "model_version": model_version,
        "dataset_version": dataset_version,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "training_duration_seconds": elapsed_sec,
        "selected_model": selected_name,
        "selected_imbalance_strategy": best_classifier.imbalance_strategy,
        "decision_threshold": round(float(best_classifier.threshold), 6),
        "feature_columns": feature_cols,
        "classification": {
            "config": clf_results["config"],
            "selection": clf_results["selection"],
            "imbalance_comparison": clf_results["imbalance_comparison"],
            "evaluations": evals_dict,
        },
        "anomaly_detection": {
            "config": anom_cfg.model_dump(mode="json"),
            "validation_evaluation": anom_val_eval,
            "test_evaluation": anom_test_eval,
        },
        "explainability": explainability_payload,
        "figures": [
            str(fig_pr_roc.relative_to(settings.reports_dir)),
            str(fig_thresh.relative_to(settings.reports_dir)),
            str(fig_cm.relative_to(settings.reports_dir)),
            str(fig_anom.relative_to(settings.reports_dir)),
            str(fig_shap.relative_to(settings.reports_dir)),
        ],
    }

    with ModelArtifactWriter(settings.registry_dir, "ai4i", model_version) as writer:
        joblib.dump(best_classifier, writer.directory / "best_classifier.joblib")
        joblib.dump(models_dict, writer.directory / "all_classifiers.joblib")
        joblib.dump(anomaly_detector, writer.directory / "anomaly_detector.joblib")
        shutil.copy2(
            dataset.directory / "preprocessor.joblib",
            writer.directory / "preprocessor.joblib",
        )
        (writer.directory / "feature_names.json").write_text(
            json.dumps({"feature_columns": feature_cols}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        (writer.directory / "explainability.json").write_text(
            json.dumps(explainability_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        (writer.directory / "evaluation_report.json").write_text(
            json.dumps(summary_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        writer.set_metadata(
            dataset_name="ai4i",
            dataset_version=dataset_version,
            raw_files=dataset.metadata["raw_files"],
            feature_columns=feature_cols,
            target_column=dataset.metadata["target_column"],
            selected_model=selected_name,
            selected_imbalance_strategy=best_classifier.imbalance_strategy,
            decision_threshold=round(float(best_classifier.threshold), 6),
            anomaly_threshold=round(float(anomaly_detector.threshold), 6),
            validation_metrics=evals_dict[selected_name]["val"],
            test_metrics=evals_dict[selected_name]["test"],
            anomaly_test_summary={
                "roc_auc_vs_failure": anom_test_eval["roc_auc_vs_failure"],
                "pr_auc_vs_failure": anom_test_eval["pr_auc_vs_failure"],
                "anomaly_rate": anom_test_eval["anomaly_rate"],
            },
            training_config=version_config,
            training_duration_seconds=elapsed_sec,
        )

    (report_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_ai4i_markdown_report(summary_payload, report_dir / "SUMMARY.md")
    clear_inference_cache()

    entry = load_verified_entry(settings.registry_dir, "ai4i", model_version)
    _after_training(settings, entry, track=track, tags=tags, verbose=verbose)
    return entry


def _write_cmapss_markdown_report(summary: dict[str, Any], output_path: Path) -> Path:
    subset = summary["subset"]
    sel_fam = summary["selected_model"]
    lstm_tr = summary["lstm_training"]
    lines = [
        f"# NASA C-MAPSS {subset} — Remaining Useful Life (RUL) Evaluation Report",
        "",
        f"- **Model Version:** `{summary['model_version']}`",
        f"- **Dataset Version:** `{summary['dataset_version']}`",
        f"- **Selected Model (by Validation RMSE):** `{sel_fam}`",
        f"- **LSTM Training Device:** `{lstm_tr['device_used']}` "
        f"(Best Epoch `{lstm_tr['best_epoch']}` / `{lstm_tr['epochs_ran']}`)",
        "",
        "## 1. RUL Model Comparison (Validation & Official Test Final Cycles)",
        "",
        (
            "| Model Family | Val RMSE | Val MAE | Test RMSE (Capped) | Test MAE (Capped) | "
            "Test $R^2$ | NASA PHM08 Score | Critical RUL ($\\le 30$) RMSE |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fam, metrics_pair in summary["models"].items():
        vm = metrics_pair["val"]
        tm = metrics_pair["test"]
        crit_rmse = tm["critical_rul_le_30"]["rmse"]
        crit_str = f"{crit_rmse:.2f}" if crit_rmse is not None else "N/A"
        marker = " **(Selected)**" if fam == sel_fam else ""
        lines.append(
            f"| `{fam}`{marker} | {vm['rmse']:.3f} | {vm['mae']:.3f} | "
            f"**{tm['rmse']:.3f}** | **{tm['mae']:.3f}** | {tm['r2']:.4f} | "
            f"{tm['nasa_phm08_score']:.1f} | {crit_str} |"
        )

    sel_test = summary["models"][sel_fam]["test"]
    per_eng = sel_test["per_engine"]
    lines.extend(
        [
            "",
            "## 2. Per-Engine Prediction Analysis (Official Test Engines)",
            "",
            f"- **Selection rationale:** {summary['selection']['rationale']}",
            (
                f"- **Evaluated Test Engines:** `{sel_test['samples']}` engines at their "
                "final observed cycle."
            ),
            (
                f"- **Error Distribution:** Median |Error| = `{per_eng['median_abs_error']:.2f}` "
                f"cycles, 90th Percentile |Error| = `{per_eng['p90_abs_error']:.2f}` cycles, "
                f"Late/Over-estimated Share = `{sel_test['late_prediction_share']:.1%}`."
            ),
            f"- **Critical Horizon ($\\text{{True RUL}} \\le 30$ cycles):** "
            f"`{sel_test['critical_rul_le_30']['count']}` engines, "
            f"RMSE = `{sel_test['critical_rul_le_30']['rmse']}`, "
            f"MAE = `{sel_test['critical_rul_le_30']['mae']}`.",
            "",
            "### Top 5 Highest-Error Test Engines (Selected Model)",
            "",
            (
                "| Engine Unit # | True RUL (cycles) | Predicted RUL (cycles) | "
                "Error (`pred - true`) | Abs Error | Direction |"
            ),
            "| ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for row in per_eng["worst_5_engines"]:
        lines.append(
            f"| {row['unit_number']} | {row['true_rul']:.1f} | {row['predicted_rul']:.2f} | "
            f"{row['error']:+.2f} | {row['abs_error']:.2f} | {row['direction']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Top Tabular RUL Feature Attributions (SHAP)",
            "",
            "| Rank | Feature | Description | Mean \\|SHAP\\| (cycles) | Direction |",
            "| ---: | :--- | :--- | ---: | ---: |",
        ]
    )
    for idx, item in enumerate(
        summary["explainability"]["shap_summary"]["top_features"][:10], start=1
    ):
        lines.append(
            f"| {idx} | `{item['feature']}` | {item['description']} | "
            f"{item['mean_abs_shap']:.4f} | `{item['direction']}` |"
        )

    lines.extend(
        [
            "",
            f"> **Methodology Note:** {EXPLAINABILITY_DISCLAIMER}",
            "",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def train_cmapss_pipeline(
    settings: Settings,
    subset: str,
    *,
    regression_config: CmapssRegressionConfig | None = None,
    lstm_config: LstmConfig | None = None,
    max_train_engines: int | None = None,
    dataset_config: CmapssConfig | None = None,
    force: bool = False,
    verbose: bool = True,
    track: bool = True,
    tags: dict[str, str] | None = None,
) -> ModelEntry:
    """Train, evaluate, explain, and register C-MAPSS RUL models (RF, XGBoost, PyTorch LSTM).

    The new bundle is a candidate; see :func:`train_ai4i_pipeline`.
    """
    subset_upper = str(subset).upper()
    if subset_upper not in schemas.CMAPSS_SUBSET_NAMES:
        raise ValueError(f"Unknown C-MAPSS subset {subset!r}")

    data_cfg = dataset_config or CmapssConfig(subset=subset_upper)
    if data_cfg.subset != subset_upper:
        raise ValueError(f"dataset_config is for {data_cfg.subset}, not {subset_upper}")
    built = cmapss_pipeline.run(settings, data_cfg, force=False)
    dataset = cmapss_pipeline.load_processed(settings, subset_upper, built.version)
    dataset_version = str(dataset.metadata["version"])

    reg_cfg = regression_config or CmapssRegressionConfig()
    seq_cfg = lstm_config or LstmConfig()
    task_name = f"cmapss_{subset_upper.lower()}"

    version_config = {
        "subset": subset_upper,
        "regression_config": reg_cfg.model_dump(mode="json"),
        "lstm_config": seq_cfg.model_dump(mode="json"),
        "max_train_engines": max_train_engines,
    }
    model_version = compute_model_version(
        task=task_name,
        dataset_version=dataset_version,
        config=version_config,
    )

    if not force and is_model_built(settings.registry_dir, task_name, model_version):
        if verbose:
            print(
                f"[C-MAPSS {subset_upper}] Verified model bundle {model_version} "
                "already registered.",
                flush=True,
            )
        entry = load_verified_entry(settings.registry_dir, task_name, model_version)
        _after_training(settings, entry, track=track, tags=tags, verbose=verbose)
        return entry

    t0 = time.perf_counter()
    feature_cols = dataset.tabular_features
    seq_feature_cols: list[str] = list(dataset.metadata["sequences"]["feature_columns"])
    rul_cap = int(dataset.metadata["config"]["rul_clip"] or 125)

    train_df = dataset.frames["train"]
    val_df = dataset.frames["val"]
    test_df = dataset.frames["test"]

    train_seq = dataset.sequences("train")
    val_seq = dataset.sequences("val")
    test_seq = dataset.sequences("test")

    if max_train_engines is not None and max_train_engines > 0:
        kept_units = sorted(train_df[schemas.CMAPSS_UNIT].unique())[:max_train_engines]
        kept_set = {int(u) for u in kept_units}
        train_df = train_df.loc[train_df[schemas.CMAPSS_UNIT].isin(kept_set)].reset_index(drop=True)
        seq_mask = np.isin(train_seq.unit, list(kept_set))
        train_seq = SequenceSet(
            x=train_seq.x[seq_mask],
            y=train_seq.y[seq_mask],
            unit=train_seq.unit[seq_mask],
            cycle=train_seq.cycle[seq_mask],
            length=train_seq.length[seq_mask],
        )

    if verbose:
        print(
            f"[C-MAPSS {subset_upper}] Training Random Forest & XGBoost RUL regressors on "
            f"{len(train_df):,} cycles ({len(feature_cols)} engineered features)...",
            flush=True,
        )

    tabular_models: dict[str, FittedRulRegressor] = {}
    models_eval: dict[str, dict[str, Any]] = {}
    test_predictions: dict[str, np.ndarray] = {}
    last_test_df = test_df.loc[test_df["is_last_cycle"]].reset_index(drop=True)

    for family in REGRESSOR_KINDS:
        reg_model = fit_rul_regressor(
            family,
            train_df[feature_cols],
            train_df["rul_target"],
            config=reg_cfg,
        )
        tabular_models[family] = reg_model
        eval_dict = evaluate_tabular_rul_model(
            reg_model,
            train_frame=train_df,
            val_frame=val_df,
            test_frame=test_df,
        )
        models_eval[family] = eval_dict
        test_predictions[family] = reg_model.predict(last_test_df[feature_cols])
        if verbose:
            vm = eval_dict["val"]
            tm = eval_dict["test"]
            print(
                f"  -> [{subset_upper} | {family}] Val RMSE={vm['rmse']:.2f} "
                f"| Official Test RMSE={tm['rmse']:.2f}, MAE={tm['mae']:.2f}, R2={tm['r2']:.3f}",
                flush=True,
            )

    lstm_model = train_lstm(
        train_seq,
        val_seq,
        feature_columns=seq_feature_cols,
        config=seq_cfg,
        subset_label=subset_upper,
        verbose=verbose,
    )
    lstm_eval = evaluate_lstm_rul_model(
        lstm_model,
        train_sequences=train_seq,
        val_sequences=val_seq,
        test_sequences=test_seq,
        unclipped_test_rul=last_test_df["rul"].to_numpy(dtype=np.float64),
    )
    models_eval["lstm"] = {
        "train": lstm_eval["train"],
        "val": lstm_eval["val"],
        "test": lstm_eval["test"],
        "test_unclipped": lstm_eval.get("test_unclipped"),
    }
    test_predictions["lstm"] = lstm_model.predict_sequences(test_seq)

    if verbose:
        vm = lstm_eval["val"]
        tm = lstm_eval["test"]
        print(
            f"  -> [{subset_upper} | lstm] Val RMSE={vm['rmse']:.2f} "
            f"| Official Test RMSE={tm['rmse']:.2f}, MAE={tm['mae']:.2f}, R2={tm['r2']:.3f}",
            flush=True,
        )

    selected_family, selection_summary = select_best_rul_model(models_eval)

    if verbose:
        sel_tm = models_eval[selected_family]["test"]
        print(
            f"[C-MAPSS {subset_upper}] Validation winner: {selected_family} "
            f"(Test RMSE={sel_tm['rmse']:.2f} cycles, MAE={sel_tm['mae']:.2f} cycles)",
            flush=True,
        )

    # Explainability on best tabular RUL regressor
    best_tabular_family = selected_family if selected_family in tabular_models else "xgboost"
    best_tab_model = tabular_models[best_tabular_family]
    native_imp = extract_native_importance(best_tab_model.estimator, feature_cols)
    shap_summary = compute_global_shap_summary(
        best_tab_model.estimator,
        train_df[feature_cols],
        last_test_df[feature_cols],
        model_family=best_tabular_family,
        random_state=reg_cfg.seed,
    )

    # Build per-engine full-lifecycle trajectories on 4 validation engines for visualization
    val_unit_ids = sorted(int(u) for u in val_df[schemas.CMAPSS_UNIT].unique())[:4]
    trajectories: list[dict[str, Any]] = []
    for uid in val_unit_ids:
        u_df = (
            val_df.loc[val_df[schemas.CMAPSS_UNIT] == uid]
            .sort_values(schemas.CMAPSS_CYCLE)
            .reset_index(drop=True)
        )
        # Build 1 window per cycle (with pad_short=True for early cycles) for full trajectory
        u_windows: list[np.ndarray] = []
        u_lengths: list[int] = []
        seq_mat = u_df[seq_feature_cols].to_numpy(dtype=np.float32)
        win_len = lstm_model.sequence_window
        for end_idx in range(1, len(u_df) + 1):
            block = seq_mat[max(0, end_idx - win_len) : end_idx]
            real_len = len(block)
            if real_len < win_len:
                pad = np.repeat(block[:1], win_len - real_len, axis=0)
                block = np.concatenate([pad, block], axis=0)
            u_windows.append(block)
            u_lengths.append(real_len)
        u_seq_arr = np.stack(u_windows, axis=0)
        u_len_arr = np.asarray(u_lengths, dtype=np.int64)
        lstm_traj = lstm_model.predict_sequences(u_seq_arr, lengths=u_len_arr)

        trajectories.append(
            {
                "unit_id": uid,
                "cycles": [int(c) for c in u_df[schemas.CMAPSS_CYCLE].tolist()],
                "true_rul": [round(float(r), 2) for r in u_df["rul_target"].tolist()],
                "predictions": {
                    "random_forest": [
                        round(float(p), 2)
                        for p in tabular_models["random_forest"]
                        .predict(u_df[feature_cols])
                        .tolist()
                    ],
                    "xgboost": [
                        round(float(p), 2)
                        for p in tabular_models["xgboost"].predict(u_df[feature_cols]).tolist()
                    ],
                    "lstm": [round(float(p), 2) for p in lstm_traj.tolist()],
                },
            }
        )

    # Generate C-MAPSS figures under reports/models/cmapss/<subset>/figures/
    report_dir = settings.reports_dir / "models" / "cmapss" / subset_upper
    figures_dir = report_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    y_test_true = last_test_df["rul_target"].to_numpy(dtype=np.float64)
    test_metrics_only = {fam: m["test"] for fam, m in models_eval.items()}

    fig_avp = plot_cmapss_actual_vs_predicted(
        y_test_true,
        test_predictions,
        test_metrics_only,
        subset_upper,
        figures_dir / "01_actual_vs_predicted_rul.png",
    )
    fig_traj = plot_cmapss_engine_trajectories(
        trajectories,
        subset_upper,
        figures_dir / "02_per_engine_degradation_tracking.png",
    )
    fig_hist = plot_lstm_training_history(
        [{k: float(v) for k, v in row.items()} for row in lstm_model.history],
        lstm_model.best_epoch,
        subset_upper,
        lstm_model.device_used,
        figures_dir / "03_lstm_training_history.png",
    )
    fig_imp = plot_feature_importance_and_shap(
        native_imp,
        shap_summary,
        figures_dir / "04_rul_feature_importance.png",
        title=(
            f"NASA C-MAPSS {subset_upper} — RUL Feature Importance & SHAP ({best_tabular_family})"
        ),
        subtitle=(
            "Rolling sensor means, baseline trends, and condition-normalized sensors dominate "
            "RUL attribution. Attributions reflect learned model association, not isolated "
            "physical causation."
        ),
    )

    elapsed_sec = round(time.perf_counter() - t0, 3)

    explainability_payload = {
        "explained_tabular_model": best_tabular_family,
        "native_importance": native_imp,
        "shap_summary": shap_summary,
        "disclaimer": EXPLAINABILITY_DISCLAIMER,
    }

    summary_payload: dict[str, Any] = {
        "task": task_name,
        "subset": subset_upper,
        "model_version": model_version,
        "dataset_version": dataset_version,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "training_duration_seconds": elapsed_sec,
        "selected_model": selected_family,
        "selection": selection_summary,
        "rul_upper_cap": rul_cap,
        "tabular_feature_count": len(feature_cols),
        "sequence_feature_count": len(seq_feature_cols),
        "sequence_window": lstm_model.sequence_window,
        "models": models_eval,
        "lstm_training": {
            "config": seq_cfg.model_dump(mode="json"),
            "device_used": lstm_model.device_used,
            "best_epoch": lstm_model.best_epoch,
            "best_val_rmse": lstm_model.best_val_rmse,
            "epochs_ran": len(lstm_model.history),
            "history": lstm_model.history,
        },
        "explainability": explainability_payload,
        "sample_validation_trajectories": trajectories,
        "figures": [
            str(fig_avp.relative_to(settings.reports_dir)),
            str(fig_traj.relative_to(settings.reports_dir)),
            str(fig_hist.relative_to(settings.reports_dir)),
            str(fig_imp.relative_to(settings.reports_dir)),
        ],
    }

    with ModelArtifactWriter(settings.registry_dir, task_name, model_version) as writer:
        joblib.dump(tabular_models, writer.directory / "tabular_regressors.joblib")
        lstm_model.save_checkpoint(writer.directory / "lstm_checkpoint.pt")
        shutil.copy2(
            dataset.directory / "preprocessor.joblib",
            writer.directory / "preprocessor.joblib",
        )
        (writer.directory / "feature_names.json").write_text(
            json.dumps(
                {
                    "tabular_features": feature_cols,
                    "sequence_features": seq_feature_cols,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        (writer.directory / "explainability.json").write_text(
            json.dumps(explainability_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        (writer.directory / "evaluation_report.json").write_text(
            json.dumps(summary_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        writer.set_metadata(
            subset=subset_upper,
            dataset_name="nasa_cmapss",
            dataset_version=dataset_version,
            raw_files=dataset.metadata["raw_files"],
            feature_columns=feature_cols,
            sequence_feature_columns=seq_feature_cols,
            rul_upper_cap=rul_cap,
            selected_model=selected_family,
            validation_metrics=models_eval[selected_family]["val"],
            test_metrics=models_eval[selected_family]["test"],
            all_model_test_rmse={fam: m["test"]["rmse"] for fam, m in models_eval.items()},
            lstm_device_used=lstm_model.device_used,
            lstm_best_epoch=lstm_model.best_epoch,
            training_config=version_config,
            training_duration_seconds=elapsed_sec,
        )

    (report_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_cmapss_markdown_report(summary_payload, report_dir / "SUMMARY.md")
    clear_inference_cache()

    entry = load_verified_entry(settings.registry_dir, task_name, model_version)
    _after_training(settings, entry, track=track, tags=tags, verbose=verbose)
    return entry


def _after_training(
    settings: Settings,
    entry: ModelEntry,
    *,
    track: bool,
    tags: dict[str, str] | None,
    verbose: bool,
) -> None:
    """Build the drift reference of the bundle's dataset and log the bundle to MLflow.

    Neither step can lose the trained bundle: a failure is reported, and the
    step can be repeated later with ``predmaint-mlops reference`` or
    ``predmaint-mlops track``.
    """
    from predmaint.mlops import drift, tracking

    try:
        drift.ensure_reference(settings, entry)
    except Exception as exc:
        logger.warning("Drift reference for %s@%s not built: %s", entry.task, entry.version, exc)
    if not (track and settings.mlflow_tracking_uri):
        return
    try:
        result = tracking.track_bundle(settings, entry, tags=tags)
    except tracking.TrackingError as exc:
        logger.warning("%s@%s was not logged to MLflow: %s", entry.task, entry.version, exc)
        if verbose:
            print(f"[MLflow] not logged: {exc}", flush=True)
        return
    if verbose:
        print(
            f"[MLflow] {entry.task}@{entry.version}: run {result['run_id']} "
            f"(registered model {result['registered_model']} v{result['model_version']})",
            flush=True,
        )
