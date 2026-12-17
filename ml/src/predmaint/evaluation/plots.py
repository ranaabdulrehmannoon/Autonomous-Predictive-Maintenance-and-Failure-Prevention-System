"""Evaluation visualizations for AI4I failure classification, anomaly detection, and C-MAPSS RUL.

Every plot uses the shared visual grammar in :mod:`predmaint.eda.style` and writes
deterministic PNG figures under ``reports/models/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sklearn.metrics import precision_recall_curve, roc_curve

from predmaint.eda import style

MODEL_PALETTE: dict[str, str] = {
    "logistic_regression": style.BLUE,
    "random_forest": style.AQUA,
    "xgboost": style.ORANGE,
    "lstm": style.YELLOW,
    "isolation_forest": style.ORANGE,
}


def _color_for_model(model_family: str, idx: int = 0) -> str:
    return MODEL_PALETTE.get(model_family, style.CATEGORICAL[idx % len(style.CATEGORICAL)])


def plot_ai4i_pr_and_roc_curves(
    y_true: npt.NDArray[np.int64],
    model_probabilities: dict[str, npt.NDArray[np.float64]],
    model_thresholds: dict[str, float],
    model_metrics: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot PR and ROC curves on the test set with validation-tuned operating points."""
    style.apply_style()
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    prevalence = float(np.mean(y_true))
    ax_pr.axhline(
        prevalence,
        color=style.NEUTRAL,
        linestyle="--",
        linewidth=1.1,
        label=f"No-skill baseline ({prevalence:.3f})",
    )
    ax_roc.plot(
        [0, 1],
        [0, 1],
        color=style.NEUTRAL,
        linestyle="--",
        linewidth=1.1,
        label="Random classifier (0.500)",
    )

    for idx, (model_key, probs) in enumerate(model_probabilities.items()):
        family = model_key.split("__")[0]
        color = _color_for_model(family, idx)
        metrics = model_metrics[model_key]
        pr_auc = float(metrics["pr_auc"])
        roc_auc = float(metrics["roc_auc"])
        threshold = float(model_thresholds[model_key])

        prec, rec, _ = precision_recall_curve(y_true, probs)
        fpr, tpr, _ = roc_curve(y_true, probs)

        label_short = model_key.replace("__", " / ")
        ax_pr.plot(
            rec, prec, color=color, linewidth=2.0, label=f"{label_short} (PR-AUC={pr_auc:.3f})"
        )
        ax_roc.plot(
            fpr, tpr, color=color, linewidth=2.0, label=f"{label_short} (ROC-AUC={roc_auc:.3f})"
        )

        # Operating point at tuned threshold
        op_prec = float(metrics["precision"])
        op_rec = float(metrics["recall"])
        ax_pr.scatter(
            [op_rec],
            [op_prec],
            color=color,
            s=55,
            zorder=5,
            edgecolors=style.INK,
            linewidths=0.8,
        )
        ax_pr.annotate(
            f"τ={threshold:.2f}",
            xy=(op_rec, op_prec),
            xytext=(6, -10),
            textcoords="offset points",
            fontsize=8,
            color=style.INK_SECONDARY,
        )

    ax_pr.set_title("Precision-Recall Curve (Minority Failure Class)")
    ax_pr.set_xlabel("Recall (Fraction of true failures caught)")
    ax_pr.set_ylabel("Precision (Fraction of alarms that are true failures)")
    ax_pr.set_xlim(0.0, 1.02)
    ax_pr.set_ylim(0.0, 1.05)
    ax_pr.legend(loc="lower left")

    ax_roc.set_title("Receiver Operating Characteristic (ROC)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_xlim(0.0, 1.02)
    ax_roc.set_ylim(0.0, 1.05)
    ax_roc.legend(loc="lower right")

    return style.finish(
        fig,
        output_path,
        title="AI4I 2020 — Failure Classification PR & ROC Curves (Held-Out Test Split)",
        subtitle=(
            "Markers (τ) show validation-tuned probability thresholds transferred without leakage "
            "to the 1,500-row held-out test split."
        ),
    )


def plot_ai4i_threshold_optimization(
    y_val: npt.NDArray[np.int64],
    val_probabilities: npt.NDArray[np.float64],
    best_threshold: float,
    model_label: str,
    output_path: Path,
) -> Path:
    """Plot Precision, Recall, and F1 across probability thresholds on the validation split."""
    style.apply_style()
    fig, ax = plt.subplots(figsize=(9.5, 4.8))

    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probabilities)
    p = precisions[:-1]
    r = recalls[:-1]
    f1 = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)

    ax.plot(thresholds, p, color=style.BLUE, linewidth=1.8, label="Precision")
    ax.plot(thresholds, r, color=style.ORANGE, linewidth=1.8, label="Recall")
    ax.plot(thresholds, f1, color=style.AQUA, linewidth=2.2, label="F1-score")

    ax.axvline(
        best_threshold,
        color=style.INK,
        linestyle="--",
        linewidth=1.3,
        label=f"Selected validation threshold τ = {best_threshold:.3f}",
    )
    ax.axvline(
        0.50,
        color=style.NEUTRAL,
        linestyle=":",
        linewidth=1.1,
        label="Default threshold τ = 0.500",
    )

    ax.set_title(f"Validation Threshold Sweep — {model_label}")
    ax.set_xlabel("Predicted Failure Probability Threshold (τ)")
    ax.set_ylabel("Metric Value")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="center left")

    return style.finish(
        fig,
        output_path,
        title="AI4I 2020 — Precision-Recall-F1 Threshold Optimization (Validation Split)",
        subtitle=(
            "Threshold selection maximizes F1 on the stratified validation set to balance "
            "missed machine failures against false maintenance alarms."
        ),
    )


def plot_ai4i_confusion_matrices(
    model_metrics: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot side-by-side confusion matrices for the compared classifier families on test data."""
    style.apply_style()
    n_models = len(model_metrics)
    fig, axes = plt.subplots(1, n_models, figsize=(4.2 * n_models, 4.6))
    axes_list = [axes] if n_models == 1 else list(axes)

    for ax, (model_key, metrics) in zip(axes_list, model_metrics.items(), strict=True):
        cm = metrics["confusion_matrix"]
        matrix = np.array(
            [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
            dtype=np.int64,
        )
        im = ax.imshow(matrix, cmap=style.SEQUENTIAL)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        labels = [["TN", "FP"], ["FN", "TP"]]
        max_val = float(np.max(matrix)) if np.max(matrix) > 0 else 1.0
        for r_idx in range(2):
            for c_idx in range(2):
                val = int(matrix[r_idx, c_idx])
                text_color = "#ffffff" if val > 0.55 * max_val else style.INK
                ax.text(
                    c_idx,
                    r_idx,
                    f"{labels[r_idx][c_idx]}\n{val:,}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontweight="bold",
                    fontsize=9.5,
                )

        ax.set_xticks([0, 1], labels=["Pred Normal (0)", "Pred Failure (1)"])
        ax.set_yticks([0, 1], labels=["True Normal (0)", "True Failure (1)"])
        ax.grid(False)
        short_title = model_key.replace("__", "\n")
        f1_val = float(metrics["f1"])
        rec_val = float(metrics["recall"])
        prec_val = float(metrics["precision"])
        ax.set_title(
            f"{short_title}\nF1={f1_val:.3f} | P={prec_val:.2f} | R={rec_val:.2f}", fontsize=9.5
        )

    return style.finish(
        fig,
        output_path,
        title="AI4I 2020 — Held-Out Test Confusion Matrices at Tuned Thresholds",
        subtitle=(
            "Evaluated on 1,500 test records (1,449 normal, 51 failures). Majority-class accuracy "
            "baseline is 96.60%; minority-class recall and precision govern operational utility."
        ),
    )


def plot_ai4i_anomaly_distributions(
    scores: npt.NDArray[np.float64],
    y_true: npt.NDArray[np.int64],
    threshold: float,
    output_path: Path,
) -> Path:
    """Plot Isolation Forest anomaly score distributions for normal vs. failed machines."""
    style.apply_style()
    fig, ax = plt.subplots(figsize=(9.5, 4.8))

    normal_scores = scores[y_true == 0]
    failure_scores = scores[y_true == 1]

    bins = np.linspace(0.0, 1.0, 36).tolist()
    norm_mean = float(np.mean(normal_scores))
    fail_mean = float(np.mean(failure_scores))
    ax.hist(
        normal_scores,
        bins=bins,
        density=True,
        alpha=0.65,
        color=style.NORMAL_COLOR,
        label=f"Normal operation (n={len(normal_scores):,}, mean={norm_mean:.3f})",
    )
    ax.hist(
        failure_scores,
        bins=bins,
        density=True,
        alpha=0.70,
        color=style.FAILURE_COLOR,
        label=f"Actual machine failure (n={len(failure_scores):,}, mean={fail_mean:.3f})",
    )
    ax.axvline(
        threshold,
        color=style.INK,
        linestyle="--",
        linewidth=1.5,
        label=f"Anomaly threshold τ = {threshold:.3f}",
    )

    ax.set_title("Unsupervised Isolation Forest Score Density vs. Failure Labels")
    ax.set_xlabel("Normalized Anomaly Score ([0 = most typical, 1 = most anomalous])")
    ax.set_ylabel("Probability Density")
    ax.set_xlim(0.0, 1.0)
    ax.legend(loc="upper right")

    return style.finish(
        fig,
        output_path,
        title="AI4I 2020 — Isolation Forest Anomaly Score Distribution (Test Split)",
        subtitle=(
            "Unsupervised anomaly scores flag unusual operating envelopes; not every operating "
            "anomaly is a breakdown, and wear/random failures can occur inside normal envelopes."
        ),
    )


def plot_feature_importance_and_shap(
    native_importance: dict[str, float],
    shap_summary: dict[str, Any],
    output_path: Path,
    *,
    title: str,
    subtitle: str,
    top_k: int = 12,
) -> Path:
    """Plot native/permutation feature importance alongside mean |SHAP| attributions."""
    style.apply_style()
    fig, (ax_imp, ax_shap) = plt.subplots(1, 2, figsize=(12.8, 5.4))

    top_imp = list(native_importance.items())[:top_k][::-1]
    imp_names = [k for k, _ in top_imp]
    imp_vals = [float(v) for _, v in top_imp]

    ax_imp.barh(imp_names, imp_vals, color=style.BLUE, alpha=0.88)
    ax_imp.set_title("Model Feature Importance (Normalized)")
    ax_imp.set_xlabel("Relative Importance Share")

    shap_items = list(shap_summary["mean_abs_shap"].items())[:top_k][::-1]
    shap_names = [k for k, _ in shap_items]
    shap_vals = [float(v) for _, v in shap_items]

    ax_shap.barh(shap_names, shap_vals, color=style.ORANGE, alpha=0.88)
    ax_shap.set_title("Mean |SHAP| Attribution Magnitude")
    ax_shap.set_xlabel("Mean Absolute SHAP Impact on Model Output")

    return style.finish(fig, output_path, title=title, subtitle=subtitle)


def plot_cmapss_actual_vs_predicted(
    y_true: npt.NDArray[np.float64],
    model_predictions: dict[str, npt.NDArray[np.float64]],
    model_metrics: dict[str, dict[str, Any]],
    subset: str,
    output_path: Path,
) -> Path:
    """Plot sorted engine-level actual vs. predicted RUL and parity scatter on test engines."""
    style.apply_style()
    fig, (ax_sorted, ax_scatter) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    order = np.argsort(y_true)
    ranks = np.arange(len(y_true))
    ax_sorted.plot(
        ranks,
        y_true[order],
        color=style.INK,
        linewidth=2.2,
        label="True RUL (Official NASA test target)",
    )

    max_rul = float(max(np.max(y_true), 135.0))
    ax_scatter.plot(
        [0, max_rul],
        [0, max_rul],
        color=style.INK,
        linestyle="--",
        linewidth=1.3,
        label="Ideal 1:1 parity",
    )

    for idx, (model_name, preds) in enumerate(model_predictions.items()):
        color = _color_for_model(model_name, idx)
        rmse = float(model_metrics[model_name]["rmse"])
        mae = float(model_metrics[model_name]["mae"])
        label = f"{model_name} (RMSE={rmse:.2f}, MAE={mae:.2f})"
        ax_sorted.plot(
            ranks,
            preds[order],
            color=color,
            linewidth=1.5,
            alpha=0.85,
            label=label,
        )
        ax_scatter.scatter(
            y_true,
            preds,
            color=color,
            s=26,
            alpha=0.65,
            label=label,
        )

    ax_sorted.set_title(f"{subset} — Test Engines Ordered by True RUL (n={len(y_true)})")
    ax_sorted.set_xlabel("Test Engine Rank (Sorted by Increasing True RUL)")
    ax_sorted.set_ylabel("Remaining Useful Life (cycles)")
    ax_sorted.legend(loc="upper left")

    ax_scatter.set_title(f"{subset} — Predicted vs. True RUL Parity")
    ax_scatter.set_xlabel("True RUL (cycles)")
    ax_scatter.set_ylabel("Predicted RUL (cycles)")
    ax_scatter.set_xlim(0, max_rul + 10)
    ax_scatter.set_ylim(0, max_rul + 15)
    ax_scatter.legend(loc="upper left")

    return style.finish(
        fig,
        output_path,
        title=f"NASA C-MAPSS {subset} — Official Test Engine RUL Evaluation",
        subtitle=(
            "Evaluated strictly on the final observed cycle of each held-out test engine "
            "against NASA's official RUL_FD00x ground-truth targets."
        ),
    )


def plot_cmapss_engine_trajectories(
    trajectories: list[dict[str, Any]],
    subset: str,
    output_path: Path,
) -> Path:
    """Plot full-lifecycle RUL degradation tracking across cycles for sample engines."""
    style.apply_style()
    n_plots = min(len(trajectories), 4)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.2), sharex=False, sharey=True)
    axes_flat = list(axes.flatten())

    for idx in range(4):
        ax = axes_flat[idx]
        if idx >= n_plots:
            ax.set_visible(False)
            continue
        item = trajectories[idx]
        cycles = np.asarray(item["cycles"], dtype=np.int64)
        true_rul = np.asarray(item["true_rul"], dtype=np.float64)
        ax.plot(cycles, true_rul, color=style.INK, linewidth=2.0, label="Piecewise-linear True RUL")

        preds_by_model: dict[str, list[float]] = item["predictions"]
        for m_idx, (model_name, pred_series) in enumerate(preds_by_model.items()):
            ax.plot(
                cycles,
                np.asarray(pred_series, dtype=np.float64),
                color=_color_for_model(model_name, m_idx),
                linewidth=1.5,
                alpha=0.88,
                label=model_name,
            )

        unit_id = item["unit_id"]
        ax.set_title(f"Engine Unit #{unit_id} (Total observed cycles: {len(cycles)})")
        ax.set_xlabel("Operating Cycle")
        ax.set_ylabel("RUL (cycles)")
        if idx == 0:
            ax.legend(loc="upper right")

    return style.finish(
        fig,
        output_path,
        title=(
            f"NASA C-MAPSS {subset} — Per-Engine Degradation Trajectory Tracking "
            "(Validation Engines)"
        ),
        subtitle=(
            "Comparison of cycle-by-cycle RUL predictions from initial healthy plateau "
            "(125 cycles) through terminal turbofan degradation."
        ),
    )


def plot_lstm_training_history(
    history: list[dict[str, float]],
    best_epoch: int,
    subset: str,
    device_used: str,
    output_path: Path,
) -> Path:
    """Plot PyTorch LSTM training vs. validation RMSE and learning rate schedule."""
    style.apply_style()
    fig, (ax_rmse, ax_mse) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    epochs = [int(h["epoch"]) for h in history]
    train_rmse = [float(h["train_rmse"]) for h in history]
    val_rmse = [float(h["val_rmse"]) for h in history]
    train_mse = [float(h["train_mse"]) for h in history]
    val_mse = [float(h["val_mse"]) for h in history]

    ax_rmse.plot(
        epochs,
        train_rmse,
        color=style.BLUE,
        linewidth=1.9,
        marker="o",
        markersize=4,
        label="Train RMSE",
    )
    ax_rmse.plot(
        epochs,
        val_rmse,
        color=style.ORANGE,
        linewidth=2.1,
        marker="s",
        markersize=4,
        label="Validation RMSE",
    )
    ax_rmse.axvline(
        best_epoch,
        color=style.AQUA,
        linestyle="--",
        linewidth=1.4,
        label=f"Best checkpoint (Epoch {best_epoch})",
    )
    ax_rmse.set_title("RMSE Progression Across Epochs")
    ax_rmse.set_xlabel("Epoch")
    ax_rmse.set_ylabel("RUL RMSE (cycles)")
    ax_rmse.legend(loc="upper right")

    ax_mse.plot(epochs, train_mse, color=style.BLUE, linewidth=1.9, label="Train MSE Loss")
    ax_mse.plot(epochs, val_mse, color=style.ORANGE, linewidth=2.1, label="Validation MSE Loss")
    ax_mse.axvline(
        best_epoch,
        color=style.AQUA,
        linestyle="--",
        linewidth=1.4,
        label=f"Best epoch ({best_epoch})",
    )
    ax_mse.set_title("MSE Loss & Early-Stopping Checkpoint")
    ax_mse.set_xlabel("Epoch")
    ax_mse.set_ylabel("Mean Squared Error")
    ax_mse.legend(loc="upper right")

    return style.finish(
        fig,
        output_path,
        title=f"NASA C-MAPSS {subset} — PyTorch LSTM Degradation Training History ({device_used})",
        subtitle=(
            "Trained on sliding 30-cycle sensor windows with gradient clipping, "
            "ReduceLROnPlateau, and validation RMSE early stopping."
        ),
    )
