"""Evaluation metrics, threshold optimization, and unified model selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


@dataclass(frozen=True)
class ThresholdOptimization:
    """Result of finding the probability threshold that maximizes F-beta on validation."""

    threshold: float
    f_beta: float
    precision: float
    recall: float
    beta: float = 1.0

    def to_dict(self) -> dict[str, float]:
        return {
            "threshold": round(self.threshold, 6),
            "f_beta": round(self.f_beta, 6),
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "beta": round(self.beta, 4),
        }


def optimize_probability_threshold(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    *,
    beta: float = 1.0,
) -> ThresholdOptimization:
    """Select the probability threshold that maximizes F-beta on validation data.

    Never call this on test data: threshold tuning is a fitted hyperparameter
    and must use validation predictions only.
    """
    if beta <= 0:
        raise ValueError("beta must be positive")
    truth = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    if truth.shape != probs.shape or truth.ndim != 1:
        raise ValueError("y_true and y_prob must be 1D arrays of equal length")
    if not np.any(truth == 1) or not np.any(truth == 0):
        return ThresholdOptimization(0.5, 0.0, 0.0, 0.0, beta=beta)

    precisions, recalls, thresholds = precision_recall_curve(truth, probs)
    # Last point of precision_recall_curve has no corresponding threshold.
    prec = precisions[:-1]
    rec = recalls[:-1]
    beta_sq = beta**2
    denom = beta_sq * prec + rec
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = np.where(denom > 0, (1 + beta_sq) * prec * rec / denom, 0.0)
    if len(thresholds) == 0:
        return ThresholdOptimization(0.5, 0.0, 0.0, 0.0, beta=beta)
    best_idx = int(np.argmax(scores))
    return ThresholdOptimization(
        threshold=float(np.clip(thresholds[best_idx], 0.01, 0.99)),
        f_beta=float(scores[best_idx]),
        precision=float(prec[best_idx]),
        recall=float(rec[best_idx]),
        beta=beta,
    )


def evaluate_classification(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Comprehensive binary classification metrics for minority-class evaluation.

    Includes PR-AUC, ROC-AUC, precision, recall, F1, Brier calibration score,
    confusion matrix counts, and per-class classification report. Accuracy is
    accompanied by the majority-class baseline accuracy so it is never read in
    isolation.
    """
    truth = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    preds = (probs >= threshold).astype(np.int64)

    has_both = bool(np.any(truth == 1) and np.any(truth == 0))
    roc_auc = float(roc_auc_score(truth, probs)) if has_both else 0.0
    pr_auc = float(average_precision_score(truth, probs)) if has_both else 0.0
    precision = float(precision_score(truth, preds, zero_division=0))
    recall = float(recall_score(truth, preds, zero_division=0))
    f1 = float(f1_score(truth, preds, zero_division=0))
    brier = float(brier_score_loss(truth, np.clip(probs, 0.0, 1.0)))
    accuracy = float(accuracy_score(truth, preds))
    majority_baseline = float(max(np.mean(truth == 0), np.mean(truth == 1)))

    cm = confusion_matrix(truth, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    report_dict = classification_report(
        truth,
        preds,
        labels=[0, 1],
        target_names=["normal", "failure"],
        output_dict=True,
        zero_division=0,
    )
    report_text = str(
        classification_report(
            truth,
            preds,
            labels=[0, 1],
            target_names=["normal", "failure"],
            digits=4,
            zero_division=0,
        )
    )

    return {
        "threshold": round(float(threshold), 6),
        "samples": len(truth),
        "positives": int(np.sum(truth == 1)),
        "positive_rate": round(float(np.mean(truth == 1)), 6),
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "f1": round(f1, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "specificity": round(specificity, 6),
        "brier_score": round(brier, 6),
        "accuracy": round(accuracy, 6),
        "majority_baseline_accuracy": round(majority_baseline, 6),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def nasa_phm08_score(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
) -> float:
    """Asymmetric NASA PHM08 prognostic score (lower is better, 0 is perfect).

    Late predictions (overestimating RUL: ``pred > true``, so the machine fails
    before predicted) are penalized with exp(d / 10) - 1, which grows faster
    than early predictions (``pred < true``), penalized with exp(-d / 13) - 1.
     Residuals are clipped at [-500, 500] solely to prevent float64 overflow on
    degenerate untuned inputs.
    """
    truth = np.asarray(y_true, dtype=np.float64)
    preds = np.asarray(y_pred, dtype=np.float64)
    if truth.shape != preds.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    diff = np.clip(preds - truth, -500.0, 500.0)
    terms = np.where(diff < 0.0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return float(np.sum(terms))


def evaluate_rul_regression(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    *,
    units: np.ndarray | Sequence[int] | None = None,
) -> dict[str, Any]:
    """Evaluate RUL predictions with RMSE, MAE, R2, NASA PHM08 score, and per-engine errors."""
    truth = np.asarray(y_true, dtype=np.float64)
    preds = np.asarray(y_pred, dtype=np.float64)
    if truth.shape != preds.shape or truth.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays of equal length")

    errors = preds - truth
    abs_errors = np.abs(errors)
    rmse = float(root_mean_squared_error(truth, preds))
    mae = float(mean_absolute_error(truth, preds))
    r2 = float(r2_score(truth, preds)) if len(truth) > 1 and np.std(truth) > 0 else 0.0
    phm_score = nasa_phm08_score(truth, preds)

    # Near-failure critical subset (true RUL <= 30 cycles).
    critical_mask = truth <= 30.0
    critical_rmse = (
        float(root_mean_squared_error(truth[critical_mask], preds[critical_mask]))
        if np.any(critical_mask)
        else None
    )
    critical_mae = (
        float(mean_absolute_error(truth[critical_mask], preds[critical_mask]))
        if np.any(critical_mask)
        else None
    )

    result: dict[str, Any] = {
        "samples": len(truth),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "nasa_phm08_score": round(phm_score, 2),
        "nasa_phm08_mean": round(phm_score / max(len(truth), 1), 4),
        "bias_mean_error": round(float(np.mean(errors)), 4),
        "late_prediction_share": round(float(np.mean(errors > 0)), 4),
        "critical_rul_le_30": {
            "count": int(np.sum(critical_mask)),
            "rmse": round(critical_rmse, 4) if critical_rmse is not None else None,
            "mae": round(critical_mae, 4) if critical_mae is not None else None,
        },
    }

    if units is not None:
        unit_arr = np.asarray(units, dtype=np.int64)
        per_engine = []
        for idx in range(len(truth)):
            err = float(errors[idx])
            per_engine.append(
                {
                    "unit_number": int(unit_arr[idx]),
                    "true_rul": round(float(truth[idx]), 2),
                    "predicted_rul": round(float(preds[idx]), 2),
                    "error": round(err, 2),
                    "abs_error": round(float(abs_errors[idx]), 2),
                    "direction": "late (overestimated)" if err > 0 else "early (conservative)",
                }
            )
        ranked = sorted(per_engine, key=lambda row: row["abs_error"], reverse=True)
        result["per_engine"] = {
            "count": len(per_engine),
            "median_abs_error": round(float(np.median(abs_errors)), 4),
            "p90_abs_error": round(float(np.percentile(abs_errors, 90)), 4),
            "max_abs_error": round(float(np.max(abs_errors)), 4),
            "best_5_engines": list(reversed(ranked[-5:])),
            "worst_5_engines": ranked[:5],
            "all_engines": per_engine,
        }
    return result


def select_best_classifier(
    candidates: Mapping[str, Mapping[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Select the winning failure classifier from validation metrics only.

    Selection never uses accuracy. Primary criterion is validation PR-AUC
    (average precision across thresholds), with validation F1 (at the
    validation-tuned threshold) and ROC-AUC as tie-breakers.
    """
    if not candidates:
        raise ValueError("no candidate classifiers provided")

    def key(item: tuple[str, Mapping[str, Any]]) -> tuple[float, float, float]:
        val = item[1]["val"]
        return (float(val["pr_auc"]), float(val["f1"]), float(val["roc_auc"]))

    ranked = sorted(candidates.items(), key=key, reverse=True)
    winner_name = ranked[0][0]
    summary = {
        "selected_model": winner_name,
        "selection_split": "val",
        "primary_metric": "pr_auc",
        "tie_breakers": ["f1", "roc_auc"],
        "rationale": (
            f"Selected {winner_name!r} based on highest validation PR-AUC "
            f"({ranked[0][1]['val']['pr_auc']:.4f}) and validation F1 "
            f"({ranked[0][1]['val']['f1']:.4f}); accuracy is ignored because "
            "the 3.39% minority failure class makes accuracy uninformative."
        ),
        "ranking": [
            {
                "rank": idx + 1,
                "model": name,
                "val_pr_auc": float(data["val"]["pr_auc"]),
                "val_f1": float(data["val"]["f1"]),
                "val_roc_auc": float(data["val"]["roc_auc"]),
                "val_precision": float(data["val"]["precision"]),
                "val_recall": float(data["val"]["recall"]),
                "threshold": float(data["val"]["threshold"]),
            }
            for idx, (name, data) in enumerate(ranked)
        ],
    }
    return winner_name, summary


def select_best_rul_model(
    candidates: Mapping[str, Mapping[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Select the winning RUL regressor from validation metrics only.

    Primary criterion is lowest validation RMSE, with validation MAE and
    validation NASA PHM08 score as tie-breakers.
    """
    if not candidates:
        raise ValueError("no candidate RUL models provided")

    def key(item: tuple[str, Mapping[str, Any]]) -> tuple[float, float, float]:
        val = item[1]["val"]
        return (float(val["rmse"]), float(val["mae"]), float(val["nasa_phm08_score"]))

    ranked = sorted(candidates.items(), key=key)
    winner_name = ranked[0][0]
    summary = {
        "selected_model": winner_name,
        "selection_split": "val",
        "primary_metric": "rmse",
        "tie_breakers": ["mae", "nasa_phm08_score"],
        "rationale": (
            f"Selected {winner_name!r} based on lowest validation RMSE "
            f"({ranked[0][1]['val']['rmse']:.4f} cycles) and validation MAE "
            f"({ranked[0][1]['val']['mae']:.4f} cycles) on held-out validation engines."
        ),
        "ranking": [
            {
                "rank": idx + 1,
                "model": name,
                "val_rmse": float(data["val"]["rmse"]),
                "val_mae": float(data["val"]["mae"]),
                "val_r2": float(data["val"]["r2"]),
                "val_nasa_phm08_score": float(data["val"]["nasa_phm08_score"]),
            }
            for idx, (name, data) in enumerate(ranked)
        ],
    }
    return winner_name, summary
