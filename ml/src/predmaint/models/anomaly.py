"""Unsupervised anomaly detection using Isolation Forest.

Anomalies are unusual operating states in sensor space — **not** synonymous
with machine failure. A machine may operate at high speed or extreme ambient
temperature without failing (a false positive if equated with failure), and a
gradual tool-wear failure can occur inside normal-looking operating envelopes
(a false negative for point-anomaly detectors). This module quantifies both
behaviours explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score


class AnomalyConfig(BaseModel):
    """Configuration for Isolation Forest anomaly detection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    n_estimators: int = Field(default=250, ge=20)
    max_samples: float | str = "auto"
    contamination: float = Field(default=0.05, gt=0.0, lt=0.5)
    fit_on_normal_only: bool = True
    """When True, fit only on normal (non-failure) training rows so the forest
    models healthy operating envelopes cleanly."""
    threshold_quantile: float = Field(default=0.95, gt=0.0, lt=1.0)
    """Default anomaly score quantile on training data above which a reading is
    flagged as anomalous."""


@dataclass
class FittedAnomalyDetector:
    """Trained Isolation Forest with a normalized [0, 1] anomaly score scale."""

    estimator: IsolationForest
    threshold: float
    raw_min: float
    raw_p99: float
    feature_columns: list[str]
    config: dict[str, Any]

    def raw_anomaly_score(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Higher values mean more abnormal operating conditions (`-score_samples`)."""
        matrix = (
            features[self.feature_columns].to_numpy(dtype=np.float64)
            if isinstance(features, pd.DataFrame)
            else np.asarray(features, dtype=np.float64)
        )
        scores: np.ndarray = -self.estimator.score_samples(matrix)
        return np.asarray(scores, dtype=np.float64)

    def anomaly_score(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Calibrated anomaly severity score on ``[0, 1+]`` (clipped to ``[0, 1]``)."""
        raw = self.raw_anomaly_score(features)
        span = max(self.raw_p99 - self.raw_min, 1e-9)
        scaled = (raw - self.raw_min) / span
        return np.clip(scaled, 0.0, 1.0)

    def detect(
        self,
        features: pd.DataFrame | np.ndarray,
        *,
        threshold: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Return ``anomaly_score`` and boolean ``is_anomaly`` arrays."""
        cutoff = self.threshold if threshold is None else float(threshold)
        if not 0.0 < cutoff < 1.0:
            raise ValueError("anomaly threshold must be in (0, 1)")
        scores = self.anomaly_score(features)
        return {
            "anomaly_score": scores,
            "is_anomaly": scores >= cutoff,
        }


def fit_isolation_forest(
    x_train: pd.DataFrame,
    y_train: pd.Series[int] | np.ndarray | None = None,
    *,
    config: AnomalyConfig | None = None,
) -> FittedAnomalyDetector:
    """Fit an Isolation Forest on training features."""
    config = config or AnomalyConfig()
    feature_columns = list(x_train.columns)
    matrix = x_train.to_numpy(dtype=np.float64)

    fit_matrix = matrix
    if config.fit_on_normal_only and y_train is not None:
        labels = np.asarray(y_train, dtype=np.int64)
        normal_mask = labels == 0
        if np.any(normal_mask):
            fit_matrix = matrix[normal_mask]

    forest = IsolationForest(
        n_estimators=config.n_estimators,
        max_samples=config.max_samples,
        contamination=config.contamination,
        random_state=config.seed,
        n_jobs=-1,
    )
    forest.fit(fit_matrix)

    raw_train = -np.asarray(forest.score_samples(matrix), dtype=np.float64)
    raw_min = float(np.min(raw_train))
    raw_p99 = float(np.percentile(raw_train, 99.5))
    span = max(raw_p99 - raw_min, 1e-9)
    scaled_train = np.clip((raw_train - raw_min) / span, 0.0, 1.0)
    threshold = float(np.clip(np.quantile(scaled_train, config.threshold_quantile), 0.05, 0.98))

    return FittedAnomalyDetector(
        estimator=forest,
        threshold=threshold,
        raw_min=raw_min,
        raw_p99=raw_p99,
        feature_columns=feature_columns,
        config=config.model_dump(mode="json"),
    )


def evaluate_anomaly_vs_failures(
    detector: FittedAnomalyDetector,
    features: pd.DataFrame,
    failure_labels: pd.Series[int] | np.ndarray,
    *,
    threshold: float | None = None,
    mode_labels: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compare unsupervised anomaly flags against failure labels and explain
    false positives (anomalous non-failures) and false negatives (non-anomalous failures)."""
    cutoff = detector.threshold if threshold is None else float(threshold)
    out = detector.detect(features, threshold=cutoff)
    scores = out["anomaly_score"]
    flagged = out["is_anomaly"]
    failed = np.asarray(failure_labels, dtype=np.int64) == 1

    has_both = bool(np.any(failed) and np.any(~failed))
    roc_auc = float(roc_auc_score(failed.astype(int), scores)) if has_both else 0.0
    pr_auc = float(average_precision_score(failed.astype(int), scores)) if has_both else 0.0

    tp = int(np.sum(flagged & failed))
    fp = int(np.sum(flagged & ~failed))
    fn = int(np.sum(~flagged & failed))
    tn = int(np.sum(~flagged & ~failed))

    failure_rate_flagged = float(tp / max(tp + fp, 1))
    failure_rate_unflagged = float(fn / max(fn + tn, 1))
    baseline_rate = float(np.mean(failed))
    enrichment = failure_rate_flagged / max(baseline_rate, 1e-9)

    # Profile false positives and false negatives in standardized feature space
    # to explain *why* they occur physically.
    abs_z = features[detector.feature_columns].abs()
    fp_mask = flagged & ~failed
    fn_mask = ~flagged & failed

    fp_top_drivers: dict[str, float] = {}
    if np.any(fp_mask):
        fp_means = abs_z.loc[fp_mask].mean().sort_values(ascending=False).head(4)
        fp_top_drivers = {str(k): round(float(v), 3) for k, v in fp_means.items()}

    fn_top_drivers: dict[str, float] = {}
    if np.any(fn_mask):
        fn_means = abs_z.loc[fn_mask].mean().sort_values(ascending=False).head(4)
        fn_top_drivers = {str(k): round(float(v), 3) for k, v in fn_means.items()}

    mode_recall: dict[str, dict[str, int | float]] = {}
    if mode_labels is not None:
        for col in mode_labels.columns:
            mode_hit = mode_labels[col].to_numpy(dtype=np.int64) == 1
            total_mode = int(np.sum(mode_hit))
            if total_mode > 0:
                caught = int(np.sum(mode_hit & flagged))
                mode_recall[str(col)] = {
                    "total": total_mode,
                    "flagged_as_anomaly": caught,
                    "missed_as_normal": total_mode - caught,
                    "anomaly_capture_rate": round(caught / total_mode, 4),
                }

    return {
        "threshold": round(cutoff, 6),
        "samples": len(failed),
        "anomalies_flagged": int(np.sum(flagged)),
        "anomaly_rate": round(float(np.mean(flagged)), 6),
        "mean_score_normal": round(float(np.mean(scores[~failed])), 6) if np.any(~failed) else 0.0,
        "mean_score_failure": round(float(np.mean(scores[failed])), 6) if np.any(failed) else 0.0,
        "roc_auc_vs_failure": round(roc_auc, 6),
        "pr_auc_vs_failure": round(pr_auc, 6),
        "failure_rate_among_anomalies": round(failure_rate_flagged, 6),
        "failure_rate_among_normal": round(failure_rate_unflagged, 6),
        "failure_rate_enrichment_factor": round(enrichment, 3),
        "overlap_counts": {
            "anomalous_and_failed_tp": tp,
            "anomalous_but_healthy_fp": fp,
            "normal_envelope_but_failed_fn": fn,
            "normal_and_healthy_tn": tn,
        },
        "failure_mode_breakdown": mode_recall,
        "false_positive_analysis": {
            "count": fp,
            "dominant_sensor_deviations_z": fp_top_drivers,
            "explanation": (
                "Anomalous non-failures (false positives when compared to failure labels) "
                "occur when the machine operates at extreme but survivable regimes — for "
                "example high rotational speed with light torque or elevated ambient "
                "temperature while the tool is still fresh. These are genuine operational "
                "outliers worth monitoring, not sensor errors."
            ),
        },
        "false_negative_analysis": {
            "count": fn,
            "dominant_sensor_deviations_z": fn_top_drivers,
            "explanation": (
                "Non-anomalous failures (false negatives for an unsupervised detector) "
                "occur when individual sensor readings stay near their marginal medians "
                "while a specific failure boundary is crossed — such as heat-dissipation "
                "failures at moderate speed + small temperature difference, random failures "
                "(RNF), or tool-wear failures where temperatures and torque look ordinary. "
                "Supervised failure classifiers catch these interaction boundaries."
            ),
        },
    }
