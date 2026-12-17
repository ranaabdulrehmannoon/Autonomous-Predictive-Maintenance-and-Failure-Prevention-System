"""Model explainability: global feature importance, permutation importance, and SHAP attribution.

Provides both global model explanations (for evaluation reports and plots) and local
per-sample explanations (for the inference engine).

Design rule: Feature importance and SHAP attributions explain what drove a model's output on a
given dataset distribution; they do NOT establish physical causation. Every explanation output
includes an explicit non-causal methodology note.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

EXPLAINABILITY_DISCLAIMER = (
    "Model attributions (SHAP values and feature importances) quantify how each input feature "
    "shifted the model's prediction relative to the training baseline. They reflect statistical "
    "associations learned by the model and must not be interpreted as proof of physical causation."
)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "air_temperature_k": "Ambient air temperature (K)",
    "process_temperature_k": "Internal process temperature (K)",
    "rotational_speed_rpm": "Spindle rotational speed (rpm)",
    "torque_nm": "Applied shaft torque (Nm)",
    "tool_wear_min": "Cumulative cutting tool wear time (min)",
    "temperature_difference_k": "Process-to-air temperature differential (K)",
    "mechanical_power_w": "Instantaneous mechanical shaft power (W)",
    "tool_strain_min_nm": "Tool-wear x torque mechanical strain load (min.Nm)",
    "heat_dissipation_index": "Cooling capacity proxy (temp_diff x rpm)",
    "torque_per_krpm": "Torque load relative to rotational speed (Nm/krpm)",
    "tool_wear_squared": "Quadratic tool wear acceleration term (min²)",
    "tool_wear_log1p": "Log-compressed early tool wear progression",
    "type_L": "Low-quality variant indicator (Type L)",
    "type_M": "Medium-quality variant indicator (Type M)",
    "type_H": "High-quality variant indicator (Type H)",
}


def describe_feature(feature_name: str) -> str:
    """Return a human-readable engineering description for a feature name."""
    if feature_name in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[feature_name]
    if feature_name.startswith("sensor_"):
        parts = feature_name.split("_")
        sensor_id = f"Sensor {parts[1]}" if len(parts) > 1 else feature_name
        if "_roll_mean_" in feature_name or "_mean_" in feature_name:
            win = parts[-1]
            return f"{sensor_id} {win}-cycle rolling mean"
        if "_roll_std_" in feature_name or "_std_" in feature_name:
            win = parts[-1]
            return f"{sensor_id} {win}-cycle rolling variability (std)"
        if "_trend_" in feature_name or "_slope_" in feature_name:
            win = parts[-1]
            return f"{sensor_id} {win}-cycle linear degradation slope"
        if feature_name.endswith("_delta"):
            return f"{sensor_id} cycle-over-cycle rate of change"
        return f"{sensor_id} condition-normalized reading"
    if feature_name.startswith("condition_"):
        return f"Operating condition regime {feature_name.split('_')[-1]} indicator"
    return feature_name.replace("_", " ")


@dataclass(frozen=True)
class FeatureContribution:
    """Single-feature attribution for either global or local explanation."""

    feature: str
    description: str
    importance: float
    direction: str
    feature_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "feature": self.feature,
            "description": self.description,
            "importance": round(float(self.importance), 6),
            "direction": self.direction,
        }
        if self.feature_value is not None:
            payload["feature_value"] = round(float(self.feature_value), 6)
        return payload


def extract_native_importance(
    estimator: Any,
    feature_names: list[str],
) -> dict[str, float]:
    """Extract native model feature importance (tree gain/gini or abs linear coefficients)."""
    if hasattr(estimator, "feature_importances_"):
        raw = np.asarray(estimator.feature_importances_, dtype=np.float64)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=np.float64)
        raw = np.abs(coef.reshape(-1))
    else:
        raw = np.zeros(len(feature_names), dtype=np.float64)

    total = float(np.sum(raw))
    if total > 0:
        raw = raw / total
    return {
        name: round(float(val), 6)
        for name, val in sorted(
            zip(feature_names, raw, strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }


def compute_permutation_feature_importance(
    estimator: Any,
    x_eval: pd.DataFrame,
    y_eval: npt.NDArray[Any],
    *,
    scoring: str,
    random_state: int = 42,
    n_repeats: int = 8,
    max_samples: int = 1500,
) -> dict[str, float]:
    """Compute model-agnostic permutation importance on an evaluation split."""
    if len(x_eval) > max_samples:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(x_eval), size=max_samples, replace=False)
        x_sub = x_eval.iloc[idx].reset_index(drop=True)
        y_sub = y_eval[idx]
    else:
        x_sub = x_eval
        y_sub = y_eval

    result = permutation_importance(
        estimator,
        x_sub.to_numpy(dtype=np.float64),
        y_sub,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    means = np.maximum(np.asarray(result.importances_mean, dtype=np.float64), 0.0)
    total = float(np.sum(means))
    if total > 0:
        means = means / total
    feature_names = list(x_eval.columns)
    return {
        name: round(float(val), 6)
        for name, val in sorted(
            zip(feature_names, means, strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }


def _extract_positive_class_shap(raw_shap: Any) -> npt.NDArray[np.float64]:
    """Normalize SHAP output across explainers into a 2D array (n_samples, n_features)."""
    values = getattr(raw_shap, "values", raw_shap)
    if isinstance(values, list):
        arr = np.asarray(values[-1], dtype=np.float64)
    else:
        arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def compute_global_shap_summary(
    estimator: Any,
    x_background: pd.DataFrame,
    x_eval: pd.DataFrame,
    *,
    model_family: str,
    random_state: int = 42,
    max_background: int = 256,
    max_eval: int = 512,
) -> dict[str, Any]:
    """Compute global SHAP values (mean |SHAP| and signed direction) on evaluation data."""
    rng = np.random.default_rng(random_state)
    if len(x_background) > max_background:
        bg_idx = rng.choice(len(x_background), size=max_background, replace=False)
        bg_df = x_background.iloc[bg_idx].reset_index(drop=True)
    else:
        bg_df = x_background.reset_index(drop=True)

    if len(x_eval) > max_eval:
        eval_idx = rng.choice(len(x_eval), size=max_eval, replace=False)
        eval_df = x_eval.iloc[eval_idx].reset_index(drop=True)
    else:
        eval_df = x_eval.reset_index(drop=True)

    bg_np = bg_df.to_numpy(dtype=np.float64)
    eval_np = eval_df.to_numpy(dtype=np.float64)
    feature_names = list(x_eval.columns)

    if model_family == "logistic_regression":
        explainer = shap.LinearExplainer(estimator, bg_np)
        shap_matrix = _extract_positive_class_shap(explainer.shap_values(eval_np))
    else:
        explainer = shap.TreeExplainer(estimator)
        shap_matrix = _extract_positive_class_shap(
            explainer.shap_values(eval_np, check_additivity=False)
        )

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    mean_signed = np.mean(shap_matrix, axis=0)

    ranked_indices = np.argsort(mean_abs)[::-1]
    top_features: list[dict[str, Any]] = []
    mean_abs_dict: dict[str, float] = {}

    for idx in ranked_indices:
        fname = feature_names[int(idx)]
        abs_val = float(mean_abs[int(idx)])
        signed_val = float(mean_signed[int(idx)])
        mean_abs_dict[fname] = round(abs_val, 6)

        feat_vals = eval_np[:, int(idx)]
        shap_vals = shap_matrix[:, int(idx)]
        if np.std(feat_vals) > 1e-12 and np.std(shap_vals) > 1e-12:
            corr = float(np.corrcoef(feat_vals, shap_vals)[0, 1])
        else:
            corr = 0.0

        direction = (
            "higher_feature_increases_output" if corr >= 0.0 else "higher_feature_decreases_output"
        )
        top_features.append(
            {
                "feature": fname,
                "description": describe_feature(fname),
                "mean_abs_shap": round(abs_val, 6),
                "mean_signed_shap": round(signed_val, 6),
                "feature_shap_correlation": round(corr, 4),
                "direction": direction,
            }
        )

    return {
        "model_family": model_family,
        "sample_count": len(eval_df),
        "mean_abs_shap": mean_abs_dict,
        "top_features": top_features[:20],
        "disclaimer": EXPLAINABILITY_DISCLAIMER,
    }


def explain_single_sample(
    estimator: Any,
    sample_scaled_row: npt.NDArray[np.float64],
    sample_raw_values: dict[str, float],
    feature_names: list[str],
    *,
    model_family: str,
    task_type: str,
    top_k: int = 5,
    background_mean: npt.NDArray[np.float64] | None = None,
) -> list[dict[str, Any]]:
    """Compute local per-sample feature attributions for inference explanations."""
    row_2d = np.asarray(sample_scaled_row, dtype=np.float64).reshape(1, -1)

    try:
        if model_family in {"random_forest", "xgboost"}:
            explainer = shap.TreeExplainer(estimator)
            shap_vec = _extract_positive_class_shap(
                explainer.shap_values(row_2d, check_additivity=False)
            )[0]
        elif model_family == "logistic_regression" and hasattr(estimator, "coef_"):
            coef = np.asarray(estimator.coef_, dtype=np.float64).reshape(-1)
            baseline = (
                np.zeros_like(coef)
                if background_mean is None
                else np.asarray(background_mean, dtype=np.float64).reshape(-1)
            )
            shap_vec = coef * (row_2d[0] - baseline)
        else:
            native = extract_native_importance(estimator, feature_names)
            weights = np.array([native.get(f, 1.0 / len(feature_names)) for f in feature_names])
            shap_vec = weights * row_2d[0]
    except Exception:
        native = extract_native_importance(estimator, feature_names)
        weights = np.array([native.get(f, 1.0 / len(feature_names)) for f in feature_names])
        shap_vec = weights * row_2d[0]

    order = np.argsort(np.abs(shap_vec))[::-1][:top_k]
    explanations: list[dict[str, Any]] = []
    for idx in order:
        fname = feature_names[int(idx)]
        impact = float(shap_vec[int(idx)])
        raw_val = sample_raw_values.get(fname, float(row_2d[0, int(idx)]))
        if task_type == "classification":
            direction = "increases_failure_risk" if impact >= 0.0 else "decreases_failure_risk"
        else:
            direction = "increases_predicted_rul" if impact >= 0.0 else "decreases_predicted_rul"
        explanations.append(
            {
                "feature": fname,
                "description": describe_feature(fname),
                "attribution": round(impact, 6),
                "abs_attribution": round(abs(impact), 6),
                "direction": direction,
                "feature_value": round(float(raw_val), 4),
            }
        )
    return explanations
