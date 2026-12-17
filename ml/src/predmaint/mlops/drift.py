"""Data drift: do production inputs still look like the data a model learned from?

A **reference** summarises one feature's distribution in a model's training
data: quantile bin edges with the share of values in each bin (for the
Population Stability Index), a fixed random sample (for the two-sample
Kolmogorov-Smirnov test) and summary statistics. References depend only on
the training data, so there is one per processed dataset version::

    ml/artifacts/drift/<task>/<dataset_version>.json

Comparing production values with a reference gives, per feature, the PSI,
the KS statistic and p-value, the shift of the mean in reference standard
deviations, and a status (``ok``, ``warning``, ``drift`` or
``insufficient_data``) from :class:`~predmaint.mlops.criteria.DriftThresholds`.

Drift says the inputs changed. It does not say the model became less
accurate: that can only be measured against ground-truth outcomes.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from predmaint.config import Settings
from predmaint.data import schemas
from predmaint.data.loaders import load_ai4i, load_cmapss
from predmaint.features.ai4i import engineer_features
from predmaint.mlops.criteria import DriftThresholds
from predmaint.models.registry import ModelEntry, ModelRegistryError

REFERENCE_SCHEMA_VERSION = 1
N_BINS = 10
SAMPLE_SIZE = 2000
EPSILON = 1e-4
"""Floor for bin shares, so an empty bin does not make the PSI infinite."""
MAX_CURRENT_VALUES = 50_000

AI4I_DRIFT_FEATURES: tuple[str, ...] = (
    *schemas.AI4I_SENSORS,
    "temperature_difference_k",
    "mechanical_power_w",
    "tool_strain_min_nm",
)
"""The five measured sensors and the derived quantities the classifier relies on
most (temperature difference, shaft power, load on a worn tool)."""
AI4I_CATEGORICAL: tuple[str, ...] = (schemas.AI4I_TYPE,)

Status = Literal["ok", "warning", "drift", "insufficient_data"]
_SEVERITY: dict[str, int] = {"insufficient_data": 0, "ok": 1, "warning": 2, "drift": 3}


class DriftError(ModelRegistryError):
    """A drift reference is missing, invalid, or cannot be built."""


def _clean(values: Sequence[float] | np.ndarray | pd.Series[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array[np.isfinite(array)]


def _round(value: float) -> float:
    return float(f"{value:.6g}")


def numeric_reference(values: Sequence[float] | np.ndarray, *, seed: int = 42) -> dict[str, Any]:
    """Reference statistics of one numeric feature."""
    data = _clean(values)
    if len(data) < 2:
        raise DriftError("a reference needs at least two finite values")
    quantiles = np.quantile(data, np.linspace(0, 1, N_BINS + 1))
    edges = np.unique(quantiles[1:-1])
    counts = np.bincount(np.searchsorted(edges, data, side="right"), minlength=len(edges) + 1)
    rng = np.random.default_rng(seed)
    sample = data if len(data) <= SAMPLE_SIZE else rng.choice(data, SAMPLE_SIZE, replace=False)
    return {
        "kind": "numeric",
        "n": len(data),
        "mean": _round(float(data.mean())),
        "std": _round(float(data.std(ddof=1))),
        "min": _round(float(data.min())),
        "max": _round(float(data.max())),
        "quantiles": {
            f"p{int(q * 100):02d}": _round(float(np.quantile(data, q)))
            for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
        },
        "bin_edges": [_round(float(e)) for e in edges],
        "bin_proportions": [round(float(c) / len(data), 6) for c in counts],
        "sample": [_round(float(v)) for v in np.sort(sample)],
    }


def categorical_reference(values: Sequence[Any]) -> dict[str, Any]:
    series = pd.Series(list(values), dtype="object").dropna().astype(str)
    if series.empty:
        raise DriftError("a reference needs at least one value")
    shares = series.value_counts(normalize=True).sort_index()
    return {
        "kind": "categorical",
        "n": len(series),
        "categories": {str(k): round(float(v), 6) for k, v in shares.items()},
    }


def build_reference(
    frame: pd.DataFrame,
    *,
    numeric: Sequence[str],
    categorical: Sequence[str] = (),
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    """A reference document for the given columns of ``frame``."""
    features: dict[str, Any] = {}
    for column in numeric:
        if column in frame.columns and frame[column].notna().sum() >= 2:
            features[column] = numeric_reference(frame[column].to_numpy(dtype=np.float64))
    for column in categorical:
        if column in frame.columns and frame[column].notna().any():
            features[column] = categorical_reference(frame[column].tolist())
    if not features:
        raise DriftError("none of the requested features has data")
    return {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "rows": len(frame),
        **meta,
        "features": features,
    }


def _status(*levels: Status) -> Status:
    return max(levels, key=lambda level: _SEVERITY[level])


def psi(expected: Sequence[float] | np.ndarray, actual: Sequence[float] | np.ndarray) -> float:
    """Population Stability Index of two share vectors over the same bins."""
    e = np.clip(np.asarray(expected, dtype=np.float64), EPSILON, None)
    a = np.clip(np.asarray(actual, dtype=np.float64), EPSILON, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def compare_numeric(
    reference: Mapping[str, Any], values: Sequence[float] | np.ndarray, thresholds: DriftThresholds
) -> dict[str, Any]:
    data = _clean(values)
    if len(data) > MAX_CURRENT_VALUES:
        data = np.random.default_rng(0).choice(data, MAX_CURRENT_VALUES, replace=False)
    result: dict[str, Any] = {"kind": "numeric", "n": len(data)}
    if len(data) < thresholds.min_samples:
        return {**result, "status": "insufficient_data"}
    edges = np.asarray(reference["bin_edges"], dtype=np.float64)
    counts = np.bincount(np.searchsorted(edges, data, side="right"), minlength=len(edges) + 1)
    current_shares = counts / len(data)
    psi_value = psi(reference["bin_proportions"], current_shares)
    ks = stats.ks_2samp(np.asarray(reference["sample"], dtype=np.float64), data)
    statistic, p_value = float(ks.statistic), float(ks.pvalue)
    ref_std = float(reference["std"])
    mean = float(data.mean())
    mean_shift = (mean - float(reference["mean"])) / ref_std if ref_std > 0 else None

    psi_status: Status = (
        "drift"
        if psi_value >= thresholds.psi_drift
        else "warning"
        if psi_value >= thresholds.psi_warning
        else "ok"
    )
    significant = p_value < thresholds.ks_alpha
    ks_status: Status = (
        "drift"
        if significant and statistic >= thresholds.ks_drift_statistic
        else "warning"
        if significant and statistic >= thresholds.ks_warning_statistic
        else "ok"
    )
    return {
        **result,
        "status": _status(psi_status, ks_status),
        "psi": round(psi_value, 6),
        "psi_status": psi_status,
        "ks_statistic": round(statistic, 6),
        "ks_pvalue": float(f"{p_value:.6g}"),
        "ks_status": ks_status,
        "mean": _round(mean),
        "reference_mean": reference["mean"],
        "std": _round(float(data.std(ddof=1))) if len(data) > 1 else None,
        "reference_std": reference["std"],
        "mean_shift_std": round(mean_shift, 4) if mean_shift is not None else None,
        "quantiles": {
            "p05": _round(float(np.quantile(data, 0.05))),
            "p50": _round(float(np.quantile(data, 0.5))),
            "p95": _round(float(np.quantile(data, 0.95))),
        },
        "reference_quantiles": {k: reference["quantiles"][k] for k in ("p05", "p50", "p95")},
        "bins": {
            "edges": reference["bin_edges"],
            "reference": reference["bin_proportions"],
            "current": [round(float(s), 6) for s in current_shares],
        },
    }


def compare_categorical(
    reference: Mapping[str, Any], values: Sequence[Any], thresholds: DriftThresholds
) -> dict[str, Any]:
    series = pd.Series(list(values), dtype="object").dropna().astype(str)
    result: dict[str, Any] = {"kind": "categorical", "n": len(series)}
    if len(series) < thresholds.min_samples:
        return {**result, "status": "insufficient_data"}
    categories = sorted(set(reference["categories"]) | set(series.unique()))
    current = series.value_counts(normalize=True)
    expected = [float(reference["categories"].get(c, 0.0)) for c in categories]
    actual = [float(current.get(c, 0.0)) for c in categories]
    psi_value = psi(expected, actual)
    status: Status = (
        "drift"
        if psi_value >= thresholds.psi_drift
        else "warning"
        if psi_value >= thresholds.psi_warning
        else "ok"
    )
    return {
        **result,
        "status": status,
        "psi": round(psi_value, 6),
        "psi_status": status,
        "categories": {
            c: {"reference": round(e, 6), "current": round(a, 6)}
            for c, e, a in zip(categories, expected, actual, strict=True)
        },
    }


def assess(
    reference: Mapping[str, Any],
    frame: pd.DataFrame,
    thresholds: DriftThresholds,
    *,
    features: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare production data in ``frame`` with every feature of ``reference``.

    The overall status is the most severe feature status; ``insufficient_data``
    only when no feature had enough values for a verdict.
    """
    results: dict[str, Any] = {}
    for name, ref in reference["features"].items():
        if features is not None and name not in features:
            continue
        values = frame[name] if name in frame.columns else pd.Series(dtype="float64")
        if ref["kind"] == "numeric":
            numeric_values = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
            results[name] = compare_numeric(ref, numeric_values, thresholds)
        else:
            results[name] = compare_categorical(ref, values.tolist(), thresholds)
    statuses = [r["status"] for r in results.values()]
    judged = [s for s in statuses if s != "insufficient_data"]
    overall: Status = _status(*judged) if judged else "insufficient_data"
    return {
        "status": overall,
        "samples": len(frame),
        "features": results,
        "drifted_features": sorted(n for n, r in results.items() if r["status"] == "drift"),
        "warning_features": sorted(n for n, r in results.items() if r["status"] == "warning"),
        "thresholds": thresholds.model_dump(),
        "note": "Drift compares input distributions only. It does not show that predictions "
        "became less accurate; that needs ground-truth outcomes.",
    }


# --- training references ---------------------------------------------------------


def reference_path(settings: Settings, task: str, dataset_version: str) -> Path:
    return settings.drift_dir / task / f"{dataset_version}.json"


def load_reference(settings: Settings, task: str, dataset_version: str) -> dict[str, Any]:
    path = reference_path(settings, task, dataset_version)
    if not path.is_file():
        raise DriftError(
            f"No drift reference for {task} dataset {dataset_version}. "
            "Build it with `predmaint-mlops reference`."
        )
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def ai4i_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Raw AI4I inputs plus the derived features monitored for drift."""
    engineered = engineer_features(frame)
    out = engineered[[c for c in AI4I_DRIFT_FEATURES if c in engineered.columns]].copy()
    if schemas.AI4I_TYPE in frame.columns:
        out[schemas.AI4I_TYPE] = frame[schemas.AI4I_TYPE].astype(str).to_numpy()
    return out


def _ai4i_training_frame(settings: Settings, dataset_version: str) -> pd.DataFrame:
    from predmaint.mlops import labels as supplementary
    from predmaint.pipelines import ai4i as ai4i_pipeline

    dataset = ai4i_pipeline.load_processed(settings, dataset_version)
    raw = load_ai4i(settings.raw_dir)
    snapshot = (dataset.metadata.get("config") or {}).get("supplementary_snapshot")
    if snapshot:
        raw = pd.concat([raw, supplementary.load_snapshot(settings, snapshot)], ignore_index=True)
    train_ids = set(dataset.frames["train"]["udi"].astype("int64"))
    return raw.loc[raw["udi"].isin(train_ids)].reset_index(drop=True)


def _cmapss_training_frame(
    settings: Settings, subset: str, dataset_version: str
) -> tuple[pd.DataFrame, list[str]]:
    from predmaint.pipelines import cmapss as cmapss_pipeline

    dataset = cmapss_pipeline.load_processed(settings, subset, dataset_version)
    raw = load_cmapss(settings.raw_dir, subset, "train")
    units = {int(u) for u in dataset.metadata["splits"]["train_units"]}
    sensors = [str(s) for s in dataset.metadata["sensors_kept"]]
    return raw.loc[raw[schemas.CMAPSS_UNIT].isin(units)].reset_index(drop=True), sensors


def cmapss_features(sensors: Sequence[str]) -> list[str]:
    return [*schemas.CMAPSS_SETTING_COLUMNS, *sensors]


def ensure_reference(settings: Settings, entry: ModelEntry) -> Path:
    """Build (once) the training-data reference for a bundle's dataset version."""
    dataset_version = str(entry.metadata["dataset_version"])
    path = reference_path(settings, entry.task, dataset_version)
    if path.is_file():
        return path
    meta: dict[str, Any] = {
        "task": entry.task,
        "dataset_version": dataset_version,
        "source": "training_data",
        "split": "train",
    }
    if entry.task == "ai4i":
        frame = ai4i_frame(_ai4i_training_frame(settings, dataset_version))
        reference = build_reference(
            frame,
            numeric=AI4I_DRIFT_FEATURES,
            categorical=AI4I_CATEGORICAL,
            meta={**meta, "dataset": "ai4i"},
        )
    elif entry.task.startswith("cmapss_"):
        subset = entry.task.removeprefix("cmapss_").upper()
        frame, sensors = _cmapss_training_frame(settings, subset, dataset_version)
        reference = build_reference(
            frame,
            numeric=cmapss_features(sensors),
            meta={**meta, "dataset": "nasa_cmapss", "subset": subset, "unit": "cycle"},
        )
    else:
        raise DriftError(f"No drift features are defined for task {entry.task!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(reference, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)
    return path


def summarise(report: Mapping[str, Any]) -> dict[str, Any]:
    """The per-feature headline numbers of a drift report (without bins and quantiles)."""
    keep = ("status", "n", "psi", "ks_statistic", "ks_pvalue", "mean_shift_std", "mean")
    return {
        name: {k: v for k, v in result.items() if k in keep}
        for name, result in report["features"].items()
    }
