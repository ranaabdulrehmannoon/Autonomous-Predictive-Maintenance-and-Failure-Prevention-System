"""Acceptance evaluation: may a candidate model replace the production model?

Both models are scored on the **same** held-out benchmark through the
**serving code path** (each bundle's own preprocessor and selected model, as
in :mod:`predmaint.inference.engine`), so the comparison measures what the API
would actually return.

Benchmarks:

* **AI4I**: the candidate's test rows that the production model never trained
  on (not in its training or validation split). Because original rows keep
  their split when labelled production observations are added, this is the
  original test split plus the new held-out observations.
* **C-MAPSS**: the official test engines (true RUL at their last cycle from
  ``RUL_FDxxx.txt``), which no model is ever trained on. Both models are
  scored against the truth capped at the same RUL cap.

A candidate passes when it meets the absolute minimums and, if there is a
production model, is not worse than it by more than the allowed tolerance on
any compared metric. It must also load with verified checksums and answer a
test prediction. The report is stored by :mod:`predmaint.mlops.lifecycle`
(and logged to MLflow when configured); nothing here changes production.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from predmaint.config import Settings
from predmaint.data import schemas
from predmaint.data.loaders import load_ai4i, load_cmapss, load_cmapss_rul
from predmaint.evaluation.metrics import evaluate_classification, evaluate_rul_regression
from predmaint.inference import (
    detect_anomaly,
    predict_failure_probability,
    predict_remaining_useful_life,
    score_ai4i_batch,
    score_rul_batch,
)
from predmaint.mlops import lifecycle
from predmaint.models.registry import ModelEntry, ModelRegistryError, load_verified_entry

logger = logging.getLogger(__name__)

SMOKE_SNAPSHOT: dict[str, Any] = {
    "type": "M",
    "air_temperature_k": 300.0,
    "process_temperature_k": 310.0,
    "rotational_speed_rpm": 1500.0,
    "torque_nm": 40.0,
    "tool_wear_min": 100.0,
}
"""A nominal operating point inside the AI4I training range."""


class EvaluationError(ModelRegistryError):
    """The evaluation could not be carried out (as opposed to a candidate failing it)."""


def smoke_test(settings: Settings, task: str, version: str) -> list[str]:
    """Problems found when the bundle answers a test prediction (empty: it works)."""
    problems: list[str] = []
    try:
        if task == "ai4i":
            failure = predict_failure_probability(
                SMOKE_SNAPSHOT, settings=settings, version=version
            )
            anomaly = detect_anomaly(SMOKE_SNAPSHOT, settings=settings, version=version)
            if not 0.0 <= failure.failure_probability <= 1.0:
                problems.append(f"failure probability {failure.failure_probability} out of range")
            if not 0.0 <= anomaly.anomaly_score <= 1.0:
                problems.append(f"anomaly score {anomaly.anomaly_score} out of range")
        else:
            subset = task.removeprefix("cmapss_").upper()
            test = load_cmapss(settings.raw_dir, subset, "test")
            first = test.loc[test[schemas.CMAPSS_UNIT] == test[schemas.CMAPSS_UNIT].min()]
            rul = predict_remaining_useful_life(
                first, subset=subset, settings=settings, version=version
            )
            if not 0.0 <= rul.predicted_rul_cycles <= rul.rul_upper_cap:
                problems.append(f"predicted RUL {rul.predicted_rul_cycles} out of range")
    except Exception as exc:
        problems.append(f"prediction failed: {type(exc).__name__}: {exc}")
    return problems


def _check(
    name: str,
    passed: bool,
    detail: str,
    *,
    candidate: float | None = None,
    baseline: float | None = None,
    limit: float | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
        "candidate": None if candidate is None else round(float(candidate), 6),
        "baseline": None if baseline is None else round(float(baseline), 6),
        "limit": None if limit is None else round(float(limit), 6),
    }


# --- AI4I -------------------------------------------------------------------------


def _ai4i_benchmark(
    settings: Settings, candidate: ModelEntry, baseline: ModelEntry | None
) -> tuple[pd.DataFrame, str]:
    from predmaint.mlops import labels as supplementary
    from predmaint.pipelines import ai4i as ai4i_pipeline

    try:
        cand_data = ai4i_pipeline.load_processed(
            settings, str(candidate.metadata["dataset_version"])
        )
    except Exception as exc:
        raise EvaluationError(f"the candidate's processed dataset is not available: {exc}") from exc
    raw = load_ai4i(settings.raw_dir)
    snapshot = (cand_data.metadata.get("config") or {}).get("supplementary_snapshot")
    if snapshot:
        raw = pd.concat([raw, supplementary.load_snapshot(settings, snapshot)], ignore_index=True)
    test_ids = set(cand_data.frames["test"]["udi"].astype("int64"))
    description = "candidate's held-out test rows"
    if baseline is not None:
        try:
            base_data = ai4i_pipeline.load_processed(
                settings, str(baseline.metadata["dataset_version"])
            )
        except Exception as exc:
            raise EvaluationError(
                f"the production model's processed dataset is not available: {exc}"
            ) from exc
        seen = set(base_data.frames["train"]["udi"].astype("int64")) | set(
            base_data.frames["val"]["udi"].astype("int64")
        )
        dropped = len(test_ids & seen)
        test_ids -= seen
        description += (
            f" not used by the production model for training or validation ({dropped} excluded)"
        )
    rows = raw.loc[raw["udi"].isin(test_ids)].sort_values("udi").reset_index(drop=True)
    supplementary_rows = int((rows["udi"] >= supplementary.UDI_OFFSET).sum())
    if supplementary_rows:
        description += f"; includes {supplementary_rows} labelled production observations"
    return rows, description


def _ai4i_metrics(settings: Settings, version: str, rows: pd.DataFrame) -> dict[str, Any]:
    scores = score_ai4i_batch(rows, settings=settings, version=version)
    truth = rows[schemas.AI4I_LABEL].to_numpy(dtype=np.int64)
    metrics = evaluate_classification(
        truth, scores["failure_probability"], threshold=scores["decision_threshold"]
    )
    anomaly_auroc = (
        float(roc_auc_score(truth, scores["anomaly_score"]))
        if 0 < truth.sum() < len(truth)
        else None
    )
    keep = ("pr_auc", "roc_auc", "precision", "recall", "f1", "accuracy", "brier_score")
    return {
        **{k: metrics[k] for k in keep if k in metrics},
        "threshold": scores["decision_threshold"],
        "confusion_matrix": metrics.get("confusion_matrix"),
        "anomaly_auroc_vs_failure": anomaly_auroc,
        "model_family": scores["model_family"],
    }


def _ai4i_checks(
    settings: Settings, cand: dict[str, Any], base: dict[str, Any] | None
) -> list[dict[str, Any]]:
    c = settings.mlops_acceptance.classification
    checks = [
        _check(
            "min_pr_auc",
            cand["pr_auc"] >= c.min_pr_auc,
            f"PR-AUC {cand['pr_auc']:.4f} (minimum {c.min_pr_auc})",
            candidate=cand["pr_auc"],
            limit=c.min_pr_auc,
        ),
        _check(
            "min_recall",
            cand["recall"] >= c.min_recall,
            f"recall {cand['recall']:.4f} (minimum {c.min_recall})",
            candidate=cand["recall"],
            limit=c.min_recall,
        ),
        _check(
            "min_precision",
            cand["precision"] >= c.min_precision,
            f"precision {cand['precision']:.4f} (minimum {c.min_precision})",
            candidate=cand["precision"],
            limit=c.min_precision,
        ),
    ]
    if base is None:
        return checks
    for metric, tolerance in (
        ("pr_auc", c.max_pr_auc_drop),
        ("recall", c.max_recall_drop),
        ("f1", c.max_f1_drop),
        ("anomaly_auroc_vs_failure", c.max_anomaly_auroc_drop),
    ):
        cv, bv = cand.get(metric), base.get(metric)
        if cv is None or bv is None:
            checks.append(_check(f"no_{metric}_regression", False, f"{metric} not computable"))
            continue
        checks.append(
            _check(
                f"no_{metric}_regression",
                cv >= bv - tolerance,
                f"{metric} {cv:.4f} vs production {bv:.4f} (allowed drop {tolerance})",
                candidate=cv,
                baseline=bv,
                limit=bv - tolerance,
            )
        )
    return checks


# --- C-MAPSS ----------------------------------------------------------------------


def _cmapss_benchmark(settings: Settings, subset: str) -> tuple[dict[int, pd.DataFrame], pd.Series]:
    test = load_cmapss(settings.raw_dir, subset, "test")
    truth = load_cmapss_rul(settings.raw_dir, subset)
    engines = {
        int(cast(int, unit)): group.reset_index(drop=True)
        for unit, group in test.groupby(schemas.CMAPSS_UNIT)
    }
    return engines, truth


def _rul_metrics(
    settings: Settings,
    subset: str,
    version: str,
    engines: dict[int, pd.DataFrame],
    truth: pd.Series,
    cap: int,
) -> dict[str, Any]:
    scores = score_rul_batch(engines, subset=subset, settings=settings, version=version)
    units = sorted(scores["predictions"])
    true_capped = np.minimum(truth.loc[units].to_numpy(dtype=np.float64), float(cap))
    predicted = np.asarray([scores["predictions"][u] for u in units], dtype=np.float64)
    metrics = evaluate_rul_regression(true_capped, predicted, units=units)
    critical = metrics.get("critical_rul_le_30") or {}
    return {
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "r2": metrics["r2"],
        "nasa_phm08_score": metrics.get("nasa_phm08_score"),
        "critical_rmse": critical.get("rmse"),
        "critical_engines": critical.get("count"),
        "engines": len(units),
        "model_family": scores["model_family"],
        "rul_upper_cap": scores["rul_upper_cap"],
    }


def _rul_checks(
    settings: Settings, cand: dict[str, Any], base: dict[str, Any] | None
) -> list[dict[str, Any]]:
    r = settings.mlops_acceptance.rul
    checks = [
        _check(
            "max_rmse",
            cand["rmse"] <= r.max_rmse,
            f"RMSE {cand['rmse']:.3f} cycles (maximum {r.max_rmse})",
            candidate=cand["rmse"],
            limit=r.max_rmse,
        )
    ]
    if base is None:
        return checks
    for metric, tolerance in (
        ("rmse", r.max_rmse_increase),
        ("mae", r.max_mae_increase),
        ("critical_rmse", r.max_critical_rmse_increase),
    ):
        cv, bv = cand.get(metric), base.get(metric)
        if cv is None or bv is None:
            checks.append(_check(f"no_{metric}_regression", True, f"{metric}: no engines in range"))
            continue
        limit = bv * (1 + tolerance)
        checks.append(
            _check(
                f"no_{metric}_regression",
                cv <= limit,
                f"{metric} {cv:.3f} vs production {bv:.3f} (allowed +{tolerance:.0%})",
                candidate=cv,
                baseline=bv,
                limit=limit,
            )
        )
    return checks


# --- entry point ------------------------------------------------------------------


def _describe(settings: Settings, entry: ModelEntry) -> dict[str, Any]:
    return {
        "version": entry.version,
        "metadata_sha256": lifecycle.bundle_digest(settings, entry.task, entry.version),
        "dataset_version": entry.metadata.get("dataset_version"),
        "selected_model": entry.metadata.get("selected_model"),
        "created_at": entry.metadata.get("created_at"),
    }


def evaluate_candidate(
    settings: Settings,
    task: str,
    candidate_version: str,
    *,
    baseline_version: str | None = None,
    against_production: bool = True,
    actor: str = "system",
    tags: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate ``candidate_version`` and store the report.

    The baseline is the production version (``against_production``) unless
    ``baseline_version`` is given. Raises :class:`EvaluationError` when the
    evaluation cannot be carried out; a candidate that fails returns a report
    with ``passed = False``.
    """
    try:
        candidate = load_verified_entry(settings.registry_dir, task, candidate_version)
    except ModelRegistryError as exc:
        raise EvaluationError(f"candidate {task}@{candidate_version}: {exc}") from exc
    if baseline_version is None and against_production:
        baseline_version = lifecycle.production_version(settings, task)
    if baseline_version == candidate_version:
        raise EvaluationError(f"{task}@{candidate_version} is the production model itself.")
    baseline = (
        load_verified_entry(settings.registry_dir, task, baseline_version)
        if baseline_version
        else None
    )

    if task == "ai4i":
        rows, description = _ai4i_benchmark(settings, candidate, baseline)
        positives = int(rows[schemas.AI4I_LABEL].sum())
        if positives < settings.mlops_acceptance.classification.min_positive_samples:
            raise EvaluationError(
                f"the benchmark has only {positives} failures; at least "
                f"{settings.mlops_acceptance.classification.min_positive_samples} are needed"
            )
        cand_metrics = _ai4i_metrics(settings, candidate.version, rows)
        base_metrics = _ai4i_metrics(settings, baseline.version, rows) if baseline else None
        checks = _ai4i_checks(settings, cand_metrics, base_metrics)
        benchmark = {"description": description, "samples": len(rows), "failures": positives}
    elif task.startswith("cmapss_"):
        subset = task.removeprefix("cmapss_").upper()
        engines, truth = _cmapss_benchmark(settings, subset)
        if len(engines) < settings.mlops_acceptance.rul.min_engines:
            raise EvaluationError(f"the benchmark has only {len(engines)} engines")
        cap_value: Any = (baseline or candidate).metadata.get("rul_upper_cap", 125)
        cap = int(cap_value)
        cand_metrics = _rul_metrics(settings, subset, candidate.version, engines, truth, cap)
        base_metrics = (
            _rul_metrics(settings, subset, baseline.version, engines, truth, cap)
            if baseline
            else None
        )
        checks = _rul_checks(settings, cand_metrics, base_metrics)
        benchmark = {
            "description": f"official C-MAPSS {subset} test engines at their last cycle; "
            f"true RUL capped at {cap} cycles for both models",
            "samples": len(engines),
            "rul_cap": cap,
        }
    else:
        raise EvaluationError(f"unknown task {task!r}")

    problems = smoke_test(settings, task, candidate.version)
    checks.append(
        _check(
            "serving_smoke_test",
            not problems,
            "answers a test prediction through the serving path"
            if not problems
            else "; ".join(problems),
        )
    )
    checks.insert(0, _check("artifact_integrity", True, "every file matches its SHA-256"))

    created_at = lifecycle.utcnow()
    report: dict[str, Any] = {
        "evaluation_id": f"{created_at.strftime('%Y%m%dT%H%M%SZ')}-{candidate.version}-"
        f"{uuid.uuid4().hex[:6]}",
        "task": task,
        "created_at": created_at.isoformat(),
        "actor": actor,
        "candidate": _describe(settings, candidate),
        "baseline": _describe(settings, baseline) if baseline else None,
        "benchmark": benchmark,
        "metrics": {"candidate": cand_metrics, "baseline": base_metrics},
        "criteria": settings.mlops_acceptance.model_dump(),
        "checks": checks,
        "passed": all(c["passed"] for c in checks),
        "tags": dict(tags or {}),
        "mlflow_run_id": None,
    }
    if settings.mlflow_tracking_uri:
        from predmaint.mlops import tracking

        try:
            report["mlflow_run_id"] = tracking.log_evaluation(settings, report)
        except tracking.TrackingError as exc:
            logger.warning("Evaluation %s not logged to MLflow: %s", report["evaluation_id"], exc)
    lifecycle.save_evaluation(settings, task, report)
    return report
