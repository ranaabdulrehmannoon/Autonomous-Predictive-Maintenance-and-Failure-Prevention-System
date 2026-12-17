"""MLflow experiment tracking and model registry.

Every registered bundle becomes MLflow runs and a registered model version:

========================================  =====================================================
Experiment                                Runs
========================================  =====================================================
``<prefix>-failure-classification``       one per AI4I bundle (the registered run), with a
                                          child run per classifier family compared
``<prefix>-anomaly-detection``            the Isolation Forest of each AI4I bundle
``<prefix>-rul-regression``               one per C-MAPSS bundle (the registered run), with a
                                          child run per model family (RF, XGBoost, LSTM)
``<prefix>-lstm-forecasting``             the LSTM of each C-MAPSS bundle, metrics per epoch
``<prefix>-model-evaluation``             each candidate-versus-production evaluation
========================================  =====================================================

Registered models are named ``<prefix>-<task>`` (``predmaint-ai4i``,
``predmaint-cmapss-fd001``...). A version's source is the ``bundle`` artifact
of its run, which holds every file of the local bundle with its checksums. The
alias ``production`` and a ``lifecycle_stage`` tag on each version mirror
``lifecycle.json`` (:func:`sync_lifecycle`); the local registry stays the
source of truth for serving, so inference never depends on MLflow being up.

Logging is idempotent: a bundle that already has a run is not logged again.
Only the explicit :class:`~mlflow.MlflowClient` API is used (no global active
run), which is safe inside the API server's worker threads.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any, ParamSpec, TypeVar

import httpx

from predmaint.config import Settings
from predmaint.mlops import lifecycle
from predmaint.models.registry import ModelEntry, load_verified_entry

os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

logger = logging.getLogger(__name__)
P = ParamSpec("P")
R = TypeVar("R")

PARAM_LIMIT = 500
ROLE_TAG = "predmaint.role"
VERSION_TAG = "predmaint.model_version"
TASK_TAG = "predmaint.task"
EXPERIMENTS = {
    "classification": "failure-classification",
    "anomaly": "anomaly-detection",
    "rul": "rul-regression",
    "lstm": "lstm-forecasting",
    "evaluation": "model-evaluation",
}


class TrackingError(RuntimeError):
    """MLflow is not configured, unreachable, or rejected a request."""


def _client(settings: Settings) -> Any:
    if not settings.mlflow_tracking_uri:
        raise TrackingError("PDM_MLFLOW_TRACKING_URI is not set")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", str(int(settings.mlflow_timeout_seconds)))
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "3")
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_registry_uri(settings.mlflow_tracking_uri)
    return MlflowClient(
        tracking_uri=settings.mlflow_tracking_uri, registry_uri=settings.mlflow_tracking_uri
    )


def experiment_name(settings: Settings, key: str) -> str:
    return f"{settings.mlflow_experiment_prefix}-{EXPERIMENTS[key]}"


def registered_model_name(settings: Settings, task: str) -> str:
    return f"{settings.mlflow_experiment_prefix}-{task.replace('_', '-')}"


def server_status(settings: Settings) -> dict[str, Any]:
    """Whether the tracking server answers its health endpoint."""
    uri = settings.mlflow_tracking_uri
    if not uri:
        return {"configured": False, "reachable": False, "uri": None}
    if not uri.startswith(("http://", "https://")):
        return {"configured": True, "reachable": True, "uri": uri}
    try:
        response = httpx.get(f"{uri.rstrip('/')}/health", timeout=5)
        return {"configured": True, "reachable": response.status_code == 200, "uri": uri}
    except httpx.HTTPError as exc:
        return {"configured": True, "reachable": False, "uri": uri, "error": str(exc)}


def _wrap(action: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator turning MLflow and network errors into :class:`TrackingError`."""

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(function)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return function(*args, **kwargs)
            except TrackingError:
                raise
            except Exception as exc:  # MLflow raises many exception types
                raise TrackingError(f"{action}: {type(exc).__name__}: {exc}") from exc

        return wrapper

    return decorate


def _experiment_id(client: Any, name: str, description: str) -> str:
    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        if experiment.lifecycle_stage == "deleted":
            client.restore_experiment(experiment.experiment_id)
        return str(experiment.experiment_id)
    return str(client.create_experiment(name, tags={"mlflow.note.content": description}))


def _flatten(data: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            yield from _flatten(value, f"{name}.")
        else:
            yield name, value


def _params(data: Mapping[str, Any]) -> dict[str, str]:
    out = {}
    for key, value in _flatten(data):
        text = json.dumps(value) if isinstance(value, list | tuple) else str(value)
        out[key] = text[:PARAM_LIMIT]
    return out


def _metrics(data: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    out = {}
    for key, value in _flatten(data, prefix):
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if value != value or value in (float("inf"), float("-inf")):
            continue
        out[key] = float(value)
    return out


def _log(
    client: Any,
    run_id: str,
    *,
    params: Mapping[str, Any] = {},
    metrics: Mapping[str, float] = {},
    tags: Mapping[str, str] = {},
) -> None:
    from mlflow.entities import Metric, Param, RunTag

    timestamp = _now_ms()
    param_list = [Param(k, str(v)) for k, v in params.items()]
    metric_list = [Metric(k, float(v), timestamp, 0) for k, v in metrics.items()]
    tag_list = [RunTag(k, str(v)) for k, v in tags.items()]
    # MLflow limits one batch to 100 params / 1000 metrics / 100 tags.
    for start in range(0, max(len(param_list), len(metric_list), len(tag_list), 1), 100):
        client.log_batch(
            run_id,
            metrics=metric_list[start : start + 100],
            params=param_list[start : start + 100],
            tags=tag_list[start : start + 100],
        )


def _now_ms() -> int:
    import time

    return int(time.time() * 1000)


def _git_commit(settings: Settings) -> dict[str, str]:
    git = shutil.which("git")
    if git is None:
        return {}
    try:
        commit = subprocess.run(  # noqa: S603 - fixed arguments, resolved git binary
            [git, "rev-parse", "HEAD"],
            cwd=settings.project_root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(  # noqa: S603 - fixed arguments, resolved git binary
            [git, "status", "--porcelain", "--untracked-files=no"],
            cwd=settings.project_root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {}
    return {"predmaint.git_commit": commit, "predmaint.git_dirty": str(bool(dirty)).lower()}


def _start_run(
    client: Any, experiment_id: str, name: str, tags: Mapping[str, str], parent: str | None = None
) -> str:
    run_tags = dict(tags)
    if parent:
        run_tags["mlflow.parentRunId"] = parent
    run = client.create_run(experiment_id, run_name=name, tags=run_tags)
    return str(run.info.run_id)


def find_bundle_run(client: Any, settings: Settings, task: str, version: str) -> str | None:
    key = "classification" if task == "ai4i" else "rul"
    experiment = client.get_experiment_by_name(experiment_name(settings, key))
    if experiment is None:
        return None
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.`{VERSION_TAG}` = '{version}' and tags.`{TASK_TAG}` = '{task}' "
        f"and tags.`{ROLE_TAG}` = 'bundle'",
        max_results=1,
    )
    return str(runs[0].info.run_id) if runs else None


def _report(entry: ModelEntry) -> dict[str, Any]:
    path = entry.directory / "evaluation_report.json"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return data


def _figures(settings: Settings, entry: ModelEntry, report: Mapping[str, Any]) -> list[str]:
    """Report figures, only if the report on disk is still the one of this version."""
    if entry.task == "ai4i":
        summary = settings.reports_dir / "models" / "ai4i" / "summary.json"
    else:
        subset = entry.task.removeprefix("cmapss_").upper()
        summary = settings.reports_dir / "models" / "cmapss" / subset / "summary.json"
    if not summary.is_file():
        return []
    current = json.loads(summary.read_text(encoding="utf-8"))
    if current.get("model_version") != entry.version:
        return []
    paths = [settings.reports_dir / p for p in report.get("figures", [])]
    return [str(p) for p in paths if p.is_file()]


def _common_tags(
    settings: Settings, entry: ModelEntry, extra: Mapping[str, str] | None
) -> dict[str, str]:
    meta = entry.metadata
    env = meta.get("environment", {})
    return {
        TASK_TAG: entry.task,
        VERSION_TAG: entry.version,
        "predmaint.dataset": str(meta.get("dataset_name")),
        "predmaint.dataset_version": str(meta.get("dataset_version")),
        "predmaint.trained_at": str(meta.get("created_at")),
        "predmaint.python": str(env.get("python")),
        "predmaint.scikit_learn": str(env.get("scikit-learn")),
        "predmaint.torch": str(env.get("torch")),
        "predmaint.xgboost": str(env.get("xgboost")),
        "predmaint.metadata_sha256": lifecycle.bundle_digest(settings, entry.task, entry.version),
        **_git_commit(settings),
        **(extra or {}),
    }


def _log_ai4i(client: Any, settings: Settings, entry: ModelEntry, tags: dict[str, str]) -> str:
    report = _report(entry)
    meta = entry.metadata
    selected = str(meta["selected_model"])
    experiment = _experiment_id(
        client,
        experiment_name(settings, "classification"),
        "AI4I 2020 machine failure classification (logistic regression, random forest, "
        "XGBoost; imbalance strategies compared). One run per registered bundle.",
    )
    run_id = _start_run(client, experiment, f"ai4i@{entry.version}", {**tags, ROLE_TAG: "bundle"})
    classification = report.get("classification", {})
    _log(
        client,
        run_id,
        params=_params(
            {
                "dataset_version": meta.get("dataset_version"),
                "selected_model": selected,
                "selected_imbalance_strategy": meta.get("selected_imbalance_strategy"),
                "decision_threshold": meta.get("decision_threshold"),
                "feature_count": len(meta.get("feature_columns", [])),
                "classification": classification.get("config", {}),
                "anomaly": (report.get("anomaly_detection") or {}).get("config", {}),
            }
        ),
        metrics={
            **_metrics(meta.get("validation_metrics", {}), "val_"),
            **_metrics(meta.get("test_metrics", {}), "test_"),
            "training_duration_seconds": float(meta.get("training_duration_seconds", 0.0)),
            **{
                f"imbalance.{strategy}.{family}.{metric}": float(value)
                for strategy, families in (classification.get("imbalance_comparison") or {}).items()
                for family, values in families.items()
                for metric, value in values.items()
                if isinstance(value, int | float)
            },
        },
    )
    for family, evaluation in (classification.get("evaluations") or {}).items():
        child = _start_run(
            client,
            experiment,
            f"ai4i@{entry.version}/{family}",
            {**tags, ROLE_TAG: "candidate_family", "predmaint.family": family},
            parent=run_id,
        )
        _log(
            client,
            child,
            params={
                "family": family,
                "imbalance_strategy": str(evaluation.get("imbalance_strategy")),
            },
            metrics={
                **_metrics(evaluation.get("val", {}), "val_"),
                **_metrics(evaluation.get("test", {}), "test_"),
            },
            tags={"predmaint.selected": str(family == selected).lower()},
        )
        client.set_terminated(child)

    anomaly = report.get("anomaly_detection") or {}
    anomaly_experiment = _experiment_id(
        client,
        experiment_name(settings, "anomaly"),
        "Isolation Forest anomaly detection on AI4I operating states, evaluated against "
        "failure labels. Shipped in the same bundle as the failure classifier.",
    )
    anomaly_run = _start_run(
        client,
        anomaly_experiment,
        f"ai4i-anomaly@{entry.version}",
        {**tags, ROLE_TAG: "anomaly_detector", "predmaint.bundle_run_id": run_id},
    )
    _log(
        client,
        anomaly_run,
        params=_params(
            {"anomaly": anomaly.get("config", {}), "threshold": meta.get("anomaly_threshold")}
        ),
        metrics={
            **_metrics(_scalar_only(anomaly.get("validation_evaluation", {})), "val_"),
            **_metrics(_scalar_only(anomaly.get("test_evaluation", {})), "test_"),
        },
    )
    client.set_terminated(anomaly_run)
    return run_id


def _scalar_only(data: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if isinstance(v, int | float) and not isinstance(v, bool)}


def _log_cmapss(client: Any, settings: Settings, entry: ModelEntry, tags: dict[str, str]) -> str:
    report = _report(entry)
    meta = entry.metadata
    subset = str(meta.get("subset") or entry.task.removeprefix("cmapss_").upper())
    selected = str(meta["selected_model"])
    training_config = meta.get("training_config", {})
    experiment = _experiment_id(
        client,
        experiment_name(settings, "rul"),
        "NASA C-MAPSS remaining useful life (random forest, XGBoost, LSTM per subset). "
        "One run per registered bundle; the selected family is the one served.",
    )
    run_id = _start_run(
        client, experiment, f"{entry.task}@{entry.version}", {**tags, ROLE_TAG: "bundle"}
    )
    _log(
        client,
        run_id,
        params=_params(
            {
                "subset": subset,
                "dataset_version": meta.get("dataset_version"),
                "selected_model": selected,
                "rul_upper_cap": meta.get("rul_upper_cap"),
                "feature_count": len(meta.get("feature_columns", [])),
                "regression": training_config.get("regression_config", {}),
                "max_train_engines": training_config.get("max_train_engines"),
            }
        ),
        metrics={
            **_metrics(_scalar_only(meta.get("validation_metrics", {})), "val_"),
            **_metrics(_scalar_only(meta.get("test_metrics", {})), "test_"),
            "training_duration_seconds": float(meta.get("training_duration_seconds", 0.0)),
        },
    )
    for family, evaluation in (report.get("models") or {}).items():
        child = _start_run(
            client,
            experiment,
            f"{entry.task}@{entry.version}/{family}",
            {**tags, ROLE_TAG: "candidate_family", "predmaint.family": family},
            parent=run_id,
        )
        _log(
            client,
            child,
            params={"family": family},
            metrics={
                **_metrics(_scalar_only(evaluation.get("val") or {}), "val_"),
                **_metrics(_scalar_only(evaluation.get("test") or {}), "test_"),
            },
            tags={"predmaint.selected": str(family == selected).lower()},
        )
        client.set_terminated(child)

    lstm = report.get("lstm_training") or {}
    lstm_experiment = _experiment_id(
        client,
        experiment_name(settings, "lstm"),
        "PyTorch LSTM degradation forecasting on C-MAPSS sequences: per-epoch training and "
        "validation error, early stopping, device used.",
    )
    lstm_run = _start_run(
        client,
        lstm_experiment,
        f"{entry.task}-lstm@{entry.version}",
        {
            **tags,
            ROLE_TAG: "lstm",
            "predmaint.bundle_run_id": run_id,
            "predmaint.device": str(lstm.get("device_used")),
        },
    )
    from mlflow.entities import Metric

    history_metrics = [
        Metric(key, float(value), _now_ms(), int(row["epoch"]))
        for row in lstm.get("history", [])
        for key, value in row.items()
        if key != "epoch" and isinstance(value, int | float)
    ]
    for start in range(0, len(history_metrics), 1000):
        client.log_batch(lstm_run, metrics=history_metrics[start : start + 1000])
    lstm_eval = (report.get("models") or {}).get("lstm") or {}
    _log(
        client,
        lstm_run,
        params=_params(
            {"lstm": lstm.get("config", {}), "sequence_window": report.get("sequence_window")}
        ),
        metrics={
            "best_epoch": float(lstm.get("best_epoch") or 0),
            "epochs_ran": float(lstm.get("epochs_ran") or 0),
            **_metrics(_scalar_only(lstm_eval.get("val") or {}), "final_val_"),
            **_metrics(_scalar_only(lstm_eval.get("test") or {}), "final_test_"),
        },
    )
    client.set_terminated(lstm_run)
    return run_id


def _register(client: Any, settings: Settings, entry: ModelEntry, run_id: str) -> str:
    name = registered_model_name(settings, entry.task)
    try:
        client.get_registered_model(name)
    except Exception:
        client.create_registered_model(
            name,
            description=f"PredMaint {entry.task} bundles. Serving follows the local "
            "lifecycle.json; the 'production' alias mirrors it.",
        )
    existing = client.search_model_versions(f"name='{name}' and run_id='{run_id}'")
    if existing:
        return str(existing[0].version)
    version = client.create_model_version(
        name,
        source=f"runs:/{run_id}/bundle",
        run_id=run_id,
        tags={
            "predmaint_version": entry.version,
            "dataset_version": str(entry.metadata.get("dataset_version")),
            "selected_model": str(entry.metadata.get("selected_model")),
        },
        description=f"{entry.task}@{entry.version}",
    )
    return str(version.version)


@_wrap("logging the bundle to MLflow")
def track_bundle(
    settings: Settings,
    entry: ModelEntry,
    *,
    tags: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Log a bundle (params, metrics, artifacts) and register it as a model version."""
    client = _client(settings)
    run_id = find_bundle_run(client, settings, entry.task, entry.version)
    created = run_id is None
    if run_id is None:
        common = _common_tags(settings, entry, tags)
        run_id = (
            _log_ai4i(client, settings, entry, common)
            if entry.task == "ai4i"
            else _log_cmapss(client, settings, entry, common)
        )
        client.log_artifacts(run_id, str(entry.directory), "bundle")
        report = _report(entry)
        for figure in _figures(settings, entry, report):
            client.log_artifact(run_id, figure, "figures")
        client.set_terminated(run_id)
    model_version = _register(client, settings, entry, run_id)
    sync_lifecycle(settings, entry.task, client=client)
    return {
        "run_id": run_id,
        "created": created,
        "registered_model": registered_model_name(settings, entry.task),
        "model_version": model_version,
    }


@_wrap("logging the evaluation to MLflow")
def log_evaluation(settings: Settings, report: Mapping[str, Any]) -> str:
    client = _client(settings)
    experiment = _experiment_id(
        client,
        experiment_name(settings, "evaluation"),
        "Candidate-versus-production acceptance evaluations on a shared held-out benchmark.",
    )
    candidate = report["candidate"]["version"]
    baseline = (report.get("baseline") or {}).get("version")
    run_id = _start_run(
        client,
        experiment,
        f"{report['task']}: {candidate} vs {baseline or 'criteria'}",
        {
            TASK_TAG: str(report["task"]),
            VERSION_TAG: candidate,
            ROLE_TAG: "evaluation",
            "predmaint.baseline_version": str(baseline),
            "predmaint.evaluation_id": str(report["evaluation_id"]),
            "predmaint.passed": str(report["passed"]).lower(),
            **{f"predmaint.{k}": str(v) for k, v in (report.get("tags") or {}).items()},
        },
    )
    metrics = report.get("metrics") or {}
    _log(
        client,
        run_id,
        params=_params(
            {
                "criteria": report.get("criteria", {}),
                "benchmark_samples": report["benchmark"]["samples"],
            }
        ),
        metrics={
            **_metrics(_scalar_only(metrics.get("candidate") or {}), "candidate_"),
            **_metrics(_scalar_only(metrics.get("baseline") or {}), "baseline_"),
            "passed": 1.0 if report["passed"] else 0.0,
            "failed_checks": float(sum(not c["passed"] for c in report["checks"])),
        },
    )
    client.log_dict(run_id, dict(report), "evaluation.json")
    client.set_terminated(run_id)
    return str(run_id)


def _versions(client: Any, settings: Settings, task: str) -> list[Any]:
    name = registered_model_name(settings, task)
    return list(client.search_model_versions(f"name='{name}'"))


@_wrap("updating the MLflow registry")
def sync_lifecycle(settings: Settings, task: str, *, client: Any = None) -> dict[str, Any]:
    """Point the ``production`` alias and ``lifecycle_stage`` tags at the local lifecycle."""
    client = client or _client(settings)
    name = registered_model_name(settings, task)
    status = lifecycle.task_status(settings, task)
    stages = {v["version"]: v["stage"] for v in status["versions"]}
    production_mv: str | None = None
    for model_version in _versions(client, settings, task):
        local = model_version.tags.get("predmaint_version")
        stage = stages.get(local, "unknown")
        if model_version.tags.get("lifecycle_stage") != stage:
            client.set_model_version_tag(name, model_version.version, "lifecycle_stage", stage)
        if local == status["production"]:
            production_mv = str(model_version.version)
    if production_mv is not None:
        client.set_registered_model_alias(name, "production", production_mv)
    else:
        with contextlib.suppress(Exception):  # there was no alias to delete
            client.delete_registered_model_alias(name, "production")
    return {"registered_model": name, "production_model_version": production_mv}


@_wrap("reading the MLflow registry")
def production_from_registry(settings: Settings, task: str) -> dict[str, Any] | None:
    """The registered version behind the ``production`` alias (``None`` without one)."""
    client = _client(settings)
    name = registered_model_name(settings, task)
    try:
        version = client.get_model_version_by_alias(name, "production")
    except Exception:
        return None
    return {
        "registered_model": name,
        "model_version": str(version.version),
        "predmaint_version": version.tags.get("predmaint_version"),
        "run_id": version.run_id,
        "source": version.source,
    }


@_wrap("downloading a registered bundle from MLflow")
def download_bundle(settings: Settings, task: str, version: str, destination: str) -> str:
    """Download the bundle artifact of a registered version (for verification or restore)."""
    client = _client(settings)
    run_id = find_bundle_run(client, settings, task, version)
    if run_id is None:
        raise TrackingError(f"{task}@{version} has no MLflow run")
    return str(client.download_artifacts(run_id, "bundle", destination))


RUNS_CACHE_SECONDS = 30.0
_runs_cache: dict[tuple[str, str | None, int], tuple[float, list[dict[str, Any]]]] = {}


def recent_runs(
    settings: Settings, *, task: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    """Recent runs across the PredMaint experiments, newest first.

    Cached for :data:`RUNS_CACHE_SECONDS`: searching several experiments on
    the tracking server takes seconds, and the list changes only when a model
    is trained or evaluated.
    """
    key = (str(settings.mlflow_tracking_uri), task, limit)
    cached = _runs_cache.get(key)
    if cached is not None and time.monotonic() - cached[0] < RUNS_CACHE_SECONDS:
        return [dict(run) for run in cached[1]]
    runs = _search_runs(settings, task=task, limit=limit)
    _runs_cache[key] = (time.monotonic(), runs)
    return [dict(run) for run in runs]


@_wrap("searching MLflow runs")
def _search_runs(settings: Settings, *, task: str | None, limit: int) -> list[dict[str, Any]]:
    client = _client(settings)
    names = {key: experiment_name(settings, key) for key in EXPERIMENTS}
    experiments = {}
    for key, name in names.items():
        experiment = client.get_experiment_by_name(name)
        if experiment is not None:
            experiments[str(experiment.experiment_id)] = key
    if not experiments:
        return []
    filters = ["attributes.status != 'RUNNING'"]
    if task:
        filters.append(f"tags.`{TASK_TAG}` = '{task}'")
    runs = client.search_runs(
        list(experiments),
        filter_string=" and ".join(filters),
        order_by=["attributes.start_time DESC"],
        max_results=limit,
    )
    out = []
    for run in runs:
        if run.data.tags.get(ROLE_TAG) == "candidate_family":
            continue
        out.append(
            {
                "run_id": run.info.run_id,
                "experiment": experiments.get(str(run.info.experiment_id)),
                "name": run.info.run_name,
                "status": run.info.status,
                "start_time": run.info.start_time,
                "end_time": run.info.end_time,
                "task": run.data.tags.get(TASK_TAG),
                "model_version": run.data.tags.get(VERSION_TAG),
                "role": run.data.tags.get(ROLE_TAG),
                "metrics": dict(run.data.metrics),
                "tags": {k: v for k, v in run.data.tags.items() if k.startswith("predmaint.")},
            }
        )
    return out


def track_registry(settings: Settings, task: str | None = None) -> list[dict[str, Any]]:
    """Log every local bundle that is not in MLflow yet (and refresh aliases)."""
    from predmaint.models.registry import list_registered_models

    results = []
    for item in list_registered_models(settings.registry_dir):
        if task and item["task"] != task:
            continue
        entry = load_verified_entry(settings.registry_dir, item["task"], item["version"])
        results.append(
            {"task": entry.task, "version": entry.version, **track_bundle(settings, entry)}
        )
    return results
