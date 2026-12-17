"""The retraining pipeline: train a candidate, evaluate it, keep or replace production.

Steps (each recorded in the returned report):

1. **Start from production.** The candidate uses the production model's own
   recorded training configuration (and its dataset configuration), so the
   only differences are the ones asked for: new labelled data and/or explicit
   configuration overrides.
2. **Validate the new data.** A labelled snapshot (see
   :mod:`predmaint.mlops.labels`) must exist, match its checksum and have
   passed validation when it was written. The dataset pipeline then runs its
   own quality checks on the combined data and stops on any blocking problem.
3. **Train** the candidate. It is registered as a new bundle; production is
   not touched. If the inputs are unchanged the result is the same version
   as production (training is deterministic for the same data and config),
   and the run ends as ``unchanged``.
4. **Evaluate** it against production on a shared held-out benchmark
   (:mod:`predmaint.mlops.gate`).
5. **Decide.** A candidate that fails any check is ``rejected`` and production
   stays as it is. One that passes is ``accepted`` and waits for an engineer
   to promote it, unless automatic promotion is enabled, in which case it is
   ``promoted``.

Unlabelled production readings never enter training: only observations with
a recorded outcome (in a validated snapshot) do.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Literal

from predmaint.config import Settings
from predmaint.mlops import gate, labels, lifecycle
from predmaint.models.anomaly import AnomalyConfig
from predmaint.models.classification import Ai4iClassificationConfig
from predmaint.models.lstm import LstmConfig
from predmaint.models.registry import ModelEntry, ModelRegistryError, load_verified_entry
from predmaint.models.regression import CmapssRegressionConfig
from predmaint.pipelines.config import Ai4iConfig, CmapssConfig

Trigger = Literal["manual", "drift", "schedule", "performance", "labels"]
Outcome = Literal["promoted", "accepted", "rejected", "unchanged"]

OVERRIDE_KEYS: dict[str, tuple[str, ...]] = {
    "ai4i": ("classification", "anomaly"),
    "cmapss": ("regression", "lstm"),
}


class RetrainingError(ModelRegistryError):
    """The pipeline could not run to a decision (bad input, data or training failure)."""


def _family(task: str) -> str:
    return "ai4i" if task == "ai4i" else "cmapss"


def _check_overrides(task: str, overrides: dict[str, Any]) -> None:
    allowed = OVERRIDE_KEYS[_family(task)]
    unknown = [key for key in overrides if key not in allowed]
    if unknown:
        raise RetrainingError(f"unknown override section(s) {unknown}; allowed: {list(allowed)}")
    for key, value in overrides.items():
        if not isinstance(value, dict):
            raise RetrainingError(f"override {key!r} must be an object")


def _dataset_config(settings: Settings, entry: ModelEntry) -> dict[str, Any]:
    from predmaint.pipelines import ai4i as ai4i_pipeline
    from predmaint.pipelines import artifacts
    from predmaint.pipelines import cmapss as cmapss_pipeline

    if entry.task == "ai4i":
        parent = ai4i_pipeline.processed_parent(settings)
    else:
        parent = cmapss_pipeline.processed_parent(
            settings, entry.task.removeprefix("cmapss_").upper()
        )
    directory = parent / str(entry.metadata["dataset_version"])
    config: dict[str, Any] = dict(artifacts.load_metadata(directory)["config"])
    return config


def _write_report(path: Path | None, report: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def retrain(
    settings: Settings,
    task: str,
    *,
    snapshot_id: str | None = None,
    overrides: dict[str, Any] | None = None,
    trigger: Trigger = "manual",
    reason: str = "",
    run_tag: str | None = None,
    actor: str = "retraining-pipeline",
    auto_promote: bool | None = None,
    report_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the pipeline for one task and return (and optionally write) its report."""
    from predmaint.pipelines.training import train_ai4i_pipeline, train_cmapss_pipeline

    started = time.perf_counter()
    overrides = dict(overrides or {})
    report: dict[str, Any] = {
        "task": task,
        "trigger": trigger,
        "reason": reason,
        "run_tag": run_tag,
        "snapshot_id": snapshot_id,
        "overrides": overrides,
        "steps": [],
        "status": "running",
    }

    def step(name: str, **details: Any) -> None:
        report["steps"].append({"name": name, "at": lifecycle.utcnow().isoformat(), **details})
        _write_report(report_path, report)
        if verbose:
            print(f"[retrain {task}] {name}: {json.dumps(details, default=str)}", flush=True)

    try:
        _check_overrides(task, overrides)
        if snapshot_id and task != "ai4i":
            raise RetrainingError(
                "labelled snapshots apply to the AI4I failure classifier only; C-MAPSS needs "
                "complete run-to-failure trajectories"
            )
        baseline_version = lifecycle.production_version(settings, task)
        if baseline_version is None:
            raise RetrainingError(f"{task} has no production model to retrain from")
        baseline = load_verified_entry(settings.registry_dir, task, baseline_version)
        report["baseline_version"] = baseline_version
        training_config = dict(baseline.metadata.get("training_config", {}))
        data_config = _dataset_config(settings, baseline)
        step(
            "baseline",
            version=baseline_version,
            dataset_version=baseline.metadata["dataset_version"],
        )

        if snapshot_id:
            meta = labels.snapshot_metadata(settings, snapshot_id)
            labels.snapshot_file_record(settings, snapshot_id)  # checksum
            validation = meta.get("validation", {})
            if not validation.get("passed"):
                raise RetrainingError(f"labelled snapshot {snapshot_id} did not pass validation")
            data_config["supplementary_snapshot"] = snapshot_id
            step(
                "data_validated",
                snapshot_id=snapshot_id,
                rows=meta["rows"],
                label_origins=validation.get("summary", {}).get("label_origins"),
                checks=validation.get("checks"),
            )
        else:
            step(
                "data_validated",
                snapshot_id=None,
                note="no new labelled data; training data unchanged",
            )

        tags = {
            "predmaint.trigger": trigger,
            **({"predmaint.retraining_run": run_tag} if run_tag else {}),
        }
        t0 = time.perf_counter()
        if task == "ai4i":
            candidate = train_ai4i_pipeline(
                settings,
                classification_config=Ai4iClassificationConfig.model_validate(
                    {
                        **training_config.get("classification_config", {}),
                        **overrides.get("classification", {}),
                    }
                ),
                anomaly_config=AnomalyConfig.model_validate(
                    {**training_config.get("anomaly_config", {}), **overrides.get("anomaly", {})}
                ),
                dataset_config=Ai4iConfig.model_validate(data_config),
                verbose=verbose,
                tags=tags,
            )
        else:
            subset = task.removeprefix("cmapss_").upper()
            candidate = train_cmapss_pipeline(
                settings,
                subset,
                regression_config=CmapssRegressionConfig.model_validate(
                    {
                        **training_config.get("regression_config", {}),
                        **overrides.get("regression", {}),
                    }
                ),
                lstm_config=LstmConfig.model_validate(
                    {**training_config.get("lstm_config", {}), **overrides.get("lstm", {})}
                ),
                max_train_engines=training_config.get("max_train_engines"),
                dataset_config=CmapssConfig.model_validate(data_config),
                verbose=verbose,
                tags=tags,
            )
        report["candidate_version"] = candidate.version
        report["dataset_version"] = candidate.metadata["dataset_version"]
        step(
            "trained",
            candidate_version=candidate.version,
            dataset_version=candidate.metadata["dataset_version"],
            seconds=round(time.perf_counter() - t0, 1),
            selected_model=candidate.metadata.get("selected_model"),
        )

        if candidate.version == baseline_version:
            report["outcome"] = "unchanged"
            report["status"] = "completed"
            step("decided", outcome="unchanged", note="same data and configuration as production")
            return report

        evaluation = gate.evaluate_candidate(
            settings,
            task,
            candidate.version,
            baseline_version=baseline_version,
            actor=actor,
            tags={"trigger": trigger, **({"retraining_run": run_tag} if run_tag else {})},
        )
        failed = [c["name"] for c in evaluation["checks"] if not c["passed"]]
        report["evaluation_id"] = evaluation["evaluation_id"]
        report["evaluation"] = {
            "passed": evaluation["passed"],
            "failed_checks": failed,
            "benchmark": evaluation["benchmark"],
            "metrics": evaluation["metrics"],
            "mlflow_run_id": evaluation.get("mlflow_run_id"),
        }
        step("evaluated", passed=evaluation["passed"], failed_checks=failed)

        promote = settings.mlops_auto_promote if auto_promote is None else auto_promote
        if not evaluation["passed"]:
            outcome: Outcome = "rejected"
        elif promote:
            lifecycle.promote(
                settings,
                task,
                candidate.version,
                actor=actor,
                reason=f"automatic promotion after retraining ({trigger}): {reason}".strip(),
                evaluation_id=evaluation["evaluation_id"],
            )
            outcome = "promoted"
        else:
            outcome = "accepted"
        if settings.mlflow_tracking_uri:
            from predmaint.mlops import tracking

            try:
                tracking.sync_lifecycle(settings, task)
            except tracking.TrackingError as exc:
                step("mlflow_sync_failed", error=str(exc))
        report["outcome"] = outcome
        report["status"] = "completed"
        step(
            "decided",
            outcome=outcome,
            production=lifecycle.production_version(settings, task),
        )
        return report
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        step("failed", error=report["error"])
        raise
    finally:
        report["duration_seconds"] = round(time.perf_counter() - started, 1)
        _write_report(report_path, report)
