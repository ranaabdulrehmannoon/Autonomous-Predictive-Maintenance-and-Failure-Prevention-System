"""Model lifecycle: which version serves predictions, and how that changes.

State lives next to the bundles, in ``registry/<task>/lifecycle.json``::

    {
      "schema_version": 1,
      "task": "ai4i",
      "production": "a68f9aa2a4f1",
      "updated_at": "...",
      "history": [
        {"action": "baseline" | "bootstrap" | "promote" | "rollback",
         "version": "...", "previous": "..." | null, "at": "...",
         "actor": "...", "reason": "...", "evaluation_id": "..." | null}
      ]
    }

Rules:

* Training never changes the production version. A new bundle is a
  **candidate** (``LATEST`` only names the newest one built).
* :func:`promote` requires a stored evaluation of exactly that candidate
  bundle (checked by the SHA-256 of its ``metadata.json``) against the current
  production version, that passed every acceptance check and is recent enough.
  If production changed after the evaluation, the candidate must be evaluated
  again.
* :func:`rollback` returns to a version that was in production before. Those
  bundles are protected from being overwritten (see
  :func:`predmaint.models.registry.protected_versions`), and the target is
  checked again (checksums and a test prediction) before the switch.
* Every change is appended to ``history`` and written atomically under a lock
  file, so concurrent promotions from the CLI and the API cannot interleave.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from predmaint.config import Settings
from predmaint.data.integrity import sha256_file
from predmaint.models.registry import (
    LATEST_FILE,
    LIFECYCLE_FILE,
    METADATA_FILE,
    ModelRegistryError,
    list_registered_models,
    load_verified_entry,
    protected_versions,
    read_lifecycle,
)

LIFECYCLE_SCHEMA_VERSION = 1
EVALUATIONS_DIR = "evaluations"
LOCK_FILE = ".lifecycle.lock"
LOCK_TIMEOUT_SECONDS = 30.0
STALE_LOCK_SECONDS = 120.0

Action = Literal["baseline", "bootstrap", "promote", "rollback"]
Stage = Literal["production", "retired", "candidate", "rejected"]


class LifecycleError(ModelRegistryError):
    """A lifecycle change is not allowed (with the reason in the message)."""


def utcnow() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def _task_dir(settings: Settings, task: str) -> Path:
    directory = settings.registry_dir / task
    if not directory.is_dir():
        raise LifecycleError(f"No models are registered for task {task!r}.")
    return directory


@contextmanager
def _locked(task_dir: Path) -> Iterator[None]:
    """Exclusive lock on a task's lifecycle (a lock file created atomically)."""
    path = task_dir / LOCK_FILE
    deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    while True:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(descriptor, f"{os.getpid()} {time.time()}".encode())
            os.close(descriptor)
            break
        except FileExistsError:
            try:
                age = time.time() - path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > STALE_LOCK_SECONDS:
                path.unlink(missing_ok=True)  # left behind by a crashed process
                continue
            if time.monotonic() > deadline:
                raise LifecycleError(
                    f"Another lifecycle change for {task_dir.name} is in progress."
                ) from None
            time.sleep(0.1)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, data: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _empty(task: str) -> dict[str, Any]:
    return {
        "schema_version": LIFECYCLE_SCHEMA_VERSION,
        "task": task,
        "production": None,
        "updated_at": None,
        "history": [],
    }


def load(settings: Settings, task: str) -> dict[str, Any]:
    """The task's lifecycle record (an empty one if it has none yet)."""
    return read_lifecycle(settings.registry_dir / task) or _empty(task)


def is_managed(settings: Settings, task: str) -> bool:
    return (settings.registry_dir / task / LIFECYCLE_FILE).is_file()


def production_version(settings: Settings, task: str) -> str | None:
    """The production version, or for an unmanaged legacy registry its ``LATEST``."""
    task_dir = settings.registry_dir / task
    lifecycle = read_lifecycle(task_dir)
    if lifecycle is not None:
        production = lifecycle.get("production")
        return str(production) if production else None
    latest = task_dir / LATEST_FILE
    return latest.read_text(encoding="utf-8").strip() if latest.is_file() else None


def bundle_digest(settings: Settings, task: str, version: str) -> str:
    """SHA-256 of a bundle's ``metadata.json``, which pins every file's checksum."""
    path = settings.registry_dir / task / version / METADATA_FILE
    if not path.is_file():
        raise LifecycleError(f"Model {task}@{version} does not exist.")
    return sha256_file(path)


def _append(
    lifecycle: dict[str, Any],
    *,
    action: Action,
    version: str,
    actor: str,
    reason: str,
    evaluation_id: str | None = None,
) -> dict[str, Any]:
    event = {
        "action": action,
        "version": version,
        "previous": lifecycle.get("production"),
        "at": utcnow().isoformat(),
        "actor": actor,
        "reason": reason,
        "evaluation_id": evaluation_id,
    }
    lifecycle["history"].append(event)
    lifecycle["production"] = version
    lifecycle["updated_at"] = event["at"]
    return event


def _serving_changed() -> None:
    """Let this process's predictions use the new production version at once."""
    from predmaint.inference.engine import forget_serving_versions

    forget_serving_versions()


# --- evaluations ------------------------------------------------------------------


def save_evaluation(settings: Settings, task: str, report: dict[str, Any]) -> Path:
    """Store an evaluation report (written once, never modified)."""
    directory = _task_dir(settings, task) / EVALUATIONS_DIR
    directory.mkdir(exist_ok=True)
    path = directory / f"{report['evaluation_id']}.json"
    if path.exists():
        raise LifecycleError(f"Evaluation {report['evaluation_id']} already exists.")
    _atomic_write_json(path, report)
    return path


def list_evaluations(settings: Settings, task: str) -> list[dict[str, Any]]:
    """Every stored evaluation of the task, newest first."""
    directory = settings.registry_dir / task / EVALUATIONS_DIR
    if not directory.is_dir():
        return []
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in directory.glob("*.json")]
    return sorted(reports, key=lambda r: str(r["created_at"]), reverse=True)


def get_evaluation(settings: Settings, task: str, evaluation_id: str) -> dict[str, Any]:
    if not evaluation_id.replace("-", "").replace("_", "").isalnum():
        raise LifecycleError("Invalid evaluation id.")
    path = settings.registry_dir / task / EVALUATIONS_DIR / f"{evaluation_id}.json"
    if not path.is_file():
        raise LifecycleError(f"Evaluation {evaluation_id} does not exist for {task}.")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _authorising_evaluation(
    settings: Settings,
    task: str,
    version: str,
    baseline: str | None,
    evaluation_id: str | None,
) -> dict[str, Any]:
    """The evaluation allowing ``version`` to replace ``baseline``, or an error saying why not."""
    if evaluation_id is not None:
        report = get_evaluation(settings, task, evaluation_id)
    else:
        matching = [
            r
            for r in list_evaluations(settings, task)
            if r["candidate"]["version"] == version
            and (r.get("baseline") or {}).get("version") == baseline
        ]
        if not matching:
            against = f"production version {baseline}" if baseline else "the acceptance criteria"
            raise LifecycleError(
                f"{task}@{version} has not been evaluated against {against}. "
                "Run the evaluation first (`predmaint-mlops evaluate`)."
            )
        report = matching[0]
    if report["candidate"]["version"] != version:
        raise LifecycleError(f"Evaluation {report['evaluation_id']} is for another version.")
    evaluated_baseline = (report.get("baseline") or {}).get("version")
    if evaluated_baseline != baseline:
        raise LifecycleError(
            f"Evaluation {report['evaluation_id']} compared against {evaluated_baseline}, but "
            f"production is now {baseline}. Evaluate the candidate again."
        )
    if not report["passed"]:
        failed = [c["name"] for c in report["checks"] if not c["passed"]]
        raise LifecycleError(
            f"{task}@{version} failed its evaluation ({', '.join(failed) or 'see report'}); "
            "the production model is kept."
        )
    created = datetime.fromisoformat(report["created_at"])
    max_age = timedelta(hours=settings.mlops_acceptance.max_evaluation_age_hours)
    if utcnow() - created > max_age:
        raise LifecycleError(
            f"Evaluation {report['evaluation_id']} is older than "
            f"{settings.mlops_acceptance.max_evaluation_age_hours:g} hours. Evaluate again."
        )
    if report["candidate"]["metadata_sha256"] != bundle_digest(settings, task, version):
        raise LifecycleError(
            f"The bundle of {task}@{version} changed after it was evaluated. Evaluate again."
        )
    return report


# --- changes ----------------------------------------------------------------------


def init_baseline(
    settings: Settings, task: str, *, actor: str, reason: str
) -> dict[str, Any] | None:
    """Start managing a legacy registry: its current ``LATEST`` becomes production.

    Records the model that was already serving predictions before lifecycle
    management existed (it was evaluated when it was trained). Does nothing
    for a task that is already managed. Returns the event, or ``None``.
    """
    task_dir = _task_dir(settings, task)
    with _locked(task_dir):
        if (task_dir / LIFECYCLE_FILE).is_file():
            return None
        latest = task_dir / LATEST_FILE
        if not latest.is_file():
            raise LifecycleError(f"Task {task} has no model to record as the baseline.")
        version = latest.read_text(encoding="utf-8").strip()
        load_verified_entry(settings.registry_dir, task, version)
        lifecycle = _empty(task)
        event = _append(lifecycle, action="baseline", version=version, actor=actor, reason=reason)
        _atomic_write_json(task_dir / LIFECYCLE_FILE, lifecycle)
        _serving_changed()
        return event


def promote(
    settings: Settings,
    task: str,
    version: str,
    *,
    actor: str,
    reason: str,
    evaluation_id: str | None = None,
) -> dict[str, Any]:
    """Make ``version`` the production model, if its evaluation allows it.

    The first model of a task (nothing in production) needs an evaluation
    against the absolute criteria only; that is recorded as ``bootstrap``.
    """
    task_dir = _task_dir(settings, task)
    with _locked(task_dir):
        lifecycle = load(settings, task)
        current = lifecycle.get("production")
        if current == version:
            raise LifecycleError(f"{task}@{version} is already in production.")
        load_verified_entry(settings.registry_dir, task, version)  # integrity first
        report = _authorising_evaluation(settings, task, version, current, evaluation_id)
        event = _append(
            lifecycle,
            action="promote" if current else "bootstrap",
            version=version,
            actor=actor,
            reason=reason,
            evaluation_id=str(report["evaluation_id"]),
        )
        _atomic_write_json(task_dir / LIFECYCLE_FILE, lifecycle)
        _serving_changed()
        return event


def rollback_target(settings: Settings, task: str) -> str | None:
    """The version that was in production immediately before the current one."""
    lifecycle = load(settings, task)
    current = lifecycle.get("production")
    for event in reversed(lifecycle["history"]):
        if event["version"] == current and event.get("previous"):
            return str(event["previous"])
    return None


def rollback(
    settings: Settings,
    task: str,
    *,
    actor: str,
    reason: str,
    to: str | None = None,
    check: Callable[[str], list[str]] | None = None,
) -> dict[str, Any]:
    """Return production to an earlier production version.

    ``to`` defaults to the version that served before the current one; any
    other target must have been in production before. ``check`` (normally
    :func:`predmaint.mlops.gate.smoke_test`) must report no problems for the
    target, or nothing changes.
    """
    task_dir = _task_dir(settings, task)
    with _locked(task_dir):
        lifecycle = load(settings, task)
        current = lifecycle.get("production")
        target = to or rollback_target(settings, task)
        if target is None:
            raise LifecycleError(f"{task} has no earlier production version to roll back to.")
        if target == current:
            raise LifecycleError(f"{task}@{target} is already in production.")
        if target not in protected_versions(task_dir):
            raise LifecycleError(
                f"{task}@{target} was never in production. Only earlier production versions "
                "are rollback targets; promote a candidate through its evaluation instead."
            )
        load_verified_entry(settings.registry_dir, task, target)
        problems = check(target) if check is not None else []
        if problems:
            raise LifecycleError(
                f"{task}@{target} failed its pre-rollback check: {'; '.join(problems)}"
            )
        event = _append(lifecycle, action="rollback", version=target, actor=actor, reason=reason)
        _atomic_write_json(task_dir / LIFECYCLE_FILE, lifecycle)
        _serving_changed()
        return event


# --- views ------------------------------------------------------------------------


def version_stage(
    version: str, production: str | None, retired: set[str], latest_eval: dict[str, Any] | None
) -> Stage:
    if version == production:
        return "production"
    if version in retired:
        return "retired"
    if latest_eval is not None and not latest_eval["passed"]:
        return "rejected"
    return "candidate"


def task_status(
    settings: Settings, task: str, *, entries: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Production version, every version with its stage and latest evaluation, and history."""
    task_dir = settings.registry_dir / task
    lifecycle = load(settings, task)
    production = production_version(settings, task)
    retired = protected_versions(task_dir) - ({production} if production else set())
    evaluations = list_evaluations(settings, task)
    latest_by_version: dict[str, dict[str, Any]] = {}
    for report in evaluations:  # newest first
        latest_by_version.setdefault(report["candidate"]["version"], report)
    versions = []
    # ``entries``: a registry listing the caller already has (verifying every
    # bundle is the expensive part, so callers that need several tasks list once).
    listing = (
        entries
        if entries is not None
        else list_registered_models(settings.registry_dir, tasks=[task])
    )
    for entry in listing:
        if entry["task"] != task:
            continue
        latest_eval = latest_by_version.get(entry["version"])
        versions.append(
            {
                **entry,
                "stage": version_stage(entry["version"], production, retired, latest_eval),
                "latest_evaluation": _evaluation_summary(latest_eval) if latest_eval else None,
            }
        )
    versions.sort(key=lambda v: str(v.get("created_at") or ""), reverse=True)
    return {
        "task": task,
        "managed": is_managed(settings, task),
        "production": production,
        "rollback_target": rollback_target(settings, task),
        "versions": versions,
        "history": list(reversed(lifecycle["history"])),
    }


def _evaluation_summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "evaluation_id": report["evaluation_id"],
        "created_at": report["created_at"],
        "passed": report["passed"],
        "baseline": (report.get("baseline") or {}).get("version"),
        "failed_checks": [c["name"] for c in report["checks"] if not c["passed"]],
    }
