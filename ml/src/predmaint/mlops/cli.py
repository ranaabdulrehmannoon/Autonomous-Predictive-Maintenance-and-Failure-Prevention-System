"""``predmaint-mlops``: model lifecycle, MLflow tracking, drift references and retraining.

Usage:
    uv run predmaint-mlops status [--task TASK] [--json]
    uv run predmaint-mlops init                       # adopt current models as baselines
    uv run predmaint-mlops track [--task TASK]        # log bundles to MLflow, register versions
    uv run predmaint-mlops reference [--task TASK]    # build training-data drift references
    uv run predmaint-mlops evaluate TASK VERSION [--baseline VERSION]
    uv run predmaint-mlops promote TASK VERSION --reason TEXT [--evaluation ID]
    uv run predmaint-mlops rollback TASK --reason TEXT [--to VERSION]
    uv run predmaint-mlops retrain TASK [--snapshot ID] [--overrides JSON] [--trigger manual]
    uv run predmaint-mlops verify-mlflow TASK VERSION # compare the MLflow copy's checksums
    uv run predmaint-mlops prune TASK [--keep 3] [--apply]
"""

from __future__ import annotations

import argparse
import getpass
import json
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from predmaint.config import get_settings
from predmaint.mlops import drift, gate, lifecycle, retrain
from predmaint.models.registry import (
    ModelRegistryError,
    list_registered_models,
    load_verified_entry,
)


def _tasks(settings: Any, task: str | None) -> list[str]:
    tasks = sorted({e["task"] for e in list_registered_models(settings.registry_dir)})
    if task:
        if task not in tasks:
            raise SystemExit(f"unknown task {task!r}; registered: {tasks}")
        return [task]
    return tasks


def _actor(value: str | None) -> str:
    if value:
        return value
    try:
        return f"cli:{getpass.getuser()}"
    except Exception:
        return "cli"


def _print_status(status: dict[str, Any]) -> None:
    managed = "managed" if status["managed"] else "NOT managed (run `predmaint-mlops init`)"
    print(f"{status['task']}: production={status['production']} ({managed})")
    for version in status["versions"]:
        evaluation = version["latest_evaluation"]
        verdict = (
            "-"
            if evaluation is None
            else ("passed" if evaluation["passed"] else f"failed {evaluation['failed_checks']}")
        )
        print(
            f"   {version['version']}  {version['stage']:<10}  created {version['created_at']}  "
            f"model={version['selected_model']}  integrity={'ok' if version['ok'] else 'BROKEN'}  "
            f"last evaluation: {verdict}"
        )
    for event in status["history"][:5]:
        print(
            f"   history: {event['at']} {event['action']} -> {event['version']} "
            f"(from {event['previous']}) by {event['actor']}: {event['reason']}"
        )


def _summary(report: dict[str, Any]) -> None:
    print(f"evaluation {report['evaluation_id']}: {'PASSED' if report['passed'] else 'FAILED'}")
    print(f"  benchmark: {report['benchmark']['description']} (n={report['benchmark']['samples']})")
    for check in report["checks"]:
        print(f"  [{'ok' if check['passed'] else 'FAIL'}] {check['name']}: {check['detail']}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="predmaint-mlops", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="Production version, candidates and history per task.")
    status.add_argument("--task")
    status.add_argument("--json", action="store_true")

    init = sub.add_parser(
        "init", help="Record each task's current model as its production baseline."
    )
    init.add_argument("--actor")

    track = sub.add_parser("track", help="Log bundles to MLflow and register model versions.")
    track.add_argument("--task")

    reference = sub.add_parser("reference", help="Build training-data drift references.")
    reference.add_argument("--task")

    evaluate = sub.add_parser("evaluate", help="Evaluate a candidate against production.")
    evaluate.add_argument("task")
    evaluate.add_argument("version")
    evaluate.add_argument("--baseline", help="Compare with this version instead of production.")
    evaluate.add_argument("--actor")

    promote = sub.add_parser("promote", help="Promote an evaluated candidate to production.")
    promote.add_argument("task")
    promote.add_argument("version")
    promote.add_argument("--reason", required=True)
    promote.add_argument("--evaluation", help="Evaluation id (default: the latest matching one).")
    promote.add_argument("--actor")

    rollback = sub.add_parser("rollback", help="Return to an earlier production version.")
    rollback.add_argument("task")
    rollback.add_argument("--reason", required=True)
    rollback.add_argument("--to", help="Target version (default: the previous production version).")
    rollback.add_argument("--actor")

    run = sub.add_parser(
        "retrain", help="Train a candidate from production's config and evaluate it."
    )
    run.add_argument("task")
    run.add_argument("--snapshot", help="Labelled snapshot id to add (AI4I only).")
    run.add_argument("--overrides", default="{}", help="JSON object of configuration overrides.")
    run.add_argument(
        "--trigger",
        default="manual",
        choices=["manual", "drift", "schedule", "performance", "labels"],
    )
    run.add_argument("--reason", default="")
    run.add_argument("--run-tag", help="Identifier of the retraining run that started this.")
    run.add_argument("--report", type=Path, help="Write the JSON report here.")
    run.add_argument("--actor")
    promote_group = run.add_mutually_exclusive_group()
    promote_group.add_argument(
        "--auto-promote", dest="auto_promote", action="store_true", default=None
    )
    promote_group.add_argument("--no-auto-promote", dest="auto_promote", action="store_false")

    verify = sub.add_parser(
        "verify-mlflow", help="Check a registered bundle in MLflow against the local one."
    )
    verify.add_argument("task")
    verify.add_argument("version")

    prune = sub.add_parser("prune", help="Delete old candidate bundles that never served.")
    prune.add_argument("task")
    prune.add_argument("--keep", type=int, default=3, help="Newest unserved candidates to keep.")
    prune.add_argument("--apply", action="store_true", help="Delete (default: only list).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = get_settings()
    try:
        return _run(args, settings)
    except (ModelRegistryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace, settings: Any) -> int:
    if args.command == "status":
        statuses = [lifecycle.task_status(settings, t) for t in _tasks(settings, args.task)]
        if args.json:
            print(json.dumps(statuses, indent=2, default=str))
        else:
            for status in statuses:
                _print_status(status)
        return 0

    if args.command == "init":
        for task in _tasks(settings, None):
            event = lifecycle.init_baseline(
                settings,
                task,
                actor=_actor(args.actor),
                reason="model already serving predictions when lifecycle management was enabled "
                "(evaluated when trained; see its evaluation report)",
            )
            print(f"{task}: {'baseline ' + event['version'] if event else 'already managed'}")
        return 0

    if args.command == "reference":
        for item in list_registered_models(settings.registry_dir):
            if args.task and item["task"] != args.task:
                continue
            entry = load_verified_entry(settings.registry_dir, item["task"], item["version"])
            print(f"{entry.task}@{entry.version}: {drift.ensure_reference(settings, entry)}")
        return 0

    if args.command == "track":
        from predmaint.mlops import tracking

        for result in tracking.track_registry(settings, args.task):
            state = "logged" if result["created"] else "already logged"
            print(
                f"{result['task']}@{result['version']}: {state}, run {result['run_id']}, "
                f"{result['registered_model']} v{result['model_version']}"
            )
        for task in _tasks(settings, args.task):
            synced = tracking.sync_lifecycle(settings, task)
            print(f"{task}: alias production -> v{synced['production_model_version']}")
        return 0

    if args.command == "evaluate":
        report = gate.evaluate_candidate(
            settings,
            args.task,
            args.version,
            baseline_version=args.baseline,
            actor=_actor(args.actor),
        )
        _summary(report)
        return 0 if report["passed"] else 1

    if args.command in ("promote", "rollback"):
        if args.command == "promote":
            event = lifecycle.promote(
                settings,
                args.task,
                args.version,
                actor=_actor(args.actor),
                reason=args.reason,
                evaluation_id=args.evaluation,
            )
        else:
            event = lifecycle.rollback(
                settings,
                args.task,
                actor=_actor(args.actor),
                reason=args.reason,
                to=args.to,
                check=lambda version: gate.smoke_test(settings, args.task, version),
            )
        print(f"{args.task}: {event['action']} {event['previous']} -> {event['version']}")
        if settings.mlflow_tracking_uri:
            from predmaint.mlops import tracking

            try:
                tracking.sync_lifecycle(settings, args.task)
            except tracking.TrackingError as exc:
                print(f"warning: MLflow alias not updated ({exc}); run `predmaint-mlops track`")
        return 0

    if args.command == "retrain":
        try:
            overrides = json.loads(args.overrides)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--overrides is not valid JSON: {exc}") from exc
        report = retrain.retrain(
            settings,
            args.task,
            snapshot_id=args.snapshot,
            overrides=overrides,
            trigger=args.trigger,
            reason=args.reason,
            run_tag=args.run_tag,
            actor=_actor(args.actor),
            auto_promote=args.auto_promote,
            report_path=args.report,
        )
        print(f"outcome: {report.get('outcome')} (candidate {report.get('candidate_version')})")
        return 0

    if args.command == "verify-mlflow":
        from predmaint.mlops import tracking

        local = load_verified_entry(settings.registry_dir, args.task, args.version)
        with tempfile.TemporaryDirectory() as directory:
            downloaded = Path(
                tracking.download_bundle(settings, args.task, args.version, directory)
            )
            from predmaint.models.registry import verify_model_files

            problems = verify_model_files(downloaded)
            same = (downloaded / "metadata.json").read_bytes() == (
                local.directory / "metadata.json"
            ).read_bytes()
        if problems or not same:
            print(f"MISMATCH: {problems or 'metadata differs from the local bundle'}")
            return 1
        print(
            f"{args.task}@{args.version}: the MLflow copy matches the local bundle (checksums ok)"
        )
        return 0

    if args.command == "prune":
        status = lifecycle.task_status(settings, args.task)
        unserved = [v for v in status["versions"] if v["stage"] in ("candidate", "rejected")]
        doomed = unserved[args.keep :]  # versions are newest first
        for version in doomed:
            verb = "deleting" if args.apply else "would delete"
            print(f"{verb} {args.task}@{version['version']} ({version['stage']})")
            if args.apply:
                shutil.rmtree(settings.registry_dir / args.task / version["version"])
        if not doomed:
            print("nothing to prune")
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    sys.exit(main())
