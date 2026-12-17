"""``predmaint-data``: download, verify, and inventory the project's datasets.

Exit codes: 0 success, 1 a dataset is missing/invalid or an operation failed,
2 invalid command-line usage.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from predmaint.config import Settings, load_settings
from predmaint.data.acquire import acquire_dataset, build_http_client
from predmaint.data.errors import DatasetError
from predmaint.data.inventory import (
    build_inventory,
    render_json,
    render_markdown,
    render_table,
)
from predmaint.data.registry import DATASETS, DatasetSpec, select_datasets
from predmaint.data.verify import DatasetPaths, VerificationResult, verify_dataset

logger = logging.getLogger("predmaint.data")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="predmaint-data",
        description="Acquire, verify, and report on the datasets used by the project.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_selection(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "datasets",
            nargs="*",
            metavar="DATASET",
            help=f"dataset keys (default: all required). Known: {', '.join(DATASETS)}",
        )
        command.add_argument(
            "--include-optional",
            action="store_true",
            help="also select optional datasets when no keys are given",
        )

    sub.add_parser("list", help="list the datasets known to the registry")

    download = sub.add_parser(
        "download", help="download, extract, and verify datasets (idempotent, resumable)"
    )
    add_selection(download)
    download.add_argument(
        "--force", action="store_true", help="re-extract even if the dataset already verifies"
    )

    verify = sub.add_parser("verify", help="verify datasets on disk without changing anything")
    add_selection(verify)
    verify.add_argument(
        "--quick",
        action="store_true",
        help="skip SHA-256 hashing (checks presence, sizes, and content only)",
    )

    inventory = sub.add_parser("inventory", help="write and print the dataset inventory report")
    inventory.add_argument(
        "--quick", action="store_true", help="skip SHA-256 hashing while verifying"
    )
    inventory.add_argument(
        "--no-write",
        action="store_true",
        help="print only; do not write datasets/inventory.json and datasets/INVENTORY.md",
    )
    return parser


def _report(results: list[VerificationResult]) -> None:
    print(render_table(results))
    for result in results:
        for issue in result.issues:
            print(f"  [{result.spec.key}] ISSUE: {issue}")
        for warning in result.warnings:
            print(f"  [{result.spec.key}] warning: {warning}")


def _cmd_list() -> int:
    for spec in DATASETS.values():
        kind = "required" if spec.required else "optional"
        print(f"{spec.key}  ({kind}, {spec.origin.value})  {spec.name}")
        print(f"    source:  {spec.archive.url}")
        print(f"    license: {spec.license}")
    return 0


def _cmd_download(specs: list[DatasetSpec], settings: Settings, *, force: bool) -> int:
    results: list[VerificationResult] = []
    failed = False
    with build_http_client(settings) as client:
        for spec in specs:
            try:
                outcome = acquire_dataset(spec, settings, client=client, force=force)
            except (DatasetError, OSError) as exc:
                failed = True
                logger.error("%s: FAILED: %s", spec.key, exc)
                # Report what is actually on disk after the failure.
                results.append(
                    verify_dataset(
                        spec, DatasetPaths.for_dataset(settings.raw_dir, spec), check_hashes=False
                    )
                )
                continue
            print(f"{spec.key}: {outcome.action.value}")
            results.append(outcome.verification)
    _report(results)
    return 1 if failed else 0


def _verify_all(
    specs: list[DatasetSpec], settings: Settings, *, quick: bool
) -> list[VerificationResult]:
    return [
        verify_dataset(
            spec, DatasetPaths.for_dataset(settings.raw_dir, spec), check_hashes=not quick
        )
        for spec in specs
    ]


def _cmd_verify(specs: list[DatasetSpec], settings: Settings, *, quick: bool) -> int:
    results = _verify_all(specs, settings, quick=quick)
    _report(results)
    return 0 if all(result.ok for result in results) else 1


def _cmd_inventory(settings: Settings, *, quick: bool, write: bool) -> int:
    results = _verify_all(list(DATASETS.values()), settings, quick=quick)
    inventory = build_inventory(results, settings.project_root)
    _report(results)
    if write:
        settings.datasets_dir.mkdir(parents=True, exist_ok=True)
        json_path = settings.datasets_dir / "inventory.json"
        md_path = settings.datasets_dir / "INVENTORY.md"
        json_path.write_text(render_json(inventory), encoding="utf-8")
        md_path.write_text(render_markdown(inventory), encoding="utf-8")
        print(f"Wrote {json_path}")
        print(f"Wrote {md_path}")
    return 0 if inventory["all_ok"] else 1


def main(argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
    """CLI entry point. Returns the process exit code."""
    args = _build_parser().parse_args(argv)
    settings = settings or load_settings()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    # httpx logs every request at INFO, which drowns the progress output.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    try:
        if args.command == "list":
            return _cmd_list()
        if args.command == "inventory":
            return _cmd_inventory(settings, quick=args.quick, write=not args.no_write)
        specs = select_datasets(args.datasets, include_optional=args.include_optional)
        if args.command == "download":
            return _cmd_download(specs, settings, force=args.force)
        return _cmd_verify(specs, settings, quick=args.quick)
    except DatasetError as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("Interrupted. Re-run the same command to resume.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
