"""``predmaint-pipeline``: build processed datasets and EDA reports.

Exit codes: 0 success, 1 a pipeline or check failed, 2 invalid usage.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from predmaint.config import Settings, load_settings
from predmaint.data import schemas
from predmaint.data.errors import DatasetError
from predmaint.pipelines import ai4i, artifacts, cmapss
from predmaint.pipelines.config import Ai4iConfig, CmapssConfig

logger = logging.getLogger("predmaint.pipelines")

DATASETS = ("ai4i", "cmapss")


def _rul_clip(value: str) -> int | None:
    return None if value.lower() in {"none", "off", "0"} else int(value)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="predmaint-pipeline",
        description="Run exploratory analysis and build model-ready datasets.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_target(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "dataset", nargs="?", default="all", choices=(*DATASETS, "all"), help="default: all"
        )

    eda = sub.add_parser("eda", help="write EDA figures and summaries")
    add_target(eda)
    eda.add_argument("--output", type=Path, help="report directory (default: reports/eda)")

    prepare = sub.add_parser("prepare", help="build processed datasets (idempotent)")
    add_target(prepare)
    prepare.add_argument(
        "--subset",
        action="append",
        choices=schemas.CMAPSS_SUBSET_NAMES,
        help="C-MAPSS subset; repeat for several (default: all four)",
    )
    prepare.add_argument("--seed", type=int, default=42, help="random seed of the splits")
    prepare.add_argument(
        "--rul-clip", type=_rul_clip, default=125, help="RUL cap in cycles, or 'none' (default 125)"
    )
    prepare.add_argument("--window", type=int, default=30, help="sequence window in cycles")
    prepare.add_argument("--force", action="store_true", help="rebuild even if already built")

    sub.add_parser("status", help="list the processed datasets on disk")
    return parser


def _cmd_eda(settings: Settings, dataset: str, output: Path | None) -> int:
    # Imported here so that building datasets never needs a plotting backend.
    from predmaint.eda import ai4i as eda_ai4i
    from predmaint.eda import cmapss as eda_cmapss

    root = output or settings.project_root / "reports" / "eda"
    runners = {"ai4i": eda_ai4i.run, "cmapss": eda_cmapss.run}
    for name in DATASETS if dataset == "all" else (dataset,):
        started = time.perf_counter()
        summary = runners[name](settings.raw_dir, root / name)
        print(
            f"{name}: {len(summary['figures'])} figures + summary written to "
            f"{root / name} ({time.perf_counter() - started:.1f}s)"
        )
    return 0


def _describe(name: str, result: artifacts.PipelineResult) -> None:
    meta: dict[str, Any] = result.metadata
    state = "built" if result.built else "already built"
    print(f"{name}: {state}, version {result.version}")
    print(f"    location: {result.directory}")
    if "tabular" in meta:
        tab, seq = meta["tabular"], meta["sequences"]
        print(
            f"    engines: train {tab['train']['engines']}, val {tab['val']['engines']}, "
            f"test {tab['test']['engines']}"
        )
        print(
            f"    tabular: {tab['n_features']} features; rows train {tab['train']['rows']:,}, "
            f"val {tab['val']['rows']:,}, test {tab['test']['rows']:,}"
        )
        print(
            f"    sequences (windows, cycles, features): train {tuple(seq['train']['shape'])}, "
            f"val {tuple(seq['val']['shape'])}, test {tuple(seq['test']['shape'])}"
        )
    else:
        splits = meta["splits"]
        print(f"    features: {len(meta['feature_columns'])}")
        for part in ("train", "val", "test"):
            s = splits[part]
            print(
                f"    {part}: {s['rows']:,} rows, {s['failures']} failures "
                f"({s['failure_rate']:.2%})"
            )
    checks = meta["quality"]["processed"]
    raw = meta["quality"]["raw"]
    print(
        f"    checks: raw {raw['checks_run']} run / {raw['errors']} errors / "
        f"{raw['warnings']} warnings; processed {checks['checks_run']} run / "
        f"{checks['errors']} errors / {checks['warnings']} warnings"
    )


def _cmd_prepare(settings: Settings, args: argparse.Namespace) -> int:
    selected = DATASETS if args.dataset == "all" else (args.dataset,)
    if "ai4i" in selected:
        _describe("ai4i", ai4i.run(settings, Ai4iConfig(seed=args.seed), force=args.force))
    if "cmapss" in selected:
        for subset in args.subset or schemas.CMAPSS_SUBSET_NAMES:
            config = CmapssConfig(
                subset=subset, seed=args.seed, rul_clip=args.rul_clip, sequence_window=args.window
            )
            _describe(f"cmapss/{subset}", cmapss.run(settings, config, force=args.force))
    return 0


def _cmd_status(settings: Settings) -> int:
    parents = [ai4i.processed_parent(settings)] + [
        cmapss.processed_parent(settings, subset) for subset in schemas.CMAPSS_SUBSET_NAMES
    ]
    found = False
    for parent in parents:
        if not parent.is_dir():
            continue
        latest_file = parent / artifacts.LATEST_FILE
        latest = latest_file.read_text(encoding="utf-8").strip() if latest_file.is_file() else None
        for directory in sorted(p for p in parent.iterdir() if artifacts.is_built(parent, p.name)):
            found = True
            meta = artifacts.load_metadata(directory)
            problems = artifacts.verify_files(directory)
            marker = " (latest)" if directory.name == latest else ""
            state = "ok" if not problems else "CORRUPT: " + "; ".join(problems)
            label = parent.relative_to(settings.processed_dir).as_posix()
            print(f"{label}  {directory.name}{marker}  created {meta['created_at']}  {state}")
    if not found:
        print("No processed datasets. Run `predmaint-pipeline prepare`.")
    return 0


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
    try:
        if args.command == "eda":
            return _cmd_eda(settings, args.dataset, args.output)
        if args.command == "prepare":
            return _cmd_prepare(settings, args)
        return _cmd_status(settings)
    except DatasetError as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
