"""Command-line interface for model training, evaluation, and registry inspection.

Usage:
    uv run predmaint-train ai4i [--force]
    uv run predmaint-train cmapss [--subset FD001 ...] [--epochs 25] [--device auto] [--force]
    uv run predmaint-train all [--force]
    uv run predmaint-train status
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from predmaint.config import get_settings
from predmaint.data import schemas
from predmaint.models.lstm import LstmConfig, resolve_torch_device
from predmaint.models.registry import list_registered_models, load_verified_entry
from predmaint.pipelines.training import train_ai4i_pipeline, train_cmapss_pipeline


def _parse_subsets(values: Sequence[str] | None) -> list[str]:
    if not values:
        return list(schemas.CMAPSS_SUBSET_NAMES)
    return [v.upper() for v in values]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="predmaint-train",
        description=(
            "Train, evaluate, explain, and register Predictive Maintenance ML models "
            "(AI4I classification & anomaly detection; NASA C-MAPSS RUL regression & LSTM)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ai4i_cmd = sub.add_parser(
        "ai4i",
        help="Train & compare AI4I failure classifiers (LR, RF, XGBoost) and Isolation Forest.",
    )
    ai4i_cmd.add_argument(
        "--force",
        action="store_true",
        help="Rebuild and overwrite even if the model version is already registered.",
    )

    cmapss_cmd = sub.add_parser(
        "cmapss",
        help="Train & compare NASA C-MAPSS RUL models (RF, XGBoost, PyTorch LSTM).",
    )
    cmapss_cmd.add_argument(
        "--subset",
        action="append",
        choices=list(schemas.CMAPSS_SUBSET_NAMES),
        help="C-MAPSS subset(s) to train (repeatable; defaults to all FD001-FD004).",
    )
    cmapss_cmd.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Maximum LSTM training epochs (default: 25, with early stopping).",
    )
    cmapss_cmd.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Mini-batch size for PyTorch LSTM training (default: 128).",
    )
    cmapss_cmd.add_argument(
        "--hidden-size",
        type=int,
        default=64,
        help="LSTM hidden state size (default: 64).",
    )
    cmapss_cmd.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="PyTorch compute device preference (default: auto).",
    )
    cmapss_cmd.add_argument(
        "--max-engines",
        type=int,
        default=None,
        help="Optional cap on training engine count for fast exploratory runs.",
    )
    cmapss_cmd.add_argument(
        "--force",
        action="store_true",
        help="Rebuild and overwrite even if the model version is already registered.",
    )

    all_cmd = sub.add_parser(
        "all",
        help="Train AI4I and all selected C-MAPSS subsets end-to-end.",
    )
    all_cmd.add_argument(
        "--subset",
        action="append",
        choices=list(schemas.CMAPSS_SUBSET_NAMES),
        help="C-MAPSS subset(s) to train (defaults to all FD001-FD004).",
    )
    all_cmd.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Maximum LSTM training epochs (default: 25).",
    )
    all_cmd.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="PyTorch compute device preference (default: auto).",
    )
    all_cmd.add_argument(
        "--force",
        action="store_true",
        help="Force retraining of all tasks.",
    )

    sub.add_parser(
        "status",
        help="Verify SHA-256 integrity and print metrics of all registered model bundles.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "status":
        device, msg = resolve_torch_device("auto")
        print(f"Hardware probe: {msg} (active device={device})")
        entries = list_registered_models(settings.registry_dir)
        if not entries:
            print(f"No models registered yet in {settings.registry_dir}")
            return 0
        print(f"Registered models in {settings.registry_dir} ({len(entries)} bundles):")
        for item in entries:
            task = str(item["task"])
            ver = str(item["version"])
            verified = load_verified_entry(settings.registry_dir, task, ver)
            meta = verified.metadata
            if task == "ai4i":
                tm = meta["test_metrics"]
                print(
                    f"  [OK] {task}@{ver} -> winner={meta['selected_model']} | "
                    f"Test PR-AUC={tm['pr_auc']:.4f}, ROC-AUC={tm['roc_auc']:.4f}, "
                    f"F1={tm['f1']:.4f}, Recall={tm['recall']:.4f}, "
                    f"Precision={tm['precision']:.4f}"
                )
            else:
                tm = meta["test_metrics"]
                print(
                    f"  [OK] {task}@{ver} -> winner={meta['selected_model']} | "
                    f"Test RMSE={tm['rmse']:.2f} cycles, MAE={tm['mae']:.2f} cycles, "
                    f"R2={tm['r2']:.3f} (LSTM device={meta.get('lstm_device_used')})"
                )
        return 0

    if args.command in {"ai4i", "all"}:
        entry = train_ai4i_pipeline(settings, force=bool(args.force), verbose=True)
        print(
            f"[DONE] Registered AI4I bundle: {entry.directory} (version={entry.version})\n",
            flush=True,
        )

    if args.command in {"cmapss", "all"}:
        subsets = _parse_subsets(getattr(args, "subset", None))
        lstm_cfg = LstmConfig(
            hidden_size=getattr(args, "hidden_size", 64),
            batch_size=getattr(args, "batch_size", 128),
            epochs=int(args.epochs),
            device=str(args.device),  # type: ignore[arg-type]
        )
        max_engines = getattr(args, "max_engines", None)
        for subset in subsets:
            entry = train_cmapss_pipeline(
                settings,
                subset,
                lstm_config=lstm_cfg,
                max_train_engines=max_engines,
                force=bool(args.force),
                verbose=True,
            )
            print(
                f"[DONE] Registered C-MAPSS {subset} bundle: {entry.directory} "
                f"(version={entry.version})\n",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
