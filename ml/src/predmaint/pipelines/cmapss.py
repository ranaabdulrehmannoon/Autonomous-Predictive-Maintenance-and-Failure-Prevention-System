"""End-to-end C-MAPSS pipeline for one subset.

Produces two views of the same engines:

* **Tabular** (one row per engine cycle): condition-normalised sensors plus
  rolling mean, rolling standard deviation and trend features, for
  gradient-boosting and other row-based models.
* **Sequences** (sliding windows): condition-normalised sensors only, for
  recurrent models that learn temporal patterns themselves.

Leakage controls: the train/validation split is by engine and is made first;
the operating-condition encoder, sensor selection and scaler are fitted on the
training engines only; time-series features are causal and per engine.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from predmaint.config import Settings
from predmaint.data import schemas
from predmaint.data.loaders import get_cmapss_subset, load_cmapss, load_cmapss_rul
from predmaint.features import cmapss as features
from predmaint.features.sequences import SequenceSet, make_windows
from predmaint.pipelines import artifacts
from predmaint.pipelines.artifacts import PipelineResult
from predmaint.pipelines.config import CmapssConfig
from predmaint.preprocessing import quality
from predmaint.preprocessing.splits import split_units
from predmaint.preprocessing.transformers import (
    ConditionScaler,
    OperatingConditionEncoder,
    select_informative_columns,
)

logger = logging.getLogger(__name__)

DATASET = "nasa_cmapss"
SPLITS = ("train", "val", "test")
UNIT = schemas.CMAPSS_UNIT
CYCLE = schemas.CMAPSS_CYCLE
CONDITION = schemas.CMAPSS_CONDITION
IS_LAST = "is_last_cycle"
PREPROCESSOR_FILE = "preprocessor.joblib"
SEQUENCES_FILE = "sequences.npz"


@dataclass
class CmapssPreprocessor:
    """Fitted state needed to turn raw C-MAPSS rows into features."""

    encoder: OperatingConditionEncoder
    scaler: ConditionScaler
    sensors: list[str]
    dropped_sensors: dict[str, str]
    rolling_windows: tuple[int, ...]
    trend_window: int

    @property
    def n_conditions(self) -> int:
        return self.encoder.n_conditions

    @property
    def condition_columns(self) -> list[str]:
        """One-hot condition columns; none when there is a single condition."""
        n = self.n_conditions
        return [f"condition_{i}" for i in range(n)] if n > 1 else []

    @property
    def sequence_features(self) -> list[str]:
        return [*self.sensors, *self.condition_columns]

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Per-cycle features for raw rows ordered by engine and cycle.

        Returns the engine/cycle keys, the operating condition, the normalised
        sensors, optional condition indicators, and the rolling and trend
        features. Does not need or use any target.
        """
        condition = self.encoder.transform(frame)
        keyed = frame[[UNIT, CYCLE]].copy()
        keyed[CONDITION] = condition
        scaled = self.scaler.transform(frame.assign(**{CONDITION: condition}))
        base = pd.concat([keyed, scaled], axis=1)
        parts = [base]
        if self.n_conditions > 1:
            parts.append(features.condition_indicators(condition, self.n_conditions))
        parts.append(features.rolling_features(base, self.sensors, self.rolling_windows))
        parts.append(features.trend_features(base, self.sensors, self.trend_window))
        return pd.concat(parts, axis=1)


def fit_preprocessor(train: pd.DataFrame, config: CmapssConfig) -> CmapssPreprocessor:
    """Fit condition encoding, sensor selection and scaling on training engines."""
    encoder = OperatingConditionEncoder().fit(train)
    with_condition = train.assign(**{CONDITION: encoder.transform(train)})
    sensors, dropped = select_informative_columns(
        with_condition,
        schemas.CMAPSS_SENSOR_COLUMNS,
        condition=CONDITION,
        min_unique=config.min_unique,
    )
    scaler = ConditionScaler().fit(with_condition, sensors, condition=CONDITION)
    return CmapssPreprocessor(
        encoder, scaler, sensors, dropped, config.rolling_windows, config.trend_window
    )


def processed_parent(settings: Settings, subset: str) -> Path:
    return settings.processed_dir / DATASET / subset


def _engine_summary(frame: pd.DataFrame) -> dict[str, Any]:
    lengths = frame.groupby(UNIT)[CYCLE].max()
    return {
        "rows": len(frame),
        "engines": int(lengths.size),
        "cycles_per_engine": {
            "min": int(lengths.min()),
            "median": float(lengths.median()),
            "max": int(lengths.max()),
        },
    }


def _window_checks(
    name: str, windows: SequenceSet, frame: pd.DataFrame, window: int
) -> list[quality.CheckResult]:
    """Windows belong to the right engines and carry the right targets."""
    allowed = set(frame[UNIT].unique().tolist())
    stray = set(windows.unit.tolist()) - allowed
    lookup = frame.set_index([UNIT, CYCLE])[features.RUL_TARGET]
    expected = lookup.loc[list(zip(windows.unit.tolist(), windows.cycle.tolist(), strict=True))]
    aligned = bool(np.allclose(expected.to_numpy(), windows.y))
    return [
        quality.CheckResult(
            f"{name}.windows.engines",
            not stray,
            "every window belongs to an engine of this split"
            if not stray
            else f"windows from engines outside the split: {sorted(stray)[:5]}",
        ),
        quality.CheckResult(
            f"{name}.windows.target_alignment",
            aligned,
            "each window's target is the RUL at its last cycle"
            if aligned
            else "window targets do not match the RUL at the window's last cycle",
        ),
        quality.CheckResult(
            f"{name}.windows.shape",
            windows.x.shape[1] == window and bool(np.isfinite(windows.x).all()),
            f"{len(windows)} windows of {window} cycles x {windows.x.shape[2]} features, "
            "all finite",
        ),
    ]


def run(settings: Settings, config: CmapssConfig, *, force: bool = False) -> PipelineResult:
    """Build (or reuse) the processed dataset for one C-MAPSS subset.

    Raises:
        DataQualityError: A blocking quality check failed on the raw data or
            on the produced features.
    """
    spec = get_cmapss_subset(config.subset)
    raw_files = artifacts.raw_file_records(
        settings.raw_dir, DATASET, [spec.train_file, spec.test_file, spec.rul_file]
    )
    version = artifacts.compute_version(config, raw_files)
    parent = processed_parent(settings, config.subset)
    if artifacts.is_built(parent, version) and not force:
        logger.info("%s: version %s already built", config.subset, version)
        artifacts.mark_latest(parent, version)
        directory = parent / version
        return PipelineResult(version, directory, artifacts.load_metadata(directory), built=False)

    raw_train = load_cmapss(settings.raw_dir, config.subset, "train")
    raw_test = load_cmapss(settings.raw_dir, config.subset, "test")
    rul_at_end = load_cmapss_rul(settings.raw_dir, config.subset)
    report = quality.check_cmapss(raw_train, raw_test, rul_at_end, config.subset)
    report.raise_for_errors()

    # 1. Targets, from the complete run-to-failure trajectories.
    rul = {
        "train_full": features.run_to_failure_rul(raw_train),
        "test": features.truncated_rul(raw_test, rul_at_end),
    }

    # 2. Engine-level split, before anything is fitted.
    train_units, val_units = split_units(
        raw_train[UNIT].unique(), val_fraction=config.val_fraction, seed=config.seed
    )
    is_val = raw_train[UNIT].isin(val_units)
    raw_parts = {"train": raw_train[~is_val], "val": raw_train[is_val], "test": raw_test}
    rul_parts = {
        "train": rul["train_full"][~is_val],
        "val": rul["train_full"][is_val],
        "test": rul["test"],
    }

    # 3. Fit on training engines only; transform every part.
    preprocessor = fit_preprocessor(raw_parts["train"], config)
    tabular: dict[str, pd.DataFrame] = {}
    for name, part in raw_parts.items():
        frame = preprocessor.transform(part)
        frame[features.RUL] = rul_parts[name]
        frame[features.RUL_TARGET] = features.clip_rul(rul_parts[name], config.rul_clip)
        frame[IS_LAST] = frame[CYCLE] == frame.groupby(UNIT)[CYCLE].transform("max")
        tabular[name] = frame.reset_index(drop=True)

    key_columns = [UNIT, CYCLE, CONDITION]
    label_columns = [features.RUL, features.RUL_TARGET, IS_LAST]
    tabular_features = [c for c in tabular["train"].columns if c not in key_columns + label_columns]
    sequence_features = preprocessor.sequence_features

    # 4. Sliding windows. Train/validation: every window. Test: the last window
    #    of each engine, which is where the true RUL is known.
    sequences = {
        name: make_windows(
            tabular[name],
            sequence_features,
            features.RUL_TARGET,
            window=config.sequence_window,
            mode="last" if name == "test" else "all",
        )
        for name in SPLITS
    }

    # 5. Validate what was produced.
    output = quality.QualityReport(f"{DATASET}/{config.subset}/processed")
    output.add(
        quality.check_disjoint({"train": train_units, "val": val_units}, "engine_split_disjoint"),
        quality.CheckResult(
            "engine_split_complete",
            len(train_units) + len(val_units) == raw_train[UNIT].nunique(),
            f"{len(train_units)} training + {len(val_units)} validation engines "
            f"of {raw_train[UNIT].nunique()}",
        ),
        quality.check_schema_match(tabular["train"], tabular["test"]),
        quality.check_schema_match(tabular["train"], tabular["val"], "train_val_schema"),
        quality.check_no_forbidden_features(
            tabular_features, {*key_columns, *label_columns}, "target_leakage.tabular"
        ),
        quality.check_no_forbidden_features(
            sequence_features, {*key_columns, *label_columns}, "target_leakage.sequences"
        ),
    )
    last_test = tabular["test"].loc[tabular["test"][IS_LAST]].set_index(UNIT)[features.RUL]
    matches_file = bool((last_test.sort_index() == rul_at_end.sort_index()).all())
    output.add(
        quality.CheckResult(
            "test_rul_alignment",
            matches_file,
            "RUL at each test engine's last cycle equals the provided RUL file"
            if matches_file
            else "RUL at the last test cycle does not match the provided RUL file",
        )
    )
    for name in SPLITS:
        frame = tabular[name]
        output.add(*quality.check_feature_matrix(frame, tabular_features, f"{name}.features"))
        output.add(
            *quality.check_rul_target(frame, ends_at_zero=name != "test", name=f"{name}.rul")
        )
        output.add(quality.check_engine_cycle_order_within(frame, f"{name}.cycle_order"))
        output.add(*_window_checks(name, sequences[name], frame, config.sequence_window))
    output.raise_for_errors()

    with artifacts.ArtifactWriter(parent, version) as writer:
        for name, frame in tabular.items():
            frame.to_parquet(writer.directory / f"{name}.parquet", index=False)
        arrays: dict[str, Any] = {
            f"{name}_{key}": value
            for name, windows in sequences.items()
            for key, value in windows.arrays().items()
        }
        np.savez_compressed(writer.directory / SEQUENCES_FILE, **arrays)
        joblib.dump(preprocessor, writer.directory / PREPROCESSOR_FILE)
        writer.set_metadata(
            dataset=DATASET,
            subset=config.subset,
            data_origin="simulated",
            config=config.model_dump(mode="json"),
            raw_files=raw_files,
            key_columns=key_columns,
            target_column=features.RUL_TARGET,
            unclipped_target_column=features.RUL,
            operating_conditions=[list(c) for c in preprocessor.encoder.conditions_ or []],
            sensors_kept=preprocessor.sensors,
            sensors_dropped=preprocessor.dropped_sensors,
            tabular={
                "feature_columns": tabular_features,
                "n_features": len(tabular_features),
                **{name: _engine_summary(frame) for name, frame in tabular.items()},
            },
            sequences={
                "feature_columns": sequence_features,
                "window": config.sequence_window,
                "padding": "engines shorter than the window are left-padded by repeating "
                "their first cycle; `length` holds the real number of cycles",
                **{
                    name: {
                        "shape": list(windows.x.shape),
                        "padded_windows": int((windows.length < config.sequence_window).sum()),
                    }
                    for name, windows in sequences.items()
                },
            },
            splits={
                "method": "by engine (every cycle of an engine is in exactly one split)",
                "train_units": train_units.tolist(),
                "val_units": val_units.tolist(),
                "test": "the published test file; the last cycle of each engine is the "
                "evaluation point",
            },
            scaling="z-score per operating condition, fitted on training engines",
            quality={"raw": report.to_dict(), "processed": output.to_dict()},
        )
    directory = parent / version
    logger.info(
        "%s: built version %s (%d tabular features, %d sequence features)",
        config.subset,
        version,
        len(tabular_features),
        len(sequence_features),
    )
    return PipelineResult(version, directory, artifacts.load_metadata(directory), built=True)


@dataclass(frozen=True)
class ProcessedCmapss:
    """A processed C-MAPSS subset loaded from disk."""

    directory: Path
    metadata: dict[str, Any]
    frames: dict[str, pd.DataFrame]

    @property
    def tabular_features(self) -> list[str]:
        columns: list[str] = self.metadata["tabular"]["feature_columns"]
        return columns

    def features(self, split: str) -> pd.DataFrame:
        return self.frames[split][self.tabular_features]

    def target(self, split: str) -> pd.Series[float]:
        return self.frames[split][features.RUL_TARGET]

    def sequences(self, split: str) -> SequenceSet:
        with np.load(self.directory / SEQUENCES_FILE) as data:
            return SequenceSet(
                *(data[f"{split}_{key}"] for key in ("x", "y", "unit", "cycle", "length"))
            )

    def preprocessor(self) -> CmapssPreprocessor:
        loaded: CmapssPreprocessor = joblib.load(self.directory / PREPROCESSOR_FILE)
        return loaded


def load_processed(settings: Settings, subset: str, version: str | None = None) -> ProcessedCmapss:
    """Load a processed C-MAPSS subset (the latest version by default)."""
    directory = artifacts.resolve_directory(processed_parent(settings, subset), version)
    frames = {name: pd.read_parquet(directory / f"{name}.parquet") for name in SPLITS}
    return ProcessedCmapss(directory, artifacts.load_metadata(directory), frames)
