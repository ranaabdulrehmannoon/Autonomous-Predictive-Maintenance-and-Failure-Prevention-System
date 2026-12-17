"""End-to-end AI4I pipeline: raw CSV to model-ready train/validation/test sets."""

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
from predmaint.data.loaders import load_ai4i
from predmaint.features.ai4i import ENGINEERED_FEATURES, Ai4iPreprocessor
from predmaint.mlops import labels as supplementary
from predmaint.pipelines import artifacts
from predmaint.pipelines.artifacts import PipelineResult
from predmaint.pipelines.config import Ai4iConfig
from predmaint.preprocessing import quality
from predmaint.preprocessing.outliers import any_outlier_mask, outlier_summary
from predmaint.preprocessing.splits import stratified_three_way_split

logger = logging.getLogger(__name__)

DATASET = "ai4i"
SPLITS = ("train", "val", "test")
ID_COLUMN = "udi"
TARGET = schemas.AI4I_LABEL
MODE_LABEL_COLUMNS = tuple(f"label_{mode}" for mode in schemas.AI4I_MODE_LABELS)
PREPROCESSOR_FILE = "preprocessor.joblib"


def processed_parent(settings: Settings) -> Path:
    return settings.processed_dir / DATASET


def _class_balance(frame: pd.DataFrame) -> dict[str, Any]:
    positives = int(frame[TARGET].sum())
    return {
        "rows": len(frame),
        "failures": positives,
        "failure_rate": round(positives / len(frame), 5),
    }


def _cross_split_duplicates(
    raw: pd.DataFrame, parts: dict[str, pd.DataFrame]
) -> quality.CheckResult:
    """Rows in validation/test whose inputs also appear in training.

    Identical inputs in two splits let a model score by memorising. Reported as
    a warning with counts; the rows are kept because they are genuine,
    independently recorded observations.
    """
    inputs = [schemas.AI4I_TYPE, *schemas.AI4I_SENSORS]
    train_keys = set(map(tuple, parts["train"][inputs].astype("string").to_numpy().tolist()))
    counts = {
        name: sum(
            tuple(row) in train_keys
            for row in parts[name][inputs].astype("string").to_numpy().tolist()
        )
        for name in ("val", "test")
    }
    total = sum(counts.values())
    return quality.CheckResult(
        "cross_split_duplicate_inputs",
        total == 0,
        "no validation/test row repeats the inputs of a training row"
        if total == 0
        else f"rows repeating a training row's inputs: {counts}",
        quality.Severity.WARNING,
        counts,
    )


def run(
    settings: Settings, config: Ai4iConfig | None = None, *, force: bool = False
) -> PipelineResult:
    """Build (or reuse) the processed AI4I dataset for ``config``.

    Steps: load, quality checks, stratified split, feature engineering,
    selection and scaling fitted on the training split, validation of the
    result, and an atomic write with metadata.

    Raises:
        DataQualityError: A blocking quality check failed on the raw data or
            on the produced feature matrices.
    """
    config = config or Ai4iConfig()
    raw_files = artifacts.raw_file_records(settings.raw_dir, DATASET, [schemas.AI4I_FILENAME])
    if config.supplementary_snapshot:
        raw_files.append(
            supplementary.snapshot_file_record(settings, config.supplementary_snapshot)
        )
    version = artifacts.compute_version(config, raw_files)
    parent = processed_parent(settings)
    if artifacts.is_built(parent, version) and not force:
        logger.info("ai4i: version %s already built", version)
        artifacts.mark_latest(parent, version)
        directory = parent / version
        return PipelineResult(version, directory, artifacts.load_metadata(directory), built=False)

    raw = load_ai4i(settings.raw_dir)
    report = quality.check_ai4i(raw)
    report.raise_for_errors()

    # Stratify on failure x type so each part keeps both the failure rate and
    # the product mix (failure rates differ by type).
    strata = raw[TARGET].astype(str) + "_" + raw[schemas.AI4I_TYPE].astype(str)
    split = stratified_three_way_split(
        strata,
        val_fraction=config.val_fraction,
        test_fraction=config.test_fraction,
        seed=config.seed,
    )
    raw_parts = {name: raw.iloc[positions] for name, positions in split.as_dict().items()}

    supplementary_summary: dict[str, Any] | None = None
    if config.supplementary_snapshot:
        extra = supplementary.load_snapshot(settings, config.supplementary_snapshot)
        origins = extra["label_origin"].value_counts().to_dict()
        extra = extra.drop(columns=list(supplementary.PROVENANCE_COLUMNS))
        extra_report = quality.check_ai4i(extra)
        extra_report.raise_for_errors()
        extra_parts = _split_supplementary(extra, config)
        raw_parts = {
            name: pd.concat([raw_parts[name], extra_parts[name]], ignore_index=True)
            for name in SPLITS
        }
        raw = pd.concat([raw, extra], ignore_index=True)
        supplementary_summary = {
            "snapshot_id": config.supplementary_snapshot,
            "rows": len(extra),
            "failures": int(extra[TARGET].sum()),
            "label_origins": {str(k): int(v) for k, v in origins.items()},
            "split_rows": {name: len(part) for name, part in extra_parts.items()},
            "quality": extra_report.to_dict(),
        }

    preprocessor = Ai4iPreprocessor(
        include_type=config.include_type, correlation_threshold=config.correlation_threshold
    ).fit(raw_parts["train"])
    feature_columns = preprocessor.feature_names

    processed: dict[str, pd.DataFrame] = {}
    for name, part in raw_parts.items():
        labels = part[[ID_COLUMN, TARGET, *schemas.AI4I_MODE_LABELS]].rename(
            columns={mode: f"label_{mode}" for mode in schemas.AI4I_MODE_LABELS}
        )
        frame = pd.concat(
            [labels[[ID_COLUMN]], preprocessor.transform(part), labels.drop(columns=ID_COLUMN)],
            axis=1,
        )
        processed[name] = frame.reset_index(drop=True)

    output = quality.QualityReport("ai4i/processed")
    output.add(
        quality.check_no_forbidden_features(
            feature_columns, schemas.AI4I_LEAKAGE_COLUMNS | set(MODE_LABEL_COLUMNS)
        ),
        quality.check_disjoint({name: frame[ID_COLUMN] for name, frame in processed.items()}),
        quality.CheckResult(
            "split_covers_all_rows",
            sum(len(f) for f in processed.values()) == len(raw),
            f"{sum(len(f) for f in processed.values())} of {len(raw)} rows assigned to a split",
        ),
        quality.check_schema_match(processed["train"], processed["test"]),
        quality.check_schema_match(processed["train"], processed["val"], "train_val_schema"),
        _cross_split_duplicates(raw, raw_parts),
    )
    for name, frame in processed.items():
        output.add(*quality.check_feature_matrix(frame, feature_columns, f"{name}.features"))
        output.add(quality.check_allowed_values(frame, TARGET, (0, 1), f"{name}.target_binary"))
    output.raise_for_errors()

    outliers = outlier_summary(raw_parts["train"], schemas.AI4I_SENSORS, target=TARGET)
    flagged = any_outlier_mask(raw, schemas.AI4I_SENSORS)

    with artifacts.ArtifactWriter(parent, version) as writer:
        for name, frame in processed.items():
            frame.to_parquet(writer.directory / f"{name}.parquet", index=False)
        joblib.dump(preprocessor, writer.directory / PREPROCESSOR_FILE)
        writer.set_metadata(
            dataset=DATASET,
            data_origin="synthetic"
            if supplementary_summary is None
            else "synthetic + labelled production observations",
            supplementary=supplementary_summary,
            config=config.model_dump(mode="json"),
            raw_files=raw_files,
            id_column=ID_COLUMN,
            target_column=TARGET,
            auxiliary_label_columns=list(MODE_LABEL_COLUMNS),
            feature_columns=feature_columns,
            excluded_from_features=sorted(schemas.AI4I_LEAKAGE_COLUMNS),
            engineered_features=[
                {"name": d.name, "formula": d.formula, "rationale": d.rationale}
                for d in ENGINEERED_FEATURES
            ],
            dropped_features=preprocessor.dropped_features,
            scaling={
                "method": "standard (z-score), fitted on the training split",
                "parameters": preprocessor.scaling_parameters(),
            },
            splits={
                "method": "stratified on machine_failure x type",
                **{name: _class_balance(frame) for name, frame in processed.items()},
            },
            outliers={
                "policy": "analysed and kept; no rows are removed",
                "rows_flagged_any_sensor": int(flagged.sum()),
                "failure_rate_flagged": round(float(raw.loc[flagged, TARGET].mean()), 5),
                "failure_rate_not_flagged": round(float(raw.loc[~flagged, TARGET].mean()), 5),
                "per_sensor_training_split": outliers.round(5).to_dict(orient="index"),
            },
            quality={"raw": report.to_dict(), "processed": output.to_dict()},
        )
    directory = parent / version
    logger.info("ai4i: built version %s (%d features)", version, len(feature_columns))
    return PipelineResult(version, directory, artifacts.load_metadata(directory), built=True)


def _split_supplementary(frame: pd.DataFrame, config: Ai4iConfig) -> dict[str, pd.DataFrame]:
    """Split labelled production rows with the configured fractions, per class.

    Separate from the original rows' split so that adding observations never
    moves an original row between parts (the original test rows stay unseen
    by every model, which keeps candidate comparisons fair). Small groups are
    split by rounding; a group of one row goes to training.
    """
    rng = np.random.default_rng(config.seed)
    assignment = pd.Series("train", index=frame.index)
    for _, group in frame.groupby(TARGET, sort=True):
        order = rng.permutation(group.index.to_numpy())
        n_test = round(len(order) * config.test_fraction)
        n_val = round(len(order) * config.val_fraction)
        if len(order) - n_test - n_val < 1:
            n_test, n_val = min(n_test, len(order) - 1), 0
        assignment.loc[order[:n_test]] = "test"
        assignment.loc[order[n_test : n_test + n_val]] = "val"
    return {name: frame.loc[assignment == name] for name in SPLITS}


@dataclass(frozen=True)
class ProcessedAi4i:
    """A processed AI4I dataset loaded from disk."""

    directory: Path
    metadata: dict[str, Any]
    frames: dict[str, pd.DataFrame]

    @property
    def feature_columns(self) -> list[str]:
        columns: list[str] = self.metadata["feature_columns"]
        return columns

    def features(self, split: str) -> pd.DataFrame:
        """Model inputs of ``split``: exactly the feature columns, nothing else."""
        return self.frames[split][self.feature_columns]

    def target(self, split: str) -> pd.Series[int]:
        return self.frames[split][TARGET]

    def preprocessor(self) -> Ai4iPreprocessor:
        loaded: Ai4iPreprocessor = joblib.load(self.directory / PREPROCESSOR_FILE)
        return loaded


def load_processed(settings: Settings, version: str | None = None) -> ProcessedAi4i:
    """Load a processed AI4I dataset (the latest version by default)."""
    directory = artifacts.resolve_directory(processed_parent(settings), version)
    frames = {name: pd.read_parquet(directory / f"{name}.parquet") for name in SPLITS}
    return ProcessedAi4i(directory, artifacts.load_metadata(directory), frames)
