"""End-to-end pipelines on small synthetic raw data: outputs, leakage, reproducibility."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predmaint.config import Settings
from predmaint.data import schemas
from predmaint.data.loaders import load_ai4i, load_cmapss, load_cmapss_rul
from predmaint.features import cmapss as cf
from predmaint.features.ai4i import engineer_features
from predmaint.pipelines import ai4i, artifacts, cmapss
from predmaint.pipelines import cli as pipeline_cli
from predmaint.pipelines.artifacts import ProcessedDatasetError
from predmaint.pipelines.config import Ai4iConfig, CmapssConfig
from predmaint.preprocessing.quality import DataQualityError

from . import fake_raw

UNIT, CYCLE = schemas.CMAPSS_UNIT, schemas.CMAPSS_CYCLE
WINDOW = 10


def small_config(subset: str = "FD001", **overrides: object) -> CmapssConfig:
    options: dict[str, object] = {
        "subset": subset,
        "sequence_window": WINDOW,
        "rolling_windows": (3, 6),
        "trend_window": 6,
        "val_fraction": 0.25,
        "rul_clip": 40,
    }
    options.update(overrides)
    return CmapssConfig(**options)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def raw_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("template") / "datasets" / "raw"
    fake_raw.write_ai4i(root)
    fake_raw.write_cmapss(root, subsets=schemas.CMAPSS_SUBSET_NAMES)
    return root.parent.parent


@pytest.fixture
def settings(raw_template: Path, tmp_path: Path) -> Settings:
    """A private copy of the synthetic raw data, so tests may modify it."""
    shutil.copytree(raw_template / "datasets", tmp_path / "datasets")
    return Settings(project_root=tmp_path)


@pytest.fixture(scope="module")
def built(raw_template: Path, tmp_path_factory: pytest.TempPathFactory) -> Settings:
    """Read-only settings with both pipelines already run (shared by many tests)."""
    root = tmp_path_factory.mktemp("built")
    shutil.copytree(raw_template / "datasets", root / "datasets")
    shared = Settings(project_root=root)
    ai4i.run(shared)
    for subset in ("FD001", "FD002"):
        cmapss.run(shared, small_config(subset))
    return shared


def rewrite_cmapss(settings: Settings, subset: str, split: str, frame: pd.DataFrame) -> None:
    """Overwrite a raw C-MAPSS file and refresh the manifest (a new raw version)."""
    path = settings.raw_dir / "nasa_cmapss" / "extracted" / f"{split}_{subset}.txt"
    frame.to_csv(path, sep=" ", header=False, index=False, float_format="%.4f")
    fake_raw.write_manifest(settings.raw_dir / "nasa_cmapss", "nasa_cmapss")


# --- AI4I ------------------------------------------------------------------------


def test_ai4i_pipeline_writes_model_ready_splits(built: Settings) -> None:
    data = ai4i.load_processed(built)
    raw = load_ai4i(built.raw_dir)

    assert set(data.frames) == {"train", "val", "test"}
    assert sum(len(f) for f in data.frames.values()) == len(raw)
    for name in ("train", "val", "test"):
        features = data.features(name)
        assert list(features.columns) == data.feature_columns
        assert np.isfinite(features.to_numpy()).all()
        assert set(data.target(name).unique()) <= {0, 1}
    assert data.metadata["data_origin"] == "synthetic"


def test_ai4i_splits_are_disjoint_complete_and_stratified(built: Settings) -> None:
    data = ai4i.load_processed(built)
    raw = load_ai4i(built.raw_dir)
    ids = {name: set(frame["udi"]) for name, frame in data.frames.items()}

    assert ids["train"] & ids["val"] == set()
    assert ids["train"] & ids["test"] == set()
    assert ids["val"] & ids["test"] == set()
    assert ids["train"] | ids["val"] | ids["test"] == set(raw["udi"])
    overall = raw["machine_failure"].mean()
    for name in ("train", "val", "test"):
        assert data.target(name).mean() == pytest.approx(overall, abs=0.02)
    assert len(data.frames["val"]) == pytest.approx(0.15 * len(raw), abs=2)
    assert len(data.frames["test"]) == pytest.approx(0.15 * len(raw), abs=2)


def test_ai4i_features_exclude_targets_labels_and_identifiers(built: Settings) -> None:
    data = ai4i.load_processed(built)
    features = set(data.feature_columns)

    assert features & schemas.AI4I_LEAKAGE_COLUMNS == set()
    assert not any(column.startswith("label_") for column in features)
    assert "type" not in features and "product_id" not in features
    # The labels are still stored, clearly separated, for later tasks.
    assert set(ai4i.MODE_LABEL_COLUMNS) <= set(data.frames["train"].columns)
    checks = {c["name"]: c["passed"] for c in data.metadata["quality"]["processed"]["checks"]}
    assert checks["target_leakage"] is True
    assert checks["split_disjoint"] is True


def test_ai4i_scaling_is_fitted_on_the_training_split_only(built: Settings) -> None:
    data = ai4i.load_processed(built)
    raw = load_ai4i(built.raw_dir).set_index("udi")
    numeric = data.preprocessor().numeric_features

    train = data.features("train")[numeric]
    assert train.mean().abs().max() < 1e-9
    assert train.std(ddof=0).sub(1).abs().max() < 1e-9
    # Validation and test are scaled with the training statistics, so they are
    # close to, but not exactly, zero-mean.
    assert data.features("test")[numeric].mean().abs().max() > 1e-6

    train_rows = raw.loc[data.frames["train"]["udi"]]
    stored = data.metadata["scaling"]["parameters"]["torque_nm"]
    assert stored["mean"] == pytest.approx(train_rows["torque_nm"].mean())
    assert stored["mean"] != pytest.approx(raw["torque_nm"].mean(), abs=1e-9)


def test_ai4i_stored_features_match_a_recomputation_from_raw(built: Settings) -> None:
    data = ai4i.load_processed(built)
    raw = load_ai4i(built.raw_dir).set_index("udi", drop=False)
    test = data.frames["test"]
    recomputed = data.preprocessor().transform(raw.loc[test["udi"]])

    np.testing.assert_allclose(test[data.feature_columns].to_numpy(), recomputed.to_numpy())
    # And the labels travelled with the right rows.
    assert test["machine_failure"].tolist() == raw.loc[test["udi"], "machine_failure"].tolist()
    unscaled = engineer_features(raw.loc[test["udi"]])
    assert unscaled["torque_nm"].tolist() == raw.loc[test["udi"], "torque_nm"].tolist()


def test_ai4i_pipeline_is_reproducible_and_idempotent(settings: Settings) -> None:
    first = ai4i.run(settings)
    second = ai4i.run(settings)

    assert first.built and not second.built
    assert first.version == second.version
    rebuilt = ai4i.run(settings, force=True)
    assert rebuilt.built
    assert rebuilt.version == first.version
    for name in ("train.parquet", "val.parquet", "test.parquet"):
        assert rebuilt.metadata["files"][name]["sha256"] == first.metadata["files"][name]["sha256"]


def test_ai4i_version_changes_with_config_and_with_raw_data(settings: Settings) -> None:
    base = ai4i.run(settings)
    other_seed = ai4i.run(settings, Ai4iConfig(seed=7))

    assert other_seed.version != base.version
    assert base.directory.is_dir() and other_seed.directory.is_dir()  # both kept
    assert set(ai4i.load_processed(settings).frames["test"]["udi"]) != set(
        ai4i.load_processed(settings, base.version).frames["test"]["udi"]
    )

    fake_raw.write_ai4i(settings.raw_dir, seed=99)
    assert ai4i.run(settings).version not in {base.version, other_seed.version}


def test_ai4i_pipeline_stops_on_bad_raw_data_and_leaves_nothing(settings: Settings) -> None:
    path = settings.raw_dir / "ai4i" / "extracted" / schemas.AI4I_FILENAME
    text = path.read_text(encoding="utf-8-sig").splitlines()
    fields = text[5].split(",")
    fields[6] = ""  # blank torque
    text[5] = ",".join(fields)
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    fake_raw.write_manifest(settings.raw_dir / "ai4i", "ai4i")

    with pytest.raises(DataQualityError, match="missing_values"):
        ai4i.run(settings)

    parent = ai4i.processed_parent(settings)
    assert not parent.exists() or list(parent.iterdir()) == []


def test_pipelines_need_downloaded_data(tmp_path: Path) -> None:
    empty = Settings(project_root=tmp_path)

    with pytest.raises(ProcessedDatasetError, match="predmaint-data download ai4i"):
        ai4i.run(empty)
    with pytest.raises(ProcessedDatasetError, match="predmaint-pipeline prepare"):
        ai4i.load_processed(empty)


def test_tampered_processed_files_are_detected(settings: Settings) -> None:
    result = ai4i.run(settings)
    assert artifacts.verify_files(result.directory) == []

    (result.directory / "test.parquet").write_bytes(b"corrupted")

    assert artifacts.verify_files(result.directory) == ["checksum mismatch: test.parquet"]


# --- C-MAPSS ---------------------------------------------------------------------


def test_cmapss_rul_targets_match_manual_calculation(built: Settings) -> None:
    data = cmapss.load_processed(built, "FD001")
    raw_train = load_cmapss(built.raw_dir, "FD001", "train")
    raw_test = load_cmapss(built.raw_dir, "FD001", "test")
    rul_file = load_cmapss_rul(built.raw_dir, "FD001")

    train = pd.concat([data.frames["train"], data.frames["val"]])
    life = raw_train.groupby(UNIT)[CYCLE].max()
    assert (train["rul"] == train[UNIT].map(life) - train[CYCLE]).all()
    assert (train.loc[train["is_last_cycle"], "rul"] == 0).all()

    test = data.frames["test"]
    seen = raw_test.groupby(UNIT)[CYCLE].max()
    assert (test["rul"] == test[UNIT].map(rul_file) + test[UNIT].map(seen) - test[CYCLE]).all()
    last = test[test["is_last_cycle"]].set_index(UNIT)["rul"]
    assert last.to_dict() == rul_file.to_dict()
    # Clipped target.
    for frame in data.frames.values():
        assert (frame[cf.RUL_TARGET] == frame["rul"].clip(upper=40)).all()
        assert frame[cf.RUL_TARGET].max() <= 40


def test_cmapss_split_is_by_engine(built: Settings) -> None:
    data = cmapss.load_processed(built, "FD001")
    raw_train = load_cmapss(built.raw_dir, "FD001", "train")
    train_units = set(data.frames["train"][UNIT])
    val_units = set(data.frames["val"][UNIT])

    assert train_units & val_units == set()
    assert train_units | val_units == set(raw_train[UNIT])
    assert len(val_units) == 3  # 25% of 12 engines
    assert sorted(train_units) == data.metadata["splits"]["train_units"]
    assert sorted(val_units) == data.metadata["splits"]["val_units"]
    # Every engine is complete in its split: no cycles were lost or shared.
    full = raw_train.groupby(UNIT).size()
    for frame in (data.frames["train"], data.frames["val"]):
        assert (frame.groupby(UNIT).size() == full.loc[frame[UNIT].unique()]).all()


def test_cmapss_windows_never_mix_engines_or_splits(built: Settings) -> None:
    data = cmapss.load_processed(built, "FD001")
    train, val = data.sequences("train"), data.sequences("val")

    assert set(train.unit) == set(data.frames["train"][UNIT])
    assert set(val.unit) == set(data.frames["val"][UNIT])
    assert set(train.unit) & set(val.unit) == set()
    # No validation window equals a training window (which random window
    # splitting would cause through near-duplicate overlapping windows).
    train_keys = {window.tobytes() for window in train.x}
    assert not any(window.tobytes() in train_keys for window in val.x)


def test_cmapss_windows_align_with_the_tabular_rows(built: Settings) -> None:
    data = cmapss.load_processed(built, "FD001")
    columns = data.metadata["sequences"]["feature_columns"]

    for name in ("train", "val", "test"):
        frame = data.frames[name].set_index([UNIT, CYCLE])
        windows = data.sequences(name)
        assert windows.x.shape[1:] == (WINDOW, len(columns))
        for i in np.linspace(0, len(windows) - 1, 25).astype(int):
            unit, last, length = int(windows.unit[i]), int(windows.cycle[i]), int(windows.length[i])
            rows = frame.loc[[(unit, c) for c in range(last - length + 1, last + 1)], columns]
            np.testing.assert_allclose(windows.x[i, WINDOW - length :], rows.to_numpy(), rtol=1e-5)
            assert windows.y[i] == pytest.approx(frame.loc[(unit, last), cf.RUL_TARGET])


def test_cmapss_test_windows_are_the_last_cycle_of_every_engine(built: Settings) -> None:
    data = cmapss.load_processed(built, "FD001")
    test = data.sequences("test")
    rul_file = load_cmapss_rul(built.raw_dir, "FD001")
    last = data.frames["test"].groupby(UNIT)[CYCLE].max()

    assert test.unit.tolist() == sorted(rul_file.index)
    assert test.cycle.tolist() == last.tolist()
    assert test.y.tolist() == rul_file.clip(upper=40).astype(float).tolist()
    # Engine 1 has only 6 cycles: padded on the left with its first cycle.
    assert test.length[0] == 6
    assert data.metadata["sequences"]["test"]["padded_windows"] == 1
    np.testing.assert_array_equal(
        test.x[0, : WINDOW - 6], np.repeat(test.x[0, WINDOW - 6][None], 4, 0)
    )


def test_cmapss_drops_uninformative_sensors_and_documents_why(built: Settings) -> None:
    data = cmapss.load_processed(built, "FD001")
    dropped = {f"sensor_{n}" for n in fake_raw.CONSTANT_SENSORS}

    assert set(data.metadata["sensors_dropped"]) == dropped
    assert set(data.metadata["sensors_kept"]) == set(schemas.CMAPSS_SENSOR_COLUMNS) - dropped
    prefixes = tuple(f"{sensor}_" for sensor in dropped)
    assert not any(
        column in dropped or column.startswith(prefixes) for column in data.tabular_features
    )
    # 15 sensors x (value + 2 means + 2 stds + 1 slope).
    assert len(data.tabular_features) == 15 * 6
    assert not {UNIT, CYCLE, "rul", cf.RUL_TARGET, "is_last_cycle"} & set(data.tabular_features)


def test_cmapss_multi_condition_subset_is_normalised_per_condition(built: Settings) -> None:
    data = cmapss.load_processed(built, "FD002")
    train = data.frames["train"]
    sensors = data.metadata["sensors_kept"]

    assert len(data.metadata["operating_conditions"]) == 6
    assert [c for c in data.tabular_features if c.startswith("condition_")] == [
        f"condition_{i}" for i in range(6)
    ]
    assert (train[[f"condition_{i}" for i in range(6)]].sum(axis=1) == 1).all()
    by_condition = train.groupby(schemas.CMAPSS_CONDITION)[sensors]
    assert by_condition.mean().abs().to_numpy().max() < 1e-9
    assert np.abs(by_condition.std(ddof=0).to_numpy() - 1).max() < 1e-9
    assert data.metadata["sequences"]["feature_columns"] == [
        *sensors,
        *(f"condition_{i}" for i in range(6)),
    ]
    # Single-condition subsets carry no condition columns.
    single = cmapss.load_processed(built, "FD001")
    assert not any(c.startswith("condition_") for c in single.tabular_features)


def test_cmapss_training_features_ignore_validation_and_test_data(settings: Settings) -> None:
    """Corrupting held-out engines must not change any training feature."""
    config = small_config()
    baseline = cmapss.run(settings, config)
    before = cmapss.load_processed(settings, "FD001").frames["train"]
    val_units = baseline.metadata["splits"]["val_units"]

    sensors = list(schemas.CMAPSS_SENSOR_COLUMNS)
    raw_train = load_cmapss(settings.raw_dir, "FD001", "train")
    raw_train.loc[raw_train[UNIT].isin(val_units), sensors] *= 5.0
    rewrite_cmapss(settings, "FD001", "train", raw_train)
    raw_test = load_cmapss(settings.raw_dir, "FD001", "test")
    raw_test[sensors] *= 5.0
    rewrite_cmapss(settings, "FD001", "test", raw_test)

    changed = cmapss.run(settings, config)
    after = cmapss.load_processed(settings, "FD001")

    assert changed.version != baseline.version  # different raw data, different version
    assert changed.metadata["splits"]["val_units"] == val_units
    pd.testing.assert_frame_equal(before, after.frames["train"])
    assert not after.frames["val"][after.tabular_features].equals(
        cmapss.load_processed(settings, "FD001", baseline.version).frames["val"][
            after.tabular_features
        ]
    )


def test_cmapss_preprocessor_reproduces_stored_features_without_targets(built: Settings) -> None:
    data = cmapss.load_processed(built, "FD001")
    raw_test = load_cmapss(built.raw_dir, "FD001", "test")
    recomputed = data.preprocessor().transform(raw_test).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        recomputed[data.tabular_features], data.frames["test"][data.tabular_features]
    )
    assert "rul" not in recomputed.columns


def test_cmapss_pipeline_is_idempotent_and_versioned(settings: Settings) -> None:
    config = small_config()
    first = cmapss.run(settings, config)
    second = cmapss.run(settings, config)
    unclipped = cmapss.run(settings, small_config(rul_clip=None))

    assert first.built and not second.built
    assert unclipped.version != first.version
    frame = cmapss.load_processed(settings, "FD001", unclipped.version).frames["train"]
    assert (frame[cf.RUL_TARGET] == frame["rul"]).all()
    assert frame[cf.RUL_TARGET].max() > 40
    rebuilt = cmapss.run(settings, config, force=True)
    for name in ("train.parquet", "sequences.npz"):
        assert rebuilt.metadata["files"][name]["sha256"] == first.metadata["files"][name]["sha256"]


def test_cmapss_pipeline_rejects_misordered_raw_data(settings: Settings) -> None:
    raw_train = load_cmapss(settings.raw_dir, "FD001", "train")
    rewrite_cmapss(settings, "FD001", "train", raw_train.drop(index=7))

    with pytest.raises(DataQualityError, match="engine_cycle_order"):
        cmapss.run(settings, small_config())


def test_cmapss_pipeline_rejects_a_rul_file_of_the_wrong_length(settings: Settings) -> None:
    path = settings.raw_dir / "nasa_cmapss" / "extracted" / "RUL_FD001.txt"
    path.write_text(
        "\n".join(path.read_text(encoding="ascii").split()[:-1]) + "\n", encoding="ascii"
    )
    fake_raw.write_manifest(settings.raw_dir / "nasa_cmapss", "nasa_cmapss")

    with pytest.raises(DataQualityError, match="rul_file"):
        cmapss.run(settings, small_config())


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown subset"):
        CmapssConfig(subset="FD009")
    with pytest.raises(ValueError, match="rolling windows"):
        CmapssConfig(subset="FD001", rolling_windows=(1, 5))
    with pytest.raises(ValueError):
        CmapssConfig(subset="FD001", rul_clip=0)
    with pytest.raises(ValueError):
        Ai4iConfig(val_fraction=1.2)
    with pytest.raises(ValueError):
        Ai4iConfig(unknown_option=True)  # type: ignore[call-arg]


# --- Metadata and CLI ------------------------------------------------------------


def test_metadata_records_provenance_and_file_checksums(built: Settings) -> None:
    directory = artifacts.resolve_directory(cmapss.processed_parent(built, "FD001"))
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))

    assert metadata["version"] == directory.name
    assert metadata["config"]["subset"] == "FD001"
    assert metadata["config"]["seed"] == 42
    assert [f["path"] for f in metadata["raw_files"]] == [
        "train_FD001.txt",
        "test_FD001.txt",
        "RUL_FD001.txt",
    ]
    assert all(len(f["sha256"]) == 64 for f in metadata["raw_files"])
    assert {"python", "numpy", "pandas", "scikit-learn"} <= set(metadata["environment"])
    assert set(metadata["files"]) == {
        "train.parquet",
        "val.parquet",
        "test.parquet",
        "sequences.npz",
        "preprocessor.joblib",
    }
    assert metadata["quality"]["processed"]["errors"] == 0
    assert artifacts.verify_files(directory) == []


def test_cli_prepare_status_and_eda(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    arguments = ["prepare", "--subset", "FD001", "--window", "10", "--rul-clip", "none"]
    assert pipeline_cli.main(arguments, settings=settings) == 0
    out = capsys.readouterr().out
    assert "ai4i: built, version" in out
    assert "cmapss/FD001: built, version" in out
    assert "checks: raw" in out

    assert pipeline_cli.main(arguments, settings=settings) == 0
    assert "ai4i: already built" in capsys.readouterr().out

    assert pipeline_cli.main(["status"], settings=settings) == 0
    status = capsys.readouterr().out
    assert "ai4i" in status and "nasa_cmapss/FD001" in status and "(latest)" in status
    assert "CORRUPT" not in status

    reports = settings.project_root / "reports"
    assert pipeline_cli.main(["eda", "--output", str(reports)], settings=settings) == 0
    for dataset, figures in (("ai4i", 7), ("cmapss", 8)):
        directory = reports / dataset
        images = sorted(directory.glob("*.png"))
        assert len(images) == figures
        assert all(image.stat().st_size > 10_000 for image in images)
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        assert summary["figures"] == [image.name for image in images]
        assert (directory / "SUMMARY.md").read_text(encoding="utf-8").startswith("# ")


def test_cli_reports_missing_data_and_empty_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = Settings(project_root=tmp_path)

    assert pipeline_cli.main(["prepare", "ai4i"], settings=empty) == 1
    assert pipeline_cli.main(["status"], settings=empty) == 0
    assert "No processed datasets" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        pipeline_cli.main(["prepare", "--subset", "FD009"], settings=empty)
