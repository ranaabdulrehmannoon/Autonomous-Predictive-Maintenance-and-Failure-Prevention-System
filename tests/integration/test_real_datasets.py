"""Verification of the real datasets downloaded into ``datasets/raw``.

These tests read the actual files on this machine. They are skipped when a
dataset has not been downloaded (run ``uv run predmaint-data download``), or
fail under ``--strict-integration``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from predmaint.config import Settings, load_settings
from predmaint.data import registry, schemas
from predmaint.data.integrity import Manifest
from predmaint.data.registry import DatasetSpec
from predmaint.data.verify import DatasetPaths, DatasetStatus, VerificationResult, verify_dataset
from predmaint.inference import (
    detect_anomaly,
    predict_failure_probability,
    predict_machine_health,
    predict_remaining_useful_life,
)
from predmaint.models.registry import load_verified_entry, verify_model_files
from predmaint.pipelines import ai4i as ai4i_pipeline
from predmaint.pipelines import artifacts
from predmaint.pipelines import cmapss as cmapss_pipeline
from predmaint.pipelines.config import CmapssConfig
from tests.conftest import require

pytestmark = pytest.mark.datasets


@pytest.fixture(scope="module")
def settings(repo_root: Path) -> Settings:
    return load_settings(repo_root)


def verified(spec: DatasetSpec, settings: Settings, config: pytest.Config) -> VerificationResult:
    paths = DatasetPaths.for_dataset(settings.raw_dir, spec)
    result = verify_dataset(spec, paths)
    require(
        result.status is not DatasetStatus.NOT_DOWNLOADED,
        f"dataset '{spec.key}' is not downloaded",
        config,
    )
    return result


@pytest.fixture(scope="module")
def ai4i(settings: Settings, pytestconfig: pytest.Config) -> VerificationResult:
    return verified(registry.AI4I, settings, pytestconfig)


@pytest.fixture(scope="module")
def cmapss(settings: Settings, pytestconfig: pytest.Config) -> VerificationResult:
    return verified(registry.NASA_CMAPSS, settings, pytestconfig)


@pytest.fixture(scope="module")
def femto(settings: Settings, pytestconfig: pytest.Config) -> VerificationResult:
    return verified(registry.FEMTO_ST, settings, pytestconfig)


def assert_provenance(result: VerificationResult) -> None:
    manifest = result.manifest
    assert manifest is not None
    assert manifest == Manifest.read(result.paths.manifest_path)
    assert manifest.source_url == result.spec.archive.url
    assert manifest.license == result.spec.license
    assert manifest.archive.sha256 == result.spec.archive.sha256
    assert manifest.acquired_at.tzinfo is not None
    assert len(manifest.files) == result.file_count


def test_ai4i_is_intact_and_has_the_expected_schema(ai4i: VerificationResult) -> None:
    assert ai4i.issues == []
    assert ai4i.status is DatasetStatus.VALID
    assert_provenance(ai4i)
    assert ai4i.stats["rows"] == 10_000
    assert ai4i.stats["failures"] == 339
    assert ai4i.stats["failure_modes"] == {"TWF": 46, "HDF": 115, "PWF": 95, "OSF": 98, "RNF": 19}
    assert ai4i.stats["type_counts"] == {"H": 1003, "L": 6000, "M": 2997}


def test_ai4i_columns_match_the_schema_constants(ai4i: VerificationResult) -> None:
    path = ai4i.paths.extracted_dir / schemas.AI4I_FILENAME
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        first = next(reader)

    assert tuple(reader.fieldnames or ()) == schemas.AI4I_COLUMNS
    for column in schemas.AI4I_SENSOR_FEATURES:
        float(first[column])
    assert first[schemas.AI4I_TARGET] in {"0", "1"}


def test_cmapss_is_intact_with_all_train_test_and_rul_files(cmapss: VerificationResult) -> None:
    assert cmapss.issues == []
    assert cmapss.status is DatasetStatus.VALID
    assert_provenance(cmapss)
    assert cmapss.stats["columns"] == 26
    expected = {
        # subset: (train rows, train units, test rows, test units, RUL values)
        "FD001": (20631, 100, 13096, 100, 100),
        "FD002": (53759, 260, 33991, 259, 259),
        "FD003": (24720, 100, 16596, 100, 100),
        "FD004": (61249, 249, 41214, 248, 248),
    }
    keys = ("train_rows", "train_units", "test_rows", "test_units", "rul_values")
    assert cmapss.stats["subsets"] == {
        name: dict(zip(keys, values, strict=True)) for name, values in expected.items()
    }
    for subset in schemas.CMAPSS_SUBSETS:
        for name in (subset.train_file, subset.test_file, subset.rul_file):
            assert (cmapss.paths.extracted_dir / name).is_file()


def test_raw_files_are_read_only(ai4i: VerificationResult, cmapss: VerificationResult) -> None:
    for path in (
        ai4i.paths.extracted_dir / schemas.AI4I_FILENAME,
        cmapss.paths.extracted_dir / "train_FD001.txt",
    ):
        with pytest.raises(PermissionError):
            path.open("ab").close()


def test_femto_is_intact_when_downloaded(femto: VerificationResult) -> None:
    assert femto.issues == []
    assert femto.status is DatasetStatus.VALID
    assert_provenance(femto)
    assert femto.stats["bearing_recordings"] == 28
    assert femto.stats["vibration_files"] + femto.stats["temperature_files"] == femto.file_count
    assert femto.file_count == 43_592


def test_real_ai4i_pipeline_produces_verified_splits(
    settings: Settings, ai4i: VerificationResult
) -> None:
    assert ai4i.status is DatasetStatus.VALID
    result = ai4i_pipeline.run(settings)
    loaded = ai4i_pipeline.load_processed(settings, result.version)

    assert artifacts.verify_files(result.directory) == []
    assert result.metadata["quality"]["raw"]["errors"] == 0
    assert result.metadata["quality"]["processed"]["errors"] == 0
    assert len(loaded.feature_columns) == 14
    assert {name: len(frame) for name, frame in loaded.frames.items()} == {
        "train": 7000,
        "val": 1500,
        "test": 1500,
    }


def test_real_cmapss_pipelines_produce_verified_splits(
    settings: Settings, cmapss: VerificationResult
) -> None:
    assert cmapss.status is DatasetStatus.VALID
    expected_sensors = {"FD001": 14, "FD002": 15, "FD003": 16, "FD004": 16}
    for subset, n_sensors in expected_sensors.items():
        result = cmapss_pipeline.run(settings, CmapssConfig(subset=subset))
        loaded = cmapss_pipeline.load_processed(settings, subset, result.version)
        assert artifacts.verify_files(result.directory) == []
        assert result.metadata["quality"]["raw"]["errors"] == 0
        assert result.metadata["quality"]["processed"]["errors"] == 0
        assert len(result.metadata["sensors_kept"]) == n_sensors
        assert len(loaded.sequences("test")) == result.metadata["tabular"]["test"]["engines"]


def test_real_trained_models_are_verified_and_serve_inference(
    settings: Settings,
    ai4i: VerificationResult,
    cmapss: VerificationResult,
    pytestconfig: pytest.Config,
) -> None:
    assert ai4i.status is DatasetStatus.VALID
    assert cmapss.status is DatasetStatus.VALID
    for task in ("ai4i", "cmapss_fd001", "cmapss_fd002", "cmapss_fd003", "cmapss_fd004"):
        require(
            (settings.registry_dir / task / "LATEST").is_file(),
            f"trained model '{task}' is not built (run `uv run predmaint-train all`)",
            pytestconfig,
        )
        entry = load_verified_entry(settings.registry_dir, task)
        assert verify_model_files(entry.directory) == []

    sample_ai4i = {
        "type": "L",
        "air_temperature_k": 300.5,
        "process_temperature_k": 310.2,
        "rotational_speed_rpm": 1450.0,
        "torque_nm": 45.0,
        "tool_wear_min": 120.0,
    }
    fail_pred = predict_failure_probability(sample_ai4i, settings=settings)
    anom_pred = detect_anomaly(sample_ai4i, settings=settings)
    health_pred = predict_machine_health(sensor_input=sample_ai4i, settings=settings)

    assert 0.0 <= fail_pred.failure_probability <= 1.0
    assert 0.0 <= anom_pred.anomaly_score <= 1.0
    assert health_pred.failure_prediction is not None
    assert health_pred.anomaly_detection is not None

    from predmaint.data.loaders import load_cmapss

    raw_test_fd001 = load_cmapss(settings.raw_dir, "FD001", "test")
    unit1 = raw_test_fd001.loc[raw_test_fd001["unit_number"] == 1].reset_index(drop=True)
    rul_pred = predict_remaining_useful_life(unit1, subset="FD001", settings=settings)
    assert 0.0 <= rul_pred.predicted_rul_cycles <= 125.0
