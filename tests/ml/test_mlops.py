"""MLOps: lifecycle, acceptance gate, drift, labelled snapshots, retraining, tracking.

Models are trained once per module on small generated datasets (``fake_raw``)
and copied into a fresh directory for every test, so lifecycle changes made by
one test never leak into another.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from predmaint.config import Settings
from predmaint.data import schemas
from predmaint.data.loaders import load_ai4i
from predmaint.inference import clear_inference_cache, predict_failure_probability
from predmaint.mlops import drift, gate, labels, lifecycle, retrain
from predmaint.mlops.criteria import (
    AcceptanceCriteria,
    ClassificationCriteria,
    DriftThresholds,
    RulCriteria,
)
from predmaint.models.anomaly import AnomalyConfig
from predmaint.models.classification import Ai4iClassificationConfig
from predmaint.models.lstm import LstmConfig
from predmaint.models.registry import (
    ModelRegistryError,
    load_verified_entry,
    serving_version,
)
from predmaint.models.regression import CmapssRegressionConfig
from predmaint.pipelines import ai4i as ai4i_pipeline
from predmaint.pipelines import artifacts
from predmaint.pipelines import cmapss as cmapss_pipeline
from predmaint.pipelines.config import Ai4iConfig, CmapssConfig
from predmaint.pipelines.training import train_ai4i_pipeline, train_cmapss_pipeline

from . import fake_raw

CMAPSS_DATA = CmapssConfig(
    subset="FD001",
    sequence_window=10,
    rolling_windows=(3, 6),
    trend_window=6,
    val_fraction=0.25,
    rul_clip=40,
)
SMALL_CLASSIFIERS = Ai4iClassificationConfig(rf_n_estimators=25, xgb_n_estimators=25)
SMALL_ANOMALY = AnomalyConfig(n_estimators=40, contamination=0.08)
SMALL_REGRESSION = CmapssRegressionConfig(rf_n_estimators=25, xgb_n_estimators=25, rul_clip=40.0)
SMALL_LSTM = LstmConfig(
    hidden_size=16,
    num_layers=1,
    dropout=0.0,
    batch_size=32,
    epochs=3,
    patience=2,
    rul_clip=40.0,
    device="cpu",
)
# The generated datasets are small: the absolute minimums are lowered so the
# relative (candidate versus production) checks are what decide.
TEST_CRITERIA = AcceptanceCriteria(
    classification=ClassificationCriteria(
        min_pr_auc=0.0, min_recall=0.0, min_precision=0.0, min_positive_samples=1
    ),
    rul=RulCriteria(max_rmse=1000.0, min_engines=1),
)
LENIENT = AcceptanceCriteria(
    classification=ClassificationCriteria(
        min_pr_auc=0.0,
        min_recall=0.0,
        min_precision=0.0,
        max_pr_auc_drop=1.0,
        max_recall_drop=1.0,
        max_f1_drop=1.0,
        max_anomaly_auroc_drop=1.0,
        min_positive_samples=1,
    ),
    rul=RulCriteria(
        max_rmse=1000.0,
        max_rmse_increase=10.0,
        max_mae_increase=10.0,
        max_critical_rmse_increase=10.0,
        min_engines=1,
    ),
)


@pytest.fixture(scope="module")
def trained_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("mlops_base")
    raw_dir = root / "datasets" / "raw"
    fake_raw.write_ai4i(raw_dir)
    fake_raw.write_cmapss(raw_dir, subsets=("FD001",))
    settings = Settings(project_root=root)
    ai4i_pipeline.run(settings, Ai4iConfig(seed=42), force=True)
    cmapss_pipeline.run(settings, CMAPSS_DATA, force=True)
    train_ai4i_pipeline(
        settings,
        classification_config=SMALL_CLASSIFIERS,
        anomaly_config=SMALL_ANOMALY,
        verbose=False,
    )
    train_cmapss_pipeline(
        settings,
        "FD001",
        regression_config=SMALL_REGRESSION,
        lstm_config=SMALL_LSTM,
        dataset_config=CMAPSS_DATA,
        verbose=False,
    )
    return root


@pytest.fixture
def settings(trained_root: Path, tmp_path: Path) -> Iterator[Settings]:
    root = tmp_path / "project"
    shutil.copytree(trained_root, root)
    clear_inference_cache()
    yield Settings(project_root=root, mlops_acceptance=TEST_CRITERIA)
    clear_inference_cache()


def _managed(settings: Settings) -> Settings:
    for task in ("ai4i", "cmapss_fd001"):
        lifecycle.init_baseline(settings, task, actor="test", reason="baseline for tests")
    return settings


def _train_ai4i_candidate(settings: Settings, seed: int = 7) -> str:
    entry = train_ai4i_pipeline(
        settings,
        classification_config=SMALL_CLASSIFIERS.model_copy(update={"seed": seed}),
        anomaly_config=SMALL_ANOMALY,
        verbose=False,
    )
    return entry.version


# --- drift statistics on controlled data ------------------------------------------


def _rng() -> np.random.Generator:
    return np.random.default_rng(1234)


def test_psi_matches_its_definition() -> None:
    expected, actual = [0.5, 0.5], [0.9, 0.1]
    by_hand = (0.9 - 0.5) * np.log(0.9 / 0.5) + (0.1 - 0.5) * np.log(0.1 / 0.5)
    assert drift.psi(expected, actual) == pytest.approx(by_hand)
    assert drift.psi(expected, expected) == pytest.approx(0.0)


def test_same_distribution_is_not_drift() -> None:
    rng = _rng()
    reference = drift.numeric_reference(rng.normal(300, 2, 8000))
    result = drift.compare_numeric(reference, rng.normal(300, 2, 3000), DriftThresholds())
    assert result["status"] == "ok"
    assert result["psi"] < 0.05
    assert abs(result["mean_shift_std"]) < 0.1


def test_a_shifted_mean_is_drift() -> None:
    rng = _rng()
    reference = drift.numeric_reference(rng.normal(300, 2, 8000))
    result = drift.compare_numeric(reference, rng.normal(302, 2, 3000), DriftThresholds())
    assert result["status"] == "drift"
    assert result["psi"] >= 0.25
    assert result["ks_statistic"] >= 0.2 and result["ks_pvalue"] < 0.01
    assert result["mean_shift_std"] == pytest.approx(1.0, abs=0.1)


def test_a_wider_spread_with_the_same_mean_is_drift() -> None:
    rng = _rng()
    reference = drift.numeric_reference(rng.normal(0, 1, 8000))
    result = drift.compare_numeric(reference, rng.normal(0, 2.5, 3000), DriftThresholds())
    assert result["status"] == "drift"
    assert abs(result["mean_shift_std"]) < 0.2  # the mean did not move


def test_a_small_shift_is_a_warning_and_a_negligible_one_is_not() -> None:
    rng = _rng()
    reference = drift.numeric_reference(rng.normal(0, 1, 20000))
    moderate = drift.compare_numeric(reference, rng.normal(0.35, 1, 5000), DriftThresholds())
    assert moderate["status"] == "warning"
    tiny = drift.compare_numeric(reference, rng.normal(0.03, 1, 5000), DriftThresholds())
    assert tiny["status"] == "ok"  # significant with n=5000 maybe, but no effect size


def test_too_few_values_give_no_verdict() -> None:
    rng = _rng()
    reference = drift.numeric_reference(rng.normal(0, 1, 1000))
    result = drift.compare_numeric(reference, rng.normal(5, 1, 50), DriftThresholds())
    assert result["status"] == "insufficient_data"
    assert "psi" not in result


def test_a_constant_training_feature_that_changes_is_drift() -> None:
    reference = drift.numeric_reference(np.full(500, 100.0))
    assert (
        drift.compare_numeric(reference, np.full(300, 100.0), DriftThresholds())["status"] == "ok"
    )
    changed = drift.compare_numeric(reference, np.full(300, 60.0), DriftThresholds())
    assert changed["status"] == "drift"


def test_categorical_mix_changes_are_detected() -> None:
    reference = drift.categorical_reference(["L"] * 600 + ["M"] * 300 + ["H"] * 100)
    same = drift.compare_categorical(
        reference, ["L"] * 300 + ["M"] * 150 + ["H"] * 50, DriftThresholds()
    )
    assert same["status"] == "ok"
    changed = drift.compare_categorical(reference, ["H"] * 400 + ["L"] * 100, DriftThresholds())
    assert changed["status"] == "drift"


def test_assess_reports_the_worst_feature_and_lists_drifted_ones() -> None:
    rng = _rng()
    frame = pd.DataFrame({"a": rng.normal(0, 1, 5000), "b": rng.normal(10, 1, 5000)})
    reference = drift.build_reference(frame, numeric=["a", "b"], meta={"task": "t"})
    current = pd.DataFrame({"a": rng.normal(0, 1, 2000), "b": rng.normal(12, 1, 2000)})
    report = drift.assess(reference, current, DriftThresholds())
    assert report["status"] == "drift"
    assert report["drifted_features"] == ["b"]
    assert report["features"]["a"]["status"] == "ok"
    assert "does not show that predictions" in report["note"]
    empty = drift.assess(reference, current.iloc[:5], DriftThresholds())
    assert empty["status"] == "insufficient_data"


def test_drift_thresholds_are_validated() -> None:
    with pytest.raises(ValueError, match="psi_warning"):
        DriftThresholds(psi_warning=0.3, psi_drift=0.2)


def test_training_reference_is_built_from_the_training_split(settings: Settings) -> None:
    entry = load_verified_entry(settings.registry_dir, "ai4i")
    path = drift.ensure_reference(settings, entry)
    reference = json.loads(path.read_text())
    dataset = ai4i_pipeline.load_processed(settings, entry.metadata["dataset_version"])
    assert reference["source"] == "training_data"
    assert reference["rows"] == len(dataset.frames["train"])
    assert set(drift.AI4I_DRIFT_FEATURES) <= set(reference["features"])
    assert reference["features"]["type"]["kind"] == "categorical"
    # The training data compared with itself shows no drift.
    raw = load_ai4i(settings.raw_dir)
    train = raw.loc[raw["udi"].isin(set(dataset.frames["train"]["udi"]))]
    report = drift.assess(reference, drift.ai4i_frame(train), DriftThresholds(min_samples=50))
    assert report["status"] == "ok", report["drifted_features"]

    cmapss = load_verified_entry(settings.registry_dir, "cmapss_fd001")
    cm_reference = json.loads(drift.ensure_reference(settings, cmapss).read_text())
    assert "op_setting_1" in cm_reference["features"]
    assert cm_reference["subset"] == "FD001"


# --- lifecycle --------------------------------------------------------------------


def test_training_never_changes_what_is_served(settings: Settings) -> None:
    _managed(settings)
    baseline = serving_version(settings.registry_dir, "ai4i")
    candidate = _train_ai4i_candidate(settings)
    assert candidate != baseline
    assert (settings.registry_dir / "ai4i" / "LATEST").read_text().strip() == candidate
    assert serving_version(settings.registry_dir, "ai4i") == baseline
    result = predict_failure_probability(gate.SMOKE_SNAPSHOT, settings=settings)
    assert result.model_version == baseline
    status = lifecycle.task_status(settings, "ai4i")
    stages = {v["version"]: v["stage"] for v in status["versions"]}
    assert stages == {baseline: "production", candidate: "candidate"}


def test_legacy_registries_serve_latest_until_init(settings: Settings) -> None:
    latest = (settings.registry_dir / "ai4i" / "LATEST").read_text().strip()
    assert not lifecycle.is_managed(settings, "ai4i")
    assert serving_version(settings.registry_dir, "ai4i") == latest
    event = lifecycle.init_baseline(settings, "ai4i", actor="test", reason="adopt")
    assert event is not None and event["action"] == "baseline"
    assert lifecycle.init_baseline(settings, "ai4i", actor="test", reason="again") is None


def test_promotion_requires_a_passing_evaluation(settings: Settings) -> None:
    _managed(settings)
    baseline = lifecycle.production_version(settings, "ai4i")
    candidate = _train_ai4i_candidate(settings)
    with pytest.raises(lifecycle.LifecycleError, match="has not been evaluated"):
        lifecycle.promote(settings, "ai4i", candidate, actor="t", reason="r")

    lenient = settings.model_copy(update={"mlops_acceptance": LENIENT})
    report = gate.evaluate_candidate(lenient, "ai4i", candidate)
    assert report["passed"], report["checks"]
    assert report["baseline"]["version"] == baseline
    assert report["benchmark"]["samples"] > 0
    names = {c["name"] for c in report["checks"]}
    assert {"artifact_integrity", "serving_smoke_test", "no_pr_auc_regression"} <= names
    # Evaluating a candidate does not change production.
    assert lifecycle.production_version(settings, "ai4i") == baseline

    event = lifecycle.promote(settings, "ai4i", candidate, actor="t", reason="better")
    assert event["action"] == "promote" and event["previous"] == baseline
    assert event["evaluation_id"] == report["evaluation_id"]
    # The next prediction uses the new model, without clearing any cache.
    assert predict_failure_probability(gate.SMOKE_SNAPSHOT, settings=settings).model_version == (
        candidate
    )
    with pytest.raises(lifecycle.LifecycleError, match="already in production"):
        lifecycle.promote(settings, "ai4i", candidate, actor="t", reason="again")


def test_a_failed_evaluation_keeps_production(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _managed(settings)
    baseline = lifecycle.production_version(settings, "ai4i")
    candidate = _train_ai4i_candidate(settings)
    monkeypatch.setattr(gate, "smoke_test", lambda *_: ["prediction failed: simulated"])
    report = gate.evaluate_candidate(
        settings.model_copy(update={"mlops_acceptance": LENIENT}), "ai4i", candidate
    )
    assert not report["passed"]
    assert [c["name"] for c in report["checks"] if not c["passed"]] == ["serving_smoke_test"]
    with pytest.raises(lifecycle.LifecycleError, match="failed its evaluation"):
        lifecycle.promote(settings, "ai4i", candidate, actor="t", reason="r")
    assert lifecycle.production_version(settings, "ai4i") == baseline
    stages = {v["version"]: v["stage"] for v in lifecycle.task_status(settings, "ai4i")["versions"]}
    assert stages[candidate] == "rejected"


def test_an_evaluation_only_authorises_the_bundle_and_baseline_it_saw(settings: Settings) -> None:
    _managed(settings)
    lenient = settings.model_copy(update={"mlops_acceptance": LENIENT})
    first = _train_ai4i_candidate(settings, seed=7)
    second = _train_ai4i_candidate(settings, seed=11)
    report_second = gate.evaluate_candidate(lenient, "ai4i", second)
    gate.evaluate_candidate(lenient, "ai4i", first)
    lifecycle.promote(settings, "ai4i", first, actor="t", reason="first")
    # `second` was evaluated against the old production version.
    with pytest.raises(lifecycle.LifecycleError, match="Evaluate the candidate again"):
        lifecycle.promote(
            settings,
            "ai4i",
            second,
            actor="t",
            reason="r",
            evaluation_id=report_second["evaluation_id"],
        )

    # A tampered digest (the bundle "changed after evaluation") and an old report are refused.
    report = gate.evaluate_candidate(lenient, "ai4i", second)
    path = settings.registry_dir / "ai4i" / "evaluations" / f"{report['evaluation_id']}.json"
    data = json.loads(path.read_text())
    data["candidate"]["metadata_sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(lifecycle.LifecycleError, match="changed after it was evaluated"):
        lifecycle.promote(settings, "ai4i", second, actor="t", reason="r")
    data["candidate"]["metadata_sha256"] = lifecycle.bundle_digest(settings, "ai4i", second)
    data["created_at"] = (datetime.now(UTC) - timedelta(days=30)).isoformat()
    path.write_text(json.dumps(data))
    with pytest.raises(lifecycle.LifecycleError, match="older than"):
        lifecycle.promote(settings, "ai4i", second, actor="t", reason="r")


def test_rollback_returns_to_the_previous_production_version(settings: Settings) -> None:
    _managed(settings)
    baseline = lifecycle.production_version(settings, "ai4i")
    with pytest.raises(lifecycle.LifecycleError, match="no earlier production version"):
        lifecycle.rollback(settings, "ai4i", actor="t", reason="r")
    candidate = _train_ai4i_candidate(settings)
    gate.evaluate_candidate(
        settings.model_copy(update={"mlops_acceptance": LENIENT}), "ai4i", candidate
    )
    lifecycle.promote(settings, "ai4i", candidate, actor="t", reason="r")

    def failing_check(version: str) -> list[str]:
        return ["simulated failure"]

    with pytest.raises(lifecycle.LifecycleError, match="pre-rollback check"):
        lifecycle.rollback(settings, "ai4i", actor="t", reason="r", check=failing_check)
    assert lifecycle.production_version(settings, "ai4i") == candidate

    event = lifecycle.rollback(
        settings,
        "ai4i",
        actor="t",
        reason="regression in the field",
        check=lambda v: gate.smoke_test(settings, "ai4i", v),
    )
    assert event["action"] == "rollback" and event["version"] == baseline
    assert predict_failure_probability(gate.SMOKE_SNAPSHOT, settings=settings).model_version == (
        baseline
    )
    history = lifecycle.task_status(settings, "ai4i")["history"]
    assert [h["action"] for h in history] == ["rollback", "promote", "baseline"]


def test_rollback_only_targets_earlier_production_versions(settings: Settings) -> None:
    _managed(settings)
    candidate = _train_ai4i_candidate(settings)
    with pytest.raises(lifecycle.LifecycleError, match="was never in production"):
        lifecycle.rollback(settings, "ai4i", actor="t", reason="r", to=candidate)


def test_bundles_that_served_cannot_be_overwritten(settings: Settings) -> None:
    _managed(settings)
    with pytest.raises(ModelRegistryError, match="is or was in production"):
        train_ai4i_pipeline(
            settings,
            classification_config=SMALL_CLASSIFIERS,
            anomaly_config=SMALL_ANOMALY,
            force=True,
            verbose=False,
        )


def test_the_lifecycle_lock_serialises_changes(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _managed(settings)
    task_dir = settings.registry_dir / "ai4i"
    monkeypatch.setattr(lifecycle, "LOCK_TIMEOUT_SECONDS", 0.3)
    (task_dir / lifecycle.LOCK_FILE).write_text("held")
    with pytest.raises(lifecycle.LifecycleError, match="in progress"):
        lifecycle.rollback(settings, "ai4i", actor="t", reason="r")
    # A lock left behind by a crashed process is cleared once it is stale.
    old = (datetime.now() - timedelta(minutes=10)).timestamp()
    os.utime(task_dir / lifecycle.LOCK_FILE, (old, old))
    with pytest.raises(lifecycle.LifecycleError, match="no earlier production version"):
        lifecycle.rollback(settings, "ai4i", actor="t", reason="r")


def test_no_production_model_is_an_explicit_error(settings: Settings) -> None:
    _managed(settings)
    path = settings.registry_dir / "ai4i" / "lifecycle.json"
    data = json.loads(path.read_text())
    data["production"] = None
    path.write_text(json.dumps(data))
    with pytest.raises(ModelRegistryError, match="No model is in production"):
        serving_version(settings.registry_dir, "ai4i")


# --- acceptance checks ------------------------------------------------------------


def test_classification_checks_reject_an_underperforming_candidate() -> None:
    settings = Settings(project_root=Path.cwd())
    production = {"pr_auc": 0.86, "recall": 0.75, "precision": 0.9, "f1": 0.82,
                  "anomaly_auroc_vs_failure": 0.8}  # fmt: skip
    worse = {**production, "pr_auc": 0.80, "recall": 0.70}
    checks = {c["name"]: c for c in gate._ai4i_checks(settings, worse, production)}
    assert not checks["no_pr_auc_regression"]["passed"]
    assert not checks["no_recall_regression"]["passed"]
    assert checks["no_f1_regression"]["passed"]
    within = {**production, "pr_auc": 0.855}
    assert all(c["passed"] for c in gate._ai4i_checks(settings, within, production))
    weak_first_model = {**production, "pr_auc": 0.5}
    first = {c["name"]: c for c in gate._ai4i_checks(settings, weak_first_model, None)}
    assert not first["min_pr_auc"]["passed"]


def test_rul_checks_reject_a_larger_error() -> None:
    settings = Settings(project_root=Path.cwd())
    production = {"rmse": 14.6, "mae": 10.8, "critical_rmse": 8.0}
    worse = {"rmse": 15.5, "mae": 10.9, "critical_rmse": 8.1}
    checks = {c["name"]: c for c in gate._rul_checks(settings, worse, production)}
    assert not checks["no_rmse_regression"]["passed"]
    assert checks["no_mae_regression"]["passed"]
    assert all(
        c["passed"] for c in gate._rul_checks(settings, {**production, "rmse": 14.8}, production)
    )


# --- labelled snapshots -----------------------------------------------------------


def _observations(n: int, *, origin: str = "recorded", start: int = 1) -> list[dict[str, Any]]:
    rng = np.random.default_rng(start)
    rows = []
    for i in range(n):
        failure = i % 4 == 0
        rows.append(
            {
                "outcome_id": start + i,
                "type": "M",
                "air_temperature_k": round(float(rng.normal(303, 1)), 3),
                "process_temperature_k": round(float(rng.normal(312, 1)), 3),
                "rotational_speed_rpm": round(float(rng.normal(1500, 50)), 2),
                "torque_nm": round(float(rng.normal(60 if failure else 40, 3)), 3),
                "tool_wear_min": float(rng.integers(0, 240)),
                "machine_failure": failure,
                "failure_mode": "osf" if failure else None,
                "label_origin": origin,
                "observed_at": "2026-11-14T10:00:00+00:00",
            }
        )
    return rows


def test_label_validation_rules(settings: Settings) -> None:
    base = load_ai4i(settings.raw_dir)
    policy = labels.LabelPolicy(min_rows=5, min_failures=1, min_non_failures=1)
    first = base.iloc[0]
    duplicate_of_base = {
        **_observations(1, start=500)[0],
        "type": str(first["type"]),
        **{name: float(first[name]) for name in schemas.AI4I_SENSORS},
    }
    rows = [
        *_observations(8),
        {**_observations(1, start=100)[0], "air_temperature_k": 900.0},  # not physical
        {**_observations(1, start=101)[0], "machine_failure": False, "failure_mode": "twf"},
        {**_observations(1, start=1)[0]},  # repeated outcome id
        duplicate_of_base,
        *_observations(2, origin="simulated", start=200),
    ]
    result = labels.validate_observations(rows, base=base, policy=policy)
    reasons = {r["outcome_id"]: r["reason"] for r in result["rejected"]}
    assert "physical range" in reasons[100]
    assert "without a failure" in reasons[101]
    assert reasons[1] == "duplicate outcome id"
    assert "already in the training dataset" in reasons[500]
    assert "simulated" in reasons[200]
    assert result["summary"]["accepted"] == 8 and result["passed"]

    allowed = labels.validate_observations(
        _observations(2, origin="simulated", start=200),
        base=base,
        policy=labels.LabelPolicy(allow_simulated=True, min_rows=5),
    )
    assert allowed["summary"]["label_origins"] == {"simulated": 2}
    assert not allowed["passed"]  # too few rows

    conflict = _observations(6)
    conflict.append({**conflict[1], "outcome_id": 99, "machine_failure": True})
    result = labels.validate_observations(conflict, base=base, policy=policy)
    conflicting = [r for r in result["rejected"] if "both failure" in r["reason"]]
    assert {r["outcome_id"] for r in conflicting} == {2, 99}


def test_snapshots_are_content_addressed_and_verified(settings: Settings) -> None:
    base = load_ai4i(settings.raw_dir)
    policy = labels.LabelPolicy(min_rows=5, min_failures=1, min_non_failures=1)
    result = labels.validate_observations(_observations(12), base=base, policy=policy)
    snapshot = labels.write_snapshot(
        settings, result["accepted"], validation=result, created_by="t"
    )
    assert labels.write_snapshot(
        settings, result["accepted"], validation=result, created_by="t"
    ) == (snapshot)
    frame = labels.load_snapshot(settings, snapshot)
    assert len(frame) == 12 and frame["udi"].min() > labels.UDI_OFFSET
    csv = labels.snapshot_dir(settings, snapshot) / labels.OBSERVATIONS_FILE
    csv.write_text(csv.read_text().replace("SUPP-1,", "SUPP-1 ,"))
    with pytest.raises(labels.SnapshotError, match="checksum"):
        labels.load_snapshot(settings, snapshot)


def test_adding_labelled_rows_keeps_the_original_split(settings: Settings) -> None:
    base = load_ai4i(settings.raw_dir)
    policy = labels.LabelPolicy(min_rows=5, min_failures=1, min_non_failures=1)
    result = labels.validate_observations(_observations(40), base=base, policy=policy)
    snapshot = labels.write_snapshot(
        settings, result["accepted"], validation=result, created_by="t"
    )
    plain = ai4i_pipeline.run(settings, Ai4iConfig(seed=42))
    extended = ai4i_pipeline.run(settings, Ai4iConfig(seed=42, supplementary_snapshot=snapshot))
    assert extended.version != plain.version
    a = ai4i_pipeline.load_processed(settings, plain.version)
    b = ai4i_pipeline.load_processed(settings, extended.version)
    for split in ("train", "val", "test"):
        original_b = {int(u) for u in b.frames[split]["udi"] if u < labels.UDI_OFFSET}
        assert original_b == set(a.frames[split]["udi"]), split
    added = {
        split: int((b.frames[split]["udi"] >= labels.UDI_OFFSET).sum())
        for split in ("train", "val", "test")
    }
    assert sum(added.values()) == 40 and added["test"] > 0 and added["train"] > added["test"]
    assert b.metadata["supplementary"]["snapshot_id"] == snapshot
    # Without a snapshot the dataset version is what it was before this setting existed.
    raw_files = artifacts.raw_file_records(settings.raw_dir, "ai4i", [schemas.AI4I_FILENAME])
    assert artifacts.compute_version(Ai4iConfig(seed=42), raw_files) == plain.version


# --- retraining pipeline ----------------------------------------------------------


def test_retraining_with_new_labels_produces_an_evaluated_candidate(settings: Settings) -> None:
    _managed(settings)
    baseline = lifecycle.production_version(settings, "ai4i")
    base = load_ai4i(settings.raw_dir)
    policy = labels.LabelPolicy(min_rows=5, min_failures=1, min_non_failures=1)
    result = labels.validate_observations(_observations(40), base=base, policy=policy)
    snapshot = labels.write_snapshot(
        settings, result["accepted"], validation=result, created_by="t"
    )
    lenient = settings.model_copy(update={"mlops_acceptance": LENIENT})

    report_path = settings.project_root / "retrain.json"
    report = retrain.retrain(
        lenient,
        "ai4i",
        snapshot_id=snapshot,
        trigger="labels",
        report_path=report_path,
        verbose=False,
    )
    assert report["outcome"] == "accepted" and report["status"] == "completed"
    assert report["evaluation"]["passed"]
    assert "labelled production observations" in report["evaluation"]["benchmark"]["description"]
    assert [s["name"] for s in report["steps"]] == [
        "baseline",
        "data_validated",
        "trained",
        "evaluated",
        "decided",
    ]
    assert json.loads(report_path.read_text())["outcome"] == "accepted"
    # Accepted is not deployed: production only changes through promotion.
    assert lifecycle.production_version(settings, "ai4i") == baseline

    promoted = retrain.retrain(
        lenient, "ai4i", snapshot_id=snapshot, auto_promote=True, verbose=False
    )
    assert promoted["outcome"] == "promoted"
    assert lifecycle.production_version(settings, "ai4i") == report["candidate_version"]


def test_retraining_rejects_a_worse_candidate_and_keeps_production(settings: Settings) -> None:
    _managed(settings)
    baseline = lifecycle.production_version(settings, "cmapss_fd001")
    # Shallow trees, a near-zero boosting rate and one tiny LSTM epoch: every
    # family is worse than production, whichever one validation selects.
    weak = {
        "regression": {
            "rf_n_estimators": 10,
            "rf_max_depth": 2,
            "xgb_n_estimators": 10,
            "xgb_max_depth": 2,
            "xgb_learning_rate": 0.001,
        },
        "lstm": {"epochs": 1, "hidden_size": 8, "learning_rate": 1e-5},
    }
    report = retrain.retrain(
        settings, "cmapss_fd001", overrides=weak, auto_promote=True, verbose=False
    )
    assert report["outcome"] == "rejected"
    assert "no_rmse_regression" in report["evaluation"]["failed_checks"]
    metrics = report["evaluation"]["metrics"]
    assert metrics["candidate"]["rmse"] > metrics["baseline"]["rmse"]
    assert lifecycle.production_version(settings, "cmapss_fd001") == baseline


def test_retraining_without_changes_is_reported_as_unchanged(settings: Settings) -> None:
    _managed(settings)
    report = retrain.retrain(settings, "cmapss_fd001", verbose=False)
    assert report["outcome"] == "unchanged"
    assert report["candidate_version"] == report["baseline_version"]


def test_retraining_input_is_validated(settings: Settings) -> None:
    _managed(settings)
    with pytest.raises(retrain.RetrainingError, match="unknown override"):
        retrain.retrain(settings, "ai4i", overrides={"optimizer": {}}, verbose=False)
    with pytest.raises(retrain.RetrainingError, match="AI4I failure classifier only"):
        retrain.retrain(settings, "cmapss_fd001", snapshot_id="0123456789ab", verbose=False)
    with pytest.raises(labels.SnapshotError):
        retrain.retrain(settings, "ai4i", snapshot_id="0123456789ab", verbose=False)


def test_training_is_reproducible(settings: Settings, tmp_path: Path) -> None:
    """The same data and configuration give the same version and the same model.

    Two independent trainings from the same raw files, one after the other, in
    fresh project directories.
    """
    entries = []
    for name in ("first", "second"):
        root = tmp_path / name
        shutil.copytree(settings.project_root / "datasets" / "raw", root / "datasets" / "raw")
        project = Settings(project_root=root)
        ai4i_pipeline.run(project, Ai4iConfig(seed=42), force=True)
        entries.append(
            train_ai4i_pipeline(
                project,
                classification_config=SMALL_CLASSIFIERS,
                anomaly_config=SMALL_ANOMALY,
                verbose=False,
                track=False,
            )
        )
    first, second = entries
    assert first.version == second.version
    assert first.metadata["dataset_version"] == second.metadata["dataset_version"]
    assert first.metadata["selected_model"] == second.metadata["selected_model"]
    assert first.metadata["test_metrics"] == second.metadata["test_metrics"]
    assert first.metadata["validation_metrics"] == second.metadata["validation_metrics"]


# --- MLflow tracking (local file store) -------------------------------------------


@pytest.fixture
def tracked(settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Settings:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    uri = (tmp_path / "mlruns").resolve().as_uri()
    return settings.model_copy(update={"mlflow_tracking_uri": uri})


def test_bundles_are_tracked_registered_and_retrievable(tracked: Settings, tmp_path: Path) -> None:
    from mlflow import MlflowClient

    from predmaint.mlops import tracking

    _managed(tracked)
    entry = load_verified_entry(tracked.registry_dir, "ai4i")
    result = tracking.track_bundle(tracked, entry)
    assert result["created"] and result["registered_model"] == "predmaint-ai4i"
    client = MlflowClient(tracked.mlflow_tracking_uri, tracked.mlflow_tracking_uri)
    run = client.get_run(result["run_id"])
    assert run.data.metrics["test_pr_auc"] == pytest.approx(
        entry.metadata["test_metrics"]["pr_auc"]
    )
    assert run.data.params["selected_model"] == entry.metadata["selected_model"]
    assert run.data.tags["predmaint.model_version"] == entry.version
    artifacts_listed = {f.path for f in client.list_artifacts(result["run_id"], "bundle")}
    assert "bundle/metadata.json" in artifacts_listed
    names = {e.name for e in client.search_experiments()}
    assert {"predmaint-failure-classification", "predmaint-anomaly-detection"} <= names
    children = client.search_runs(
        [run.info.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{run.info.run_id}'"
    )
    assert {c.data.tags["predmaint.family"] for c in children} == {
        "logistic_regression",
        "random_forest",
        "xgboost",
    }

    # Idempotent, and the alias follows the local lifecycle.
    assert not tracking.track_bundle(tracked, entry)["created"]
    production = tracking.production_from_registry(tracked, "ai4i")
    assert production is not None and production["predmaint_version"] == entry.version

    # Retrieval: the registered copy matches the local bundle file for file.
    downloaded = Path(
        tracking.download_bundle(tracked, "ai4i", entry.version, str(tmp_path / "dl"))
    )
    from predmaint.models.registry import verify_model_files

    assert verify_model_files(downloaded) == []
    assert (downloaded / "metadata.json").read_bytes() == (
        entry.directory / "metadata.json"
    ).read_bytes()


def test_lstm_history_and_evaluations_are_tracked(tracked: Settings) -> None:
    from mlflow import MlflowClient

    from predmaint.mlops import tracking

    _managed(tracked)
    entry = load_verified_entry(tracked.registry_dir, "cmapss_fd001")
    tracking.track_bundle(tracked, entry)
    client = MlflowClient(tracked.mlflow_tracking_uri, tracked.mlflow_tracking_uri)
    lstm_experiment = client.get_experiment_by_name("predmaint-lstm-forecasting")
    assert lstm_experiment is not None
    (lstm_run,) = client.search_runs([lstm_experiment.experiment_id])
    history = client.get_metric_history(lstm_run.info.run_id, "val_rmse")
    epochs = json.loads((entry.directory / "evaluation_report.json").read_text())["lstm_training"]
    assert [m.step for m in history] == [row["epoch"] for row in epochs["history"]]

    candidate = _train_ai4i_candidate(tracked)
    lenient = tracked.model_copy(update={"mlops_acceptance": LENIENT})
    report = gate.evaluate_candidate(lenient, "ai4i", candidate)
    assert report["mlflow_run_id"]
    evaluation_run = client.get_run(report["mlflow_run_id"])
    assert evaluation_run.data.tags["predmaint.passed"] == "true"
    assert "candidate_pr_auc" in evaluation_run.data.metrics
    lifecycle.promote(tracked, "ai4i", candidate, actor="t", reason="r")
    tracking.sync_lifecycle(tracked, "ai4i")
    production = tracking.production_from_registry(tracked, "ai4i")
    assert production is not None and production["predmaint_version"] == candidate
    runs = tracking.recent_runs(tracked, limit=20)
    assert {r["role"] for r in runs} >= {"bundle", "evaluation", "lstm", "anomaly_detector"}


def test_tracking_errors_do_not_lose_the_trained_bundle(settings: Settings) -> None:
    unreachable = settings.model_copy(
        update={"mlflow_tracking_uri": "http://127.0.0.1:9", "mlflow_timeout_seconds": 1.0}
    )
    os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "0"
    try:
        entry = train_ai4i_pipeline(
            unreachable,
            classification_config=SMALL_CLASSIFIERS.model_copy(update={"seed": 3}),
            anomaly_config=SMALL_ANOMALY,
            verbose=False,
        )
    finally:
        os.environ.pop("MLFLOW_HTTP_REQUEST_MAX_RETRIES", None)
    assert (
        load_verified_entry(settings.registry_dir, "ai4i", entry.version).version == entry.version
    )
