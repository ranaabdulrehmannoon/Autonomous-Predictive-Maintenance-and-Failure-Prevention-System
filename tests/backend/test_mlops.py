"""MLOps API tests: overview, lifecycle, drift, outcomes, performance, retraining, MLflow.

Tests that read the real production registry use the shared ``client`` fixture;
tests that train candidates, promote, roll back, or run retraining use an
isolated ``mlops_env`` fixture backed by a temporary copy of small trained
models so they never mutate ``ml/artifacts/registry`` in the working tree.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from predmaint.config import Settings as MlSettings
from predmaint.data.loaders import load_ai4i
from predmaint.inference import clear_inference_cache
from predmaint.mlops import lifecycle
from predmaint.mlops.criteria import (
    AcceptanceCriteria,
    ClassificationCriteria,
    DriftThresholds,
    RulCriteria,
)
from predmaint.models.anomaly import AnomalyConfig
from predmaint.models.classification import Ai4iClassificationConfig
from predmaint.models.lstm import LstmConfig
from predmaint.models.regression import CmapssRegressionConfig
from predmaint.pipelines import ai4i as ai4i_pipeline
from predmaint.pipelines import cmapss as cmapss_pipeline
from predmaint.pipelines.config import Ai4iConfig, CmapssConfig
from predmaint.pipelines.training import train_ai4i_pipeline, train_cmapss_pipeline
from predmaint_api.config import ApiSettings
from predmaint_api.db.enums import (
    DriftStatus,
    NotificationType,
    ReadingSource,
    RetrainingOutcome,
    RetrainingStatus,
    UserRole,
)
from predmaint_api.db.models import (
    FailurePrediction,
    Machine,
    MachineType,
    ModelVersion,
    Notification,
    RetrainingRun,
    RulPrediction,
    SensorReading,
)
from predmaint_api.main import bootstrap, create_app
from predmaint_api.ml.gateway import InferenceGateway
from predmaint_api.security import create_access_token
from predmaint_api.services.mlops import MlopsRunner
from predmaint_api.services.mlops_policy import PerformancePolicy, RetrainPolicy
from tests.backend.conftest import API, make_settings
from tests.ml import fake_raw

SMALL_CMAPSS_DATA = CmapssConfig(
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
LENIENT_ACCEPTANCE = AcceptanceCriteria(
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
        max_rmse_increase=0.5,
        max_mae_increase=0.5,
        max_critical_rmse_increase=1.0,
        min_engines=1,
    ),
)


@pytest.fixture(scope="module")
def base_ml_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Small real models trained once per module for fast API lifecycle/retraining tests."""
    root = tmp_path_factory.mktemp("api_mlops_base")
    raw_dir = root / "datasets" / "raw"
    fake_raw.write_ai4i(raw_dir)
    fake_raw.write_cmapss(raw_dir, subsets=("FD001",))
    ml = MlSettings(project_root=root)
    ai4i_pipeline.run(ml, Ai4iConfig(seed=42), force=True)
    cmapss_pipeline.run(ml, SMALL_CMAPSS_DATA, force=True)
    train_ai4i_pipeline(
        ml,
        classification_config=SMALL_CLASSIFIERS,
        anomaly_config=SMALL_ANOMALY,
        verbose=False,
    )
    train_cmapss_pipeline(
        ml,
        "FD001",
        regression_config=SMALL_REGRESSION,
        lstm_config=SMALL_LSTM,
        dataset_config=SMALL_CMAPSS_DATA,
        verbose=False,
    )
    for task in ("ai4i", "cmapss_fd001"):
        lifecycle.init_baseline(ml, task, actor="test", reason="initial production baseline")
    return root


@pytest.fixture
def isolated_ml(
    base_ml_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine: Engine,
    session_factory: sessionmaker[Session],
    gateway: InferenceGateway,
) -> Iterator[MlSettings]:
    from sqlalchemy import text

    root = tmp_path / "ml_project"
    shutil.copytree(base_ml_root, root)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    uri = (tmp_path / "mlruns").resolve().as_uri()
    clear_inference_cache()
    ml = MlSettings(
        project_root=root,
        mlflow_tracking_uri=uri,
        mlops_acceptance=LENIENT_ACCEPTANCE,
        drift_thresholds=DriftThresholds(min_samples=30),
    )
    yield ml
    clear_inference_cache()
    with engine.begin() as connection:
        connection.execute(text('TRUNCATE "model_versions" RESTART IDENTITY CASCADE'))
    bootstrap(session_factory, gateway)


def _headers_for(db: Session, settings: Any, role: UserRole, email: str) -> dict[str, str]:
    from predmaint_api.db.models import User
    from predmaint_api.security import hash_password

    user = User(
        email=email, full_name=role.value.title(), hashed_password=hash_password("pw"), role=role
    )
    db.add(user)
    db.commit()
    token, _ = create_access_token(user_id=user.id, settings=settings)
    return {"Authorization": f"Bearer {token}"}


# --- 1. Overview & RBAC --------------------------------------------------------------


def test_mlops_overview_and_role_permissions(
    client: TestClient,
    as_viewer: dict[str, str],
    as_engineer: dict[str, str],
    as_admin: dict[str, str],
    needs_models: None,
) -> None:
    assert client.get(f"{API}/mlops/overview").status_code == 401

    overview = client.get(f"{API}/mlops/overview", headers=as_viewer)
    assert overview.status_code == 200
    body = overview.json()
    tasks = {t["task"]: t for t in body["tasks"]}
    assert {"ai4i", "cmapss_fd001", "cmapss_fd002", "cmapss_fd003", "cmapss_fd004"} <= set(tasks)
    assert tasks["ai4i"]["production_version"] is not None
    assert "pr_auc" in tasks["ai4i"]["test_metrics"]

    # Viewer cannot evaluate, check drift, record outcomes, promote, or request retraining.
    assert (
        client.post(
            f"{API}/mlops/tasks/ai4i/evaluate",
            json={"version": "a68f9aa2a4f1"},
            headers=as_viewer,
        ).status_code
        == 403
    )
    assert client.post(f"{API}/mlops/drift/check", json={}, headers=as_viewer).status_code == 403
    assert (
        client.post(
            f"{API}/mlops/outcomes",
            json={"failure_prediction_id": 1, "failure_occurred": False},
            headers=as_viewer,
        ).status_code
        == 403
    )

    # Engineer cannot promote, roll back, capture baseline, or trigger retraining.
    assert (
        client.post(
            f"{API}/mlops/tasks/ai4i/promote",
            json={"version": "a68f9aa2a4f1", "reason": "Unauthorized attempt"},
            headers=as_engineer,
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"{API}/mlops/tasks/ai4i/rollback",
            json={"reason": "Unauthorized attempt"},
            headers=as_engineer,
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"{API}/mlops/retraining",
            json={"task": "ai4i", "reason": "Unauthorized attempt"},
            headers=as_engineer,
        ).status_code
        == 403
    )
    assert (
        client.get(f"{API}/mlops/tasks/unknown_task/lifecycle", headers=as_admin).status_code == 404
    )


# --- 2. Model Lifecycle: Candidate Evaluation, Promotion, Rollback & MLflow ----------


def test_lifecycle_evaluate_promote_rollback_and_mlflow_experiments(
    isolated_ml: MlSettings,
    database_url: URL,
    engine: Engine,
    session_factory: sessionmaker[Session],
    db: Session,
) -> None:
    from predmaint.mlops import tracking

    api_settings = make_settings(database_url)
    gateway = InferenceGateway(isolated_ml)
    # Sync model_versions table to the isolated registry.
    db.query(ModelVersion).delete()
    db.commit()
    app = create_app(api_settings, engine=engine, gateway=gateway, run_bootstrap=True)
    tracking.track_registry(isolated_ml)

    viewer = _headers_for(db, api_settings, UserRole.VIEWER, "v@example.com")
    engineer = _headers_for(db, api_settings, UserRole.ENGINEER, "e@example.com")
    admin = _headers_for(db, api_settings, UserRole.ADMIN, "a@example.com")

    with TestClient(app) as local_client:
        baseline = lifecycle.production_version(isolated_ml, "ai4i")
        assert baseline is not None

        # Train a new candidate on disk; production must remain unchanged.
        candidate_entry = train_ai4i_pipeline(
            isolated_ml,
            classification_config=SMALL_CLASSIFIERS.model_copy(update={"seed": 19}),
            anomaly_config=SMALL_ANOMALY,
            verbose=False,
        )
        candidate = candidate_entry.version
        assert candidate != baseline

        # Sync models and verify candidate has stage="candidate" while baseline is_active.
        sync_res = local_client.post(f"{API}/models/sync", headers=admin)
        assert sync_res.status_code == 200
        assert sync_res.json()["active"]["ai4i"] == baseline

        lc = local_client.get(f"{API}/mlops/tasks/ai4i/lifecycle", headers=viewer).json()
        assert lc["production"] == baseline
        stages = {v["version"]: v["stage"] for v in lc["versions"]}
        assert stages == {baseline: "production", candidate: "candidate"}

        # Promoting before evaluation is rejected with 409 Conflict.
        unverified = local_client.post(
            f"{API}/mlops/tasks/ai4i/promote",
            json={"version": candidate, "reason": "Try promoting without evaluation"},
            headers=admin,
        )
        assert unverified.status_code == 409

        # Engineer evaluates the candidate against production.
        eval_res = local_client.post(
            f"{API}/mlops/tasks/ai4i/evaluate",
            json={"version": candidate},
            headers=engineer,
        )
        assert eval_res.status_code == 200
        evaluation = eval_res.json()
        assert evaluation["passed"] is True
        eval_id = evaluation["evaluation_id"]

        fetched_eval = local_client.get(
            f"{API}/mlops/tasks/ai4i/evaluations/{eval_id}", headers=viewer
        )
        assert fetched_eval.status_code == 200
        assert fetched_eval.json()["evaluation_id"] == eval_id

        # Admin promotes the verified candidate to production.
        promoted = local_client.post(
            f"{API}/mlops/tasks/ai4i/promote",
            json={
                "version": candidate,
                "reason": "Verified candidate passes all checks",
                "evaluation_id": eval_id,
            },
            headers=admin,
        )
        assert promoted.status_code == 200
        assert promoted.json()["event"]["version"] == candidate
        assert promoted.json()["event"]["previous"] == baseline
        assert promoted.json()["mlflow_synced"] is True

        # Active model in database and MLflow alias now point to candidate.
        models = local_client.get(f"{API}/models?task=ai4i&active_only=true", headers=viewer).json()
        assert len(models) == 1 and models[0]["version"] == candidate
        assert models[0]["stage"] == "production"

        # Admin rolls back to the previous production version.
        rolled_back = local_client.post(
            f"{API}/mlops/tasks/ai4i/rollback",
            json={"reason": "Verify rollback restores baseline"},
            headers=admin,
        )
        assert rolled_back.status_code == 200
        assert rolled_back.json()["event"]["version"] == baseline
        assert rolled_back.json()["event"]["action"] == "rollback"

        # MLflow status and experiment runs are exposed via the API.
        mlf = local_client.get(f"{API}/mlops/mlflow", headers=viewer)
        assert mlf.status_code == 200
        assert mlf.json()["configured"] is True

        runs = local_client.get(f"{API}/mlops/experiments?task=ai4i&limit=20", headers=viewer)
        assert runs.status_code == 200
        roles = {r["role"] for r in runs.json()}
        assert {"bundle", "anomaly_detector", "evaluation"} <= roles

        # Lifecycle notifications were sent to staff.
        notifs = db.scalars(
            select(Notification).where(Notification.type == NotificationType.MODEL_LIFECYCLE)
        ).all()
        assert len(notifs) >= 2


# --- 3. Data Drift Monitoring & Auxiliary Channel Baselines --------------------------


def test_drift_check_no_drift_vs_drifted_and_auxiliary_baseline(
    isolated_ml: MlSettings,
    database_url: URL,
    engine: Engine,
    db: Session,
) -> None:
    api_settings = make_settings(
        database_url,
        mlops_retrain_policy=RetrainPolicy(
            auto_retrain=False,
            min_drifted_features=2,
            consecutive_reports=2,
            min_new_labels=5,
        ),
    )
    gateway = InferenceGateway(isolated_ml)
    db.query(ModelVersion).delete()
    db.commit()
    app = create_app(api_settings, engine=engine, gateway=gateway, run_bootstrap=True)
    engineer = _headers_for(db, api_settings, UserRole.ENGINEER, "eng@example.com")
    admin = _headers_for(db, api_settings, UserRole.ADMIN, "adm@example.com")

    cnc_type = db.scalar(select(MachineType).where(MachineType.code == "cnc_milling_machine"))
    assert cnc_type is not None
    machine = Machine(asset_tag="CNC-DRIFT-01", name="Drift Machine", machine_type_id=cnc_type.id)
    db.add(machine)
    db.commit()

    # Seed 200 readings sampled from the training distribution + steady vibration/pressure.
    raw = load_ai4i(isolated_ml.raw_dir).sample(n=200, random_state=42)
    rng = np.random.default_rng(42)
    now = datetime.now(UTC)
    for idx, row in enumerate(raw.to_dict(orient="records")):
        db.add(
            SensorReading(
                machine_id=machine.id,
                recorded_at=now - timedelta(minutes=200 - idx),
                source=ReadingSource.SENSOR,
                values={
                    "type": str(row["type"]),
                    "air_temperature_k": float(row["air_temperature_k"]),
                    "process_temperature_k": float(row["process_temperature_k"]),
                    "rotational_speed_rpm": float(row["rotational_speed_rpm"]),
                    "torque_nm": float(row["torque_nm"]),
                    "tool_wear_min": float(row["tool_wear_min"]),
                    "vibration_mm_s": float(rng.normal(2.2, 0.15)),
                    "pressure_bar": float(rng.normal(6.0, 0.1)),
                },
            )
        )
    db.commit()

    with TestClient(app) as local_client:
        # 1. No-drift check against training reference.
        res_ok = local_client.post(
            f"{API}/mlops/drift/check",
            json={"scope": "ai4i", "window_hours": 24},
            headers=engineer,
        )
        assert res_ok.status_code == 201
        (report_ok,) = res_ok.json()
        assert report_ok["status"] == DriftStatus.OK.value
        assert report_ok["drifted_features"] == []
        assert report_ok["auxiliary"]["status"] == "no_baseline"

        # 2. Capture production baseline for auxiliary channels (vibration_mm_s, pressure_bar).
        base_res = local_client.post(
            f"{API}/mlops/drift/baseline",
            json={"scope": "ai4i", "window_hours": 24},
            headers=admin,
        )
        assert base_res.status_code == 201
        assert set(base_res.json()["channels"]) == {"pressure_bar", "vibration_mm_s"}

        # 3. Replace readings with heavily shifted temperature, torque, and vibration.
        db.query(SensorReading).delete()
        for idx in range(60):
            db.add(
                SensorReading(
                    machine_id=machine.id,
                    recorded_at=now - timedelta(minutes=60 - idx),
                    source=ReadingSource.SENSOR,
                    values={
                        "type": "H",
                        "air_temperature_k": float(rng.normal(312.0, 1.0)),
                        "process_temperature_k": float(rng.normal(323.0, 1.0)),
                        "rotational_speed_rpm": float(rng.normal(1250.0, 40.0)),
                        "torque_nm": float(rng.normal(62.0, 3.0)),
                        "tool_wear_min": float(rng.integers(180, 240)),
                        "vibration_mm_s": float(rng.normal(6.5, 0.3)),
                        "pressure_bar": float(rng.normal(6.0, 0.1)),
                    },
                )
            )
        db.commit()

        res_drift = local_client.post(
            f"{API}/mlops/drift/check",
            json={"scope": "ai4i", "window_hours": 24},
            headers=engineer,
        )
        assert res_drift.status_code == 201
        (report_drift,) = res_drift.json()
        assert report_drift["status"] == DriftStatus.DRIFT.value
        assert {"air_temperature_k", "process_temperature_k", "torque_nm"} <= set(
            report_drift["drifted_features"]
        )
        assert report_drift["auxiliary"]["status"] == DriftStatus.DRIFT.value
        assert "vibration_mm_s" in report_drift["auxiliary"]["drifted_features"]

        # Verify drift history and latest endpoints.
        latest = local_client.get(f"{API}/mlops/drift/latest", headers=engineer).json()
        assert any(r["scope"] == "ai4i" and r["id"] == report_drift["id"] for r in latest)
        history = local_client.get(f"{API}/mlops/drift?scope=ai4i", headers=engineer).json()
        assert history["total"] == 2
        detail = local_client.get(
            f"{API}/mlops/drift/{report_drift['id']}", headers=engineer
        ).json()
        assert detail["features"]["air_temperature_k"]["psi"] > 0.25


# --- 4. Ground-Truth Outcomes & Model Performance Monitoring -------------------------


def test_outcomes_and_performance_distinguish_drift_from_ground_truth(
    isolated_ml: MlSettings,
    database_url: URL,
    engine: Engine,
    db: Session,
) -> None:
    api_settings = make_settings(
        database_url,
        mlops_performance=PerformancePolicy(
            min_labels=6,
            min_failures=2,
            max_recall_drop=0.10,
            max_precision_drop=0.15,
            min_rul_points=4,
            max_rul_mae_increase=0.25,
        ),
    )

    gateway = InferenceGateway(isolated_ml)
    db.query(ModelVersion).delete()
    db.commit()
    app = create_app(api_settings, engine=engine, gateway=gateway, run_bootstrap=True)
    bootstrap(app.state.session_factory, gateway)
    engineer = _headers_for(db, api_settings, UserRole.ENGINEER, "eng2@example.com")

    cnc_type = db.scalar(select(MachineType).where(MachineType.code == "cnc_milling_machine"))
    eng_type = db.scalar(select(MachineType).where(MachineType.code == "turbofan_fd001"))
    assert cnc_type is not None and eng_type is not None
    cnc = Machine(asset_tag="CNC-PERF-01", name="Perf CNC", machine_type_id=cnc_type.id)
    turbo = Machine(asset_tag="ENG-PERF-01", name="Perf Engine", machine_type_id=eng_type.id)
    db.add_all([cnc, turbo])
    db.commit()

    ai4i_mv = db.scalar(
        select(ModelVersion).where(ModelVersion.task == "ai4i", ModelVersion.is_active)
    )
    fd001_mv = db.scalar(
        select(ModelVersion).where(ModelVersion.task == "cmapss_fd001", ModelVersion.is_active)
    )
    assert ai4i_mv is not None and fd001_mv is not None

    with TestClient(app) as local_client:
        # Create 2 predictions and record outcomes -> insufficient ground truth (< 6 labels).
        preds: list[FailurePrediction] = []
        for idx in range(6):
            reading = SensorReading(
                machine_id=cnc.id,
                recorded_at=datetime.now(UTC),
                source=ReadingSource.SENSOR,
                values={
                    "type": "M",
                    "air_temperature_k": 300.0 + idx * 0.2,
                    "process_temperature_k": 310.0 + idx * 0.2,
                    "rotational_speed_rpm": 1500.0,
                    "torque_nm": 45.0,
                    "tool_wear_min": 50.0 + idx,
                },
            )
            db.add(reading)
            db.flush()
            pred = FailurePrediction(
                machine_id=cnc.id,
                sensor_reading_id=reading.id,
                model_version_id=ai4i_mv.id,
                failure_probability=0.8 if idx == 0 else 0.1,
                decision_threshold=0.5,
                is_failure_predicted=(idx == 0),
                risk_level="critical" if idx == 0 else "healthy",
                model_family="random_forest",
                top_factors=[],
            )
            db.add(pred)
            db.flush()
            preds.append(pred)
        db.commit()

        # Record first 2 outcomes via API.
        for i in range(2):
            out_res = local_client.post(
                f"{API}/mlops/outcomes",
                json={
                    "failure_prediction_id": preds[i].id,
                    "failure_occurred": True,
                    "failure_mode": "osf",
                    "notes": "Confirmed overstrain failure",
                },
                headers=engineer,
            )
            assert out_res.status_code == 201
        # Duplicate outcome for same prediction -> 409 Conflict.
        dup = local_client.post(
            f"{API}/mlops/outcomes",
            json={"failure_prediction_id": preds[0].id, "failure_occurred": True},
            headers=engineer,
        )
        assert dup.status_code == 409
        # Giving failure_mode when failure_occurred=False -> 422 InvalidInputError.
        bad_mode = local_client.post(
            f"{API}/mlops/outcomes",
            json={
                "failure_prediction_id": preds[2].id,
                "failure_occurred": False,
                "failure_mode": "twf",
            },
            headers=engineer,
        )
        assert bad_mode.status_code == 422

        perf_early = local_client.get(f"{API}/mlops/performance", headers=engineer).json()
        (clf_early,) = perf_early["classification"]
        assert clf_early["status"] == "insufficient_ground_truth"
        assert clf_early["degraded"] is None

        # Record remaining 4 outcomes (one more missed failure, three true negatives):
        # 6 labels, 3 failures, 1 TP, 2 FN (recall = 0.3333).
        local_client.post(
            f"{API}/mlops/outcomes",
            json={
                "failure_prediction_id": preds[2].id,
                "failure_occurred": True,
                "failure_mode": "twf",
            },
            headers=engineer,
        )
        for i in range(3, 6):
            local_client.post(
                f"{API}/mlops/outcomes",
                json={"failure_prediction_id": preds[i].id, "failure_occurred": False},
                headers=engineer,
            )

        # Also add 4 held-out C-MAPSS RUL predictions with replay ground truth.
        dataset = cmapss_pipeline.load_processed(
            isolated_ml, "FD001", str(fd001_mv.dataset_version)
        )
        val_unit = int(dataset.metadata["splits"]["val_units"][0])
        for cycle in range(1, 5):
            r = SensorReading(
                machine_id=turbo.id,
                cycle=cycle,
                recorded_at=datetime.now(UTC),
                source=ReadingSource.DATASET_REPLAY,
                values={"op_setting_1": 0.0, "op_setting_2": 0.0, "op_setting_3": 100.0},
                context={"replay": {"unit": val_unit, "true_rul": 30}},
            )
            db.add(r)
            db.flush()
            db.add(
                RulPrediction(
                    machine_id=turbo.id,
                    sensor_reading_id=r.id,
                    model_version_id=fd001_mv.id,
                    subset="FD001",
                    observed_cycles=cycle,
                    predicted_rul_cycles=32.0,
                    rul_upper_cap=40,
                    risk_level="healthy",
                    model_family="lstm",
                    top_factors=[],
                )
            )
        db.commit()

        perf = local_client.get(f"{API}/mlops/performance", headers=engineer).json()
        (clf_perf,) = perf["classification"]
        assert clf_perf["status"] == "evaluated"
        assert clf_perf["labels"] == 6 and clf_perf["failures"] == 3
        assert clf_perf["true_positives"] == 1 and clf_perf["false_negatives"] == 2
        assert clf_perf["recall"] == pytest.approx(0.3333, abs=1e-3)
        assert clf_perf["degraded"] is True

        (rul_perf,) = perf["rul"]
        assert rul_perf["status"] == "evaluated"
        assert rul_perf["held_out_points"] == 4
        assert rul_perf["held_out_mae"] == pytest.approx(2.0)

        outcomes_page = local_client.get(
            f"{API}/mlops/outcomes?machine_id={cnc.id}", headers=engineer
        ).json()
        assert outcomes_page["total"] == 6


# --- 5. Retraining Pipeline: Accepted, Rejected & Production Inference Continuity ----


def test_retraining_pipeline_accepts_good_candidate_and_rejects_underperforming_candidate(
    isolated_ml: MlSettings,
    database_url: URL,
    engine: Engine,
    session_factory: sessionmaker[Session],
    db: Session,
) -> None:
    api_settings = make_settings(
        database_url,
        mlops_retrain_policy=RetrainPolicy(
            auto_retrain=False,
            min_new_labels=5,
            min_failures=1,
            min_non_failures=1,
        ),
    )

    gateway = InferenceGateway(isolated_ml)
    db.query(ModelVersion).delete()
    db.commit()
    app = create_app(api_settings, engine=engine, gateway=gateway, run_bootstrap=True)
    bootstrap(app.state.session_factory, gateway)
    engineer = _headers_for(db, api_settings, UserRole.ENGINEER, "eng3@example.com")
    admin = _headers_for(db, api_settings, UserRole.ADMIN, "adm3@example.com")

    cnc_type = db.scalar(select(MachineType).where(MachineType.code == "cnc_milling_machine"))
    assert cnc_type is not None
    cnc = Machine(asset_tag="CNC-RET-01", name="Retrain CNC", machine_type_id=cnc_type.id)
    db.add(cnc)
    db.commit()

    ai4i_mv = db.scalar(
        select(ModelVersion).where(ModelVersion.task == "ai4i", ModelVersion.is_active)
    )
    assert ai4i_mv is not None
    baseline_ai4i = ai4i_mv.version
    baseline_fd001 = lifecycle.production_version(isolated_ml, "cmapss_fd001")

    # Seed 12 valid labelled production outcomes so retraining builds a supplementary snapshot.
    rng = np.random.default_rng(99)
    for i in range(12):
        failure = i % 3 == 0
        reading = SensorReading(
            machine_id=cnc.id,
            recorded_at=datetime.now(UTC),
            source=ReadingSource.SENSOR,
            values={
                "type": "L",
                "air_temperature_k": round(float(rng.normal(302.0, 1.0)), 3),
                "process_temperature_k": round(float(rng.normal(312.0, 1.0)), 3),
                "rotational_speed_rpm": round(float(rng.normal(1480.0, 40.0)), 2),
                "torque_nm": round(float(rng.normal(58.0 if failure else 40.0, 2.5)), 3),
                "tool_wear_min": float(rng.integers(10, 220)),
            },
        )
        db.add(reading)
        db.flush()
        pred = FailurePrediction(
            machine_id=cnc.id,
            sensor_reading_id=reading.id,
            model_version_id=ai4i_mv.id,
            failure_probability=0.7 if failure else 0.1,
            decision_threshold=0.5,
            is_failure_predicted=failure,
            risk_level="critical" if failure else "healthy",
            model_family="random_forest",
            top_factors=[],
        )
        db.add(pred)
        db.flush()

    db.commit()
    preds = db.scalars(select(FailurePrediction).order_by(FailurePrediction.id)).all()

    with TestClient(app) as local_client:
        for idx, p in enumerate(preds):
            failure = idx % 3 == 0
            local_client.post(
                f"{API}/mlops/outcomes",
                json={
                    "failure_prediction_id": p.id,
                    "failure_occurred": failure,
                    "failure_mode": "osf" if failure else None,
                },
                headers=engineer,
            )

        # 1. Queue an AI4I retraining run and verify a duplicate active run is rejected (409).
        queued = local_client.post(
            f"{API}/mlops/retraining",
            json={
                "task": "ai4i",
                "reason": "Incorporate 12 newly labelled production outcomes",
                "include_labels": True,
                "run_now": False,
            },
            headers=admin,
        )
        assert queued.status_code == 201
        run_id = queued.json()["id"]
        assert queued.json()["status"] == RetrainingStatus.QUEUED.value
        assert queued.json()["snapshot_id"] is not None
        assert queued.json()["data_validation"]["passed"] is True

        dup_run = local_client.post(
            f"{API}/mlops/retraining",
            json={"task": "ai4i", "reason": "Duplicate while queued"},
            headers=admin,
        )
        assert dup_run.status_code == 409

        # Production inference works normally while candidate retraining is queued/evaluated.
        infer = local_client.post(
            f"{API}/machines/{cnc.id}/predictions/failure",
            json={
                "type": "M",
                "air_temperature_k": 300.1,
                "process_temperature_k": 310.2,
                "rotational_speed_rpm": 1500.0,
                "torque_nm": 40.0,
                "tool_wear_min": 30.0,
            },
            headers=engineer,
        )
        assert infer.status_code == 201
        assert infer.json()["model_version"]["version"] == baseline_ai4i

        # Execute the queued AI4I retraining run via MlopsRunner.
        runner = MlopsRunner(session_factory, api_settings, gateway)
        completed_ids = runner.run_pending_retraining()
        assert completed_ids == [run_id]

        done = local_client.get(f"{API}/mlops/retraining/{run_id}", headers=engineer).json()
        assert done["status"] == RetrainingStatus.COMPLETED.value
        assert done["outcome"] == RetrainingOutcome.ACCEPTED.value
        assert done["candidate_version"] != baseline_ai4i
        assert done["evaluation_id"] is not None
        assert "trained" in done["log_tail"]
        # Since auto_promote is False, baseline stays in production until promoted.
        assert lifecycle.production_version(isolated_ml, "ai4i") == baseline_ai4i

        # 2. Request & run an underperforming C-MAPSS candidate (run_now=True) -> rejected!
        isolated_ml.mlops_acceptance = AcceptanceCriteria(
            rul=RulCriteria(
                max_rmse=25.0,
                max_rmse_increase=0.01,
                max_mae_increase=0.01,
                max_critical_rmse_increase=0.01,
                min_engines=1,
            ),
        )
        weak_overrides = {
            "regression": {
                "rf_n_estimators": 10,
                "rf_max_depth": 2,
                "xgb_n_estimators": 10,
                "xgb_max_depth": 2,
                "xgb_learning_rate": 0.001,
            },
            "lstm": {"epochs": 1, "hidden_size": 8, "learning_rate": 1e-5},
        }
        rejected_res = local_client.post(
            f"{API}/mlops/retraining",
            json={
                "task": "cmapss_fd001",
                "reason": "Test candidate rejection when error increases",
                "overrides": weak_overrides,
                "run_now": True,
            },
            headers=admin,
        )
        assert rejected_res.status_code == 201
        rejected = rejected_res.json()
        assert rejected["status"] == RetrainingStatus.COMPLETED.value
        assert rejected["outcome"] == RetrainingOutcome.REJECTED.value
        assert lifecycle.production_version(isolated_ml, "cmapss_fd001") == baseline_fd001

        # 3. Verify timed-out running jobs are expired cleanly.
        stale = RetrainingRun(
            task="ai4i",
            trigger="manual",
            status=RetrainingStatus.RUNNING,
            reason="Simulated crashed worker",
            started_at=datetime.now(UTC) - timedelta(hours=10),
        )
        db.add(stale)
        db.commit()
        runner.run_pending_retraining()
        db.refresh(stale)
        assert stale.status == RetrainingStatus.FAILED
        assert "Timed out" in (stale.error or "")

        history = local_client.get(f"{API}/mlops/retraining", headers=engineer).json()
        assert history["total"] == 3


def test_mlflow_link_uses_the_browser_address(
    settings: ApiSettings, gateway: InferenceGateway, db: Session
) -> None:
    """Inside Docker the tracking URI is http://mlflow:5000; the dashboard must link elsewhere."""
    from predmaint_api.services.base import RequestContext
    from predmaint_api.services.mlops import MlopsService

    public = settings.model_copy(update={"mlops_mlflow_ui_url": "http://localhost:5000"})
    status = MlopsService(db, public, gateway, RequestContext()).mlflow_status()
    assert status["ui_url"] == "http://localhost:5000"
