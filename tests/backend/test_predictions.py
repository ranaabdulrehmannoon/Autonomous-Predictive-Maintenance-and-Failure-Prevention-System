"""Model inference through the API with the real trained models, and its persistence."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

from predmaint.inference import predict_failure_probability, predict_remaining_useful_life
from predmaint_api.db.models import (
    AnomalyEvent,
    FailurePrediction,
    Machine,
    MachineHealthAssessment,
    MaintenanceTicket,
    ModelVersion,
    Notification,
    RulPrediction,
    SensorReading,
)
from predmaint_api.main import create_app
from predmaint_api.ml.gateway import InferenceGateway
from predmaint_api.services.maintenance import MaintenanceService

from .conftest import API, NORMAL_SNAPSHOT, RISKY_SNAPSHOT, MachineFactory, make_settings

pytestmark = [pytest.mark.models, pytest.mark.usefixtures("needs_models")]

Headers = dict[str, str]
Cycles = Callable[[int, int], list[dict[str, Any]]]
ALL_TABLES = (
    SensorReading, FailurePrediction, AnomalyEvent, RulPrediction,
    MachineHealthAssessment, MaintenanceTicket, Notification,
)  # fmt: skip


def count(db: Session, model: type) -> int:
    return int(db.scalar(select(func.count()).select_from(model)) or 0)


@pytest.fixture
def mill(make_machine: MachineFactory) -> dict[str, Any]:
    return make_machine(asset_tag="CNC-001")


@pytest.fixture
def turbofan(make_machine: MachineFactory) -> dict[str, Any]:
    return make_machine("turbofan_fd001", asset_tag="ENG-001")


# --- failure prediction ------------------------------------------------------------


def test_failure_prediction_matches_the_ml_engine_and_is_persisted(
    client: TestClient,
    mill: dict[str, Any],
    as_engineer: Headers,
    db: Session,
    gateway: InferenceGateway,
) -> None:
    url = f"{API}/machines/{mill['id']}/predictions/failure"

    risky = client.post(url, json=RISKY_SNAPSHOT, headers=as_engineer)
    normal = client.post(url, json=NORMAL_SNAPSHOT, headers=as_engineer)

    assert risky.status_code == normal.status_code == 201
    risky_body, normal_body = risky.json(), normal.json()
    # The API returns exactly what the inference engine computes for the same input.
    direct = predict_failure_probability(RISKY_SNAPSHOT, settings=gateway.settings)
    assert risky_body["failure_probability"] == direct.failure_probability
    assert risky_body["decision_threshold"] == direct.decision_threshold
    assert risky_body["model_family"] == direct.model_family
    assert risky_body["model_version"]["version"] == direct.model_version
    assert risky_body["top_factors"] == [f.model_dump() for f in direct.top_factors]

    assert risky_body["is_failure_predicted"] is True
    assert risky_body["risk_level"] in ("high", "critical")
    assert normal_body["is_failure_predicted"] is False
    assert normal_body["risk_level"] == "healthy"
    assert risky_body["failure_probability"] > 0.5 > normal_body["failure_probability"]
    assert risky_body["note"] and risky_body["input_warnings"] == []

    row = db.get(FailurePrediction, risky_body["id"])
    assert row is not None
    assert row.machine_id == mill["id"]
    assert row.failure_probability == risky_body["failure_probability"]
    assert row.model_version.task == "ai4i" and row.model_version.is_active
    assert row.requested_by_id is not None and row.created_at.tzinfo is not None
    reading = db.get(SensorReading, row.sensor_reading_id)
    assert reading is not None
    assert reading.values == RISKY_SNAPSHOT  # the exact input is kept with the result
    assert (count(db, FailurePrediction), count(db, SensorReading)) == (2, 2)
    # A single prediction is not an assessment: no ticket, machine risk untouched.
    assert count(db, MaintenanceTicket) == 0
    assert db.get(Machine, mill["id"]).current_risk_level is None  # type: ignore[union-attr]


def test_inputs_outside_the_training_range_are_flagged(
    client: TestClient, mill: dict[str, Any], as_engineer: Headers
) -> None:
    extreme = {**NORMAL_SNAPSHOT, "rotational_speed_rpm": 5000, "tool_wear_min": 400}

    response = client.post(
        f"{API}/machines/{mill['id']}/predictions/failure", json=extreme, headers=as_engineer
    )

    assert response.status_code == 201
    warnings = response.json()["input_warnings"]
    assert len(warnings) == 2
    assert warnings[0].startswith(
        "rotational_speed_rpm = 5000 is outside the range seen in training"
    )
    assert "extrapolation" in warnings[1]


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"torque_nm": None}, "torque_nm"),
        ({"torque_nm": "strong"}, "torque_nm"),
        ({"torque_nm": -5}, "torque_nm"),
        ({"rotational_speed_rpm": 0}, "rotational_speed_rpm"),
        ({"air_temperature_k": 25.0}, "air_temperature_k"),
        ({"type": "Z"}, "type"),
        ({"machine_failure": 1}, "machine_failure"),  # a label is not an input
        ({"recorded_at": "yesterday"}, "recorded_at"),
    ],
)
def test_invalid_sensor_input_is_rejected_and_nothing_is_stored(
    client: TestClient,
    mill: dict[str, Any],
    as_engineer: Headers,
    db: Session,
    change: dict[str, Any],
    field: str,
) -> None:
    for kind in ("failure", "anomaly"):
        response = client.post(
            f"{API}/machines/{mill['id']}/predictions/{kind}",
            json={**NORMAL_SNAPSHOT, **change},
            headers=as_engineer,
        )
        assert response.status_code == 422, response.text
        assert any(d["field"] == field for d in response.json()["error"]["details"])
    missing = {k: v for k, v in NORMAL_SNAPSHOT.items() if k != "tool_wear_min"}
    url = f"{API}/machines/{mill['id']}/predictions/failure"
    assert client.post(url, json=missing, headers=as_engineer).status_code == 422
    assert client.post(url, content=b"{not json", headers=as_engineer).status_code == 422
    assert all(count(db, table) == 0 for table in ALL_TABLES)


# --- anomaly detection -------------------------------------------------------------


def test_anomaly_detection_is_persisted_and_filterable(
    client: TestClient, mill: dict[str, Any], as_engineer: Headers, db: Session
) -> None:
    url = f"{API}/machines/{mill['id']}/predictions/anomaly"

    unusual = client.post(url, json=RISKY_SNAPSHOT, headers=as_engineer).json()
    ordinary = client.post(url, json=NORMAL_SNAPSHOT, headers=as_engineer).json()

    assert unusual["is_anomaly"] is True and ordinary["is_anomaly"] is False
    assert unusual["anomaly_score"] > unusual["anomaly_threshold"] > ordinary["anomaly_score"]
    assert 0 <= ordinary["anomaly_score"] <= unusual["anomaly_score"] <= 1
    assert len(unusual["top_deviating_features"]) == 5
    assert "not automatically a breakdown" in unusual["note"]
    row = db.get(AnomalyEvent, unusual["id"])
    assert row is not None and row.is_anomaly and row.anomaly_score == unusual["anomaly_score"]

    history = f"{API}/predictions/anomaly"
    only_anomalies = client.get(f"{history}?is_anomaly=true", headers=as_engineer).json()
    assert [e["id"] for e in only_anomalies["items"]] == [unusual["id"]]
    by_score = client.get(f"{history}?sort=anomaly_score", headers=as_engineer).json()
    assert [e["id"] for e in by_score["items"]] == [ordinary["id"], unusual["id"]]


# --- remaining useful life ---------------------------------------------------------


def test_rul_prediction_from_submitted_cycles(
    client: TestClient,
    turbofan: dict[str, Any],
    as_engineer: Headers,
    db: Session,
    engine_cycles: Cycles,
    gateway: InferenceGateway,
) -> None:
    cycles = engine_cycles(1, 80)

    response = client.post(
        f"{API}/machines/{turbofan['id']}/predictions/rul",
        json={"cycles": cycles},
        headers=as_engineer,
    )

    assert response.status_code == 201, response.text
    body = response.json()
    records = [
        {
            "time_cycles": c["cycle"],
            "op_setting_1": c["op_setting_1"],
            "op_setting_2": c["op_setting_2"],
            "op_setting_3": c["op_setting_3"],
            **c["sensors"],
        }
        for c in cycles
    ]
    direct = predict_remaining_useful_life(records, subset="FD001", settings=gateway.settings)
    assert body["predicted_rul_cycles"] == direct.predicted_rul_cycles
    assert (body["subset"], body["observed_cycles"]) == ("FD001", 80)
    assert 0 <= body["predicted_rul_cycles"] <= body["rul_upper_cap"] == 125
    assert body["model_version"]["task"] == "cmapss_fd001"
    # Engine 1 really fails at cycle 192, so 112 cycles remain at cycle 80.
    assert body["predicted_rul_cycles"] == pytest.approx(112, abs=30)

    row = db.get(RulPrediction, body["id"])
    assert row is not None and row.predicted_rul_cycles == body["predicted_rul_cycles"]
    last_reading = db.get(SensorReading, row.sensor_reading_id)
    assert last_reading is not None and last_reading.cycle == 80
    assert count(db, SensorReading) == 80


def test_rul_uses_the_complete_stored_history_and_falls_as_the_engine_wears(
    client: TestClient, turbofan: dict[str, Any], as_engineer: Headers, engine_cycles: Cycles
) -> None:
    base = f"{API}/machines/{turbofan['id']}"
    stored = client.post(
        f"{base}/sensor-readings", json={"cycles": engine_cycles(1, 60)}, headers=as_engineer
    )
    assert stored.status_code == 201

    from_storage = client.post(f"{base}/predictions/rul", json={}, headers=as_engineer).json()
    later = client.post(
        f"{base}/predictions/rul", json={"cycles": engine_cycles(61, 150)}, headers=as_engineer
    ).json()
    at_failure = client.post(
        f"{base}/predictions/rul", json={"cycles": engine_cycles(151, 192)}, headers=as_engineer
    ).json()

    assert [p["observed_cycles"] for p in (from_storage, later, at_failure)] == [60, 150, 192]
    assert (
        from_storage["predicted_rul_cycles"]
        > later["predicted_rul_cycles"]
        > at_failure["predicted_rul_cycles"]
    )
    assert at_failure["predicted_rul_cycles"] < 20
    assert at_failure["risk_level"] == "critical" and from_storage["risk_level"] == "healthy"

    history = client.get(
        f"{API}/predictions/rul?machine_id={turbofan['id']}&sort=predicted_rul_cycles",
        headers=as_engineer,
    ).json()
    assert [p["id"] for p in history["items"]] == [
        at_failure["id"],
        later["id"],
        from_storage["id"],
    ]
    critical = client.get(f"{API}/predictions/rul?risk_level=critical", headers=as_engineer).json()
    assert [p["id"] for p in critical["items"]] == [at_failure["id"]]


def test_rul_request_problems(
    client: TestClient,
    turbofan: dict[str, Any],
    as_engineer: Headers,
    engine_cycles: Cycles,
    db: Session,
) -> None:
    url = f"{API}/machines/{turbofan['id']}/predictions/rul"

    no_history = client.post(url, json={}, headers=as_engineer)
    assert no_history.status_code == 422
    assert "no stored cycles" in no_history.json()["error"]["message"]

    # The model needs sensors that this request leaves out: rejected by the engine.
    cycles = engine_cycles(1, 5)
    for cycle in cycles:
        del cycle["sensors"]["sensor_11"]
    missing_sensor = client.post(url, json={"cycles": cycles}, headers=as_engineer)
    assert missing_sensor.status_code == 422
    assert "sensor_11" in missing_sensor.json()["error"]["message"]
    # ...and the cycles it came with were rolled back, not half-stored.
    assert count(db, SensorReading) == 0 and count(db, RulPrediction) == 0

    not_continuous = client.post(url, json={"cycles": engine_cycles(10, 12)}, headers=as_engineer)
    assert not_continuous.status_code == 409
    assert client.post(url, json={"cycles": []}, headers=as_engineer).status_code == 422


def test_an_operating_condition_unseen_in_training_is_rejected(
    client: TestClient, turbofan: dict[str, Any], as_engineer: Headers, engine_cycles: Cycles
) -> None:
    cycles = engine_cycles(1, 3)
    cycles[1]["op_setting_1"] = 42.0  # an FD002/FD004 flight regime, not an FD001 one

    response = client.post(
        f"{API}/machines/{turbofan['id']}/predictions/rul",
        json={"cycles": cycles},
        headers=as_engineer,
    )

    assert response.status_code == 422
    assert "not seen during fit" in response.json()["error"]["message"]


# --- machine type and state rules --------------------------------------------------


def test_models_only_run_for_matching_machine_types(
    client: TestClient,
    mill: dict[str, Any],
    turbofan: dict[str, Any],
    as_engineer: Headers,
    engine_cycles: Cycles,
    db: Session,
) -> None:
    attempts = [
        (turbofan, "predictions/failure", NORMAL_SNAPSHOT, 409),
        (turbofan, "predictions/anomaly", NORMAL_SNAPSHOT, 409),
        (mill, "predictions/rul", {"cycles": engine_cycles(1, 2)}, 409),
        (turbofan, "health-assessments", {"snapshot": NORMAL_SNAPSHOT}, 422),
        (mill, "health-assessments", {"cycles": engine_cycles(1, 2)}, 422),
        (mill, "health-assessments", {}, 422),
    ]
    for machine, path, body, expected in attempts:
        response = client.post(
            f"{API}/machines/{machine['id']}/{path}", json=body, headers=as_engineer
        )
        assert response.status_code == expected, (path, response.text)
    assert all(count(db, table) == 0 for table in ALL_TABLES)


def test_predictions_need_an_existing_active_machine(
    client: TestClient, mill: dict[str, Any], as_engineer: Headers, as_admin: Headers
) -> None:
    missing = client.post(
        f"{API}/machines/99999/predictions/failure", json=NORMAL_SNAPSHOT, headers=as_engineer
    )
    assert missing.status_code == 404

    client.post(f"{API}/machines/{mill['id']}/deactivate", headers=as_admin)
    for path, body in (
        ("predictions/failure", NORMAL_SNAPSHOT),
        ("predictions/anomaly", NORMAL_SNAPSHOT),
        ("health-assessments", {"snapshot": NORMAL_SNAPSHOT}),
    ):
        response = client.post(
            f"{API}/machines/{mill['id']}/{path}", json=body, headers=as_engineer
        )
        assert response.status_code == 409, path
        assert "deactivated" in response.json()["error"]["message"]


def test_prediction_requests_are_rate_limited_per_user(
    database_url: URL,
    engine: Any,
    app: FastAPI,
    mill: dict[str, Any],
    as_engineer: Headers,
    as_admin: Headers,
) -> None:
    limited = create_app(
        make_settings(database_url, prediction_rate_limit_per_minute=2),
        engine=engine,
        gateway=app.state.gateway,
        run_bootstrap=False,
    )
    client = TestClient(limited)
    url = f"{API}/machines/{mill['id']}/predictions/anomaly"

    statuses = [
        client.post(url, json=NORMAL_SNAPSHOT, headers=as_engineer).status_code for _ in range(3)
    ]

    assert statuses == [201, 201, 429]
    # The limit is per user: another user is unaffected.
    assert client.post(url, json=NORMAL_SNAPSHOT, headers=as_admin).status_code == 201


# --- health assessment and automatic tickets ---------------------------------------


def test_healthy_assessment_updates_the_machine_and_opens_no_ticket(
    client: TestClient, mill: dict[str, Any], as_engineer: Headers, db: Session
) -> None:
    response = client.post(
        f"{API}/machines/{mill['id']}/health-assessments",
        json={"snapshot": NORMAL_SNAPSHOT},
        headers=as_engineer,
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert (body["mode"], body["overall_risk_level"]) == ("ai4i_snapshot", "healthy")
    assert body["ticket"] is None
    assert body["rul_prediction"] is None
    assert body["failure_prediction"]["health_assessment_id"] == body["id"]
    assert body["anomaly_event"]["health_assessment_id"] == body["id"]
    assert (
        body["failure_prediction"]["sensor_reading_id"]
        == body["anomaly_event"]["sensor_reading_id"]
    )
    assert body["recommended_action"].startswith("NORMAL OPERATION")

    machine = client.get(f"{API}/machines/{mill['id']}", headers=as_engineer).json()
    assert machine["current_risk_level"] == "healthy" and machine["last_assessed_at"] is not None
    assert (count(db, MachineHealthAssessment), count(db, SensorReading)) == (1, 1)
    assert (count(db, MaintenanceTicket), count(db, Notification)) == (0, 0)
    fetched = client.get(f"{API}/health-assessments/{body['id']}", headers=as_engineer)
    assert fetched.status_code == 200 and fetched.json()["id"] == body["id"]
    assert client.get(f"{API}/health-assessments/99999", headers=as_engineer).status_code == 404


def test_risky_assessment_opens_one_automatic_ticket_and_notifies_staff(
    client: TestClient,
    mill: dict[str, Any],
    as_engineer: Headers,
    as_admin: Headers,
    as_viewer: Headers,
    db: Session,
) -> None:
    url = f"{API}/machines/{mill['id']}/health-assessments"

    first = client.post(url, json={"snapshot": RISKY_SNAPSHOT}, headers=as_engineer).json()

    assert first["overall_risk_level"] == "critical"
    assert first["failure_prediction"]["is_failure_predicted"] is True
    assert first["anomaly_event"]["is_anomaly"] is True
    assert first["ticket"] == {
        "action": "created",
        "ticket_id": first["ticket"]["ticket_id"],
        "priority": "critical",
        "status": "open",
    }
    ticket = client.get(
        f"{API}/maintenance/tickets/{first['ticket']['ticket_id']}", headers=as_engineer
    ).json()
    assert ticket["source"] == "automatic" and ticket["created_by_id"] is None
    assert ticket["health_assessment_id"] == first["id"]
    assert ticket["machine"]["asset_tag"] == "CNC-001"
    assert ticket["due_at"] is not None and ticket["is_overdue"] is False
    assert "failure probability" in ticket["description"]
    assert ticket["activities"][0]["activity_type"] == "system"
    assert (
        client.get(f"{API}/machines/{mill['id']}", headers=as_engineer).json()["current_risk_level"]
        == "critical"
    )

    # Engineers and admins are told; viewers are not.
    for headers, expected in ((as_engineer, 1), (as_admin, 1), (as_viewer, 0)):
        inbox = client.get(f"{API}/notifications", headers=headers).json()
        assert inbox["total"] == expected
    alert = client.get(f"{API}/notifications", headers=as_admin).json()["items"][0]
    assert (alert["type"], alert["severity"]) == ("ticket_created", "critical")
    assert alert["ticket_id"] == ticket["id"] and alert["machine_id"] == mill["id"]

    # The machine stays critical: the existing ticket is reused, not duplicated.
    second = client.post(url, json={"snapshot": RISKY_SNAPSHOT}, headers=as_engineer).json()
    assert second["ticket"]["action"] == "already_open"
    assert second["ticket"]["ticket_id"] == ticket["id"]
    assert count(db, MaintenanceTicket) == 1
    assert count(db, Notification) == 2  # no new alerts for a ticket that is already open
    activities = client.get(
        f"{API}/maintenance/tickets/{ticket['id']}/activities", headers=as_engineer
    ).json()
    assert len(activities) == 2 and f"assessment #{second['id']}" in activities[1]["description"]

    # Once that ticket is resolved, a new critical assessment opens a new one.
    client.post(
        f"{API}/maintenance/tickets/{ticket['id']}/status",
        json={"status": "resolved"},
        headers=as_engineer,
    )
    third = client.post(url, json={"snapshot": RISKY_SNAPSHOT}, headers=as_engineer).json()
    assert third["ticket"]["action"] == "created"
    assert third["ticket"]["ticket_id"] != ticket["id"]


def test_engine_degradation_escalates_one_ticket_as_risk_rises(
    client: TestClient,
    turbofan: dict[str, Any],
    as_engineer: Headers,
    engine_cycles: Cycles,
    db: Session,
) -> None:
    """Replay real engine 1 to failure in steps and follow what the system does."""
    url = f"{API}/machines/{turbofan['id']}/health-assessments"
    rank = {"healthy": 0, "warning": 1, "high": 2, "critical": 3}
    seen: list[tuple[str, str | None]] = []
    start = 1
    for end in (60, 120, 150, 160, 165, 170, 175, 180, 185, 192):
        body = client.post(
            url, json={"cycles": engine_cycles(start, end)}, headers=as_engineer
        ).json()
        assert body["mode"] == "cmapss_degradation"
        assert body["rul_prediction"]["observed_cycles"] == end
        assert body["failure_prediction"] is None and body["anomaly_event"] is None
        seen.append(
            (body["overall_risk_level"], body["ticket"]["action"] if body["ticket"] else None)
        )
        start = end + 1

    risks = [risk for risk, _ in seen]
    actions = [action for _, action in seen]
    assert risks[0] == "healthy" and risks[-1] == "critical"
    # No ticket below "high"; exactly one ticket created; later assessments reuse it.
    for risk, action in seen:
        assert (action is None) == (rank[risk] < rank["high"])
    assert actions.count("created") == 1
    assert set(actions[actions.index("created") + 1 :]) <= {"already_open", "escalated"}
    tickets = db.scalars(select(MaintenanceTicket)).all()
    assert len(tickets) == 1
    assert tickets[0].priority.value == "critical"
    first_ticket_risk = risks[actions.index("created")]
    if first_ticket_risk == "high":
        # It was opened at high priority and raised when the engine became critical.
        assert actions.count("escalated") == 1
        assert risks[actions.index("escalated")] == "critical"

    history = client.get(
        f"{API}/machines/{turbofan['id']}/health-history?page_size=50", headers=as_engineer
    ).json()
    assert history["total"] == 10
    assert history["items"][0]["overall_risk_level"] == "critical"  # newest first
    assert [a["overall_risk_level"] for a in reversed(history["items"])] == risks
    critical_only = client.get(
        f"{API}/machines/{turbofan['id']}/health-history?risk_level=critical", headers=as_engineer
    ).json()
    assert critical_only["total"] == risks.count("critical")
    assert (
        client.get(f"{API}/machines/99999/health-history", headers=as_engineer).status_code == 404
    )


def test_auto_ticket_threshold_is_configurable(
    database_url: URL,
    engine: Any,
    app: FastAPI,
    turbofan: dict[str, Any],
    as_engineer: Headers,
    engine_cycles: Cycles,
) -> None:
    eager = create_app(
        make_settings(database_url, auto_ticket_min_risk="warning"),
        engine=engine,
        gateway=app.state.gateway,
        run_bootstrap=False,
    )

    body = (
        TestClient(eager)
        .post(
            f"{API}/machines/{turbofan['id']}/health-assessments",
            json={"cycles": engine_cycles(1, 140)},
            headers=as_engineer,
        )
        .json()
    )

    assert body["overall_risk_level"] == "warning"
    assert body["ticket"]["action"] == "created" and body["ticket"]["priority"] == "medium"


def test_a_failure_while_saving_rolls_back_the_whole_assessment(
    client: TestClient,
    mill: dict[str, Any],
    as_engineer: Headers,
    db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the last step fails, nothing from the request may remain in the database."""

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated failure after predictions were written")

    monkeypatch.setattr(MaintenanceService, "handle_assessment", explode)

    response = client.post(
        f"{API}/machines/{mill['id']}/health-assessments",
        json={"snapshot": RISKY_SNAPSHOT},
        headers=as_engineer,
    )

    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "internal_error"
    assert "simulated" not in response.text  # internals are not leaked
    assert all(count(db, table) == 0 for table in ALL_TABLES)
    assert db.get(Machine, mill["id"]).current_risk_level is None  # type: ignore[union-attr]

    monkeypatch.undo()
    retry = client.post(
        f"{API}/machines/{mill['id']}/health-assessments",
        json={"snapshot": RISKY_SNAPSHOT},
        headers=as_engineer,
    )
    assert retry.status_code == 201  # the row lock was released too


# --- history and model information -------------------------------------------------


def test_failure_history_filters_sorting_and_pagination(
    client: TestClient,
    mill: dict[str, Any],
    make_machine: MachineFactory,
    as_engineer: Headers,
    as_viewer: Headers,
) -> None:
    other = make_machine(asset_tag="CNC-002")
    for machine, snapshot in (
        (mill, RISKY_SNAPSHOT),
        (mill, NORMAL_SNAPSHOT),
        (other, NORMAL_SNAPSHOT),
    ):
        client.post(
            f"{API}/machines/{machine['id']}/predictions/failure",
            json=snapshot,
            headers=as_engineer,
        )
    url = f"{API}/predictions/failure"

    everything = client.get(url, headers=as_viewer).json()
    assert everything["total"] == 3
    assert [p["id"] for p in everything["items"]] == [3, 2, 1]  # newest first
    assert client.get(f"{url}?machine_id={mill['id']}", headers=as_viewer).json()["total"] == 2
    predicted = client.get(f"{url}?is_failure_predicted=true", headers=as_viewer).json()
    assert [p["id"] for p in predicted["items"]] == [1]
    assert client.get(f"{url}?risk_level=healthy", headers=as_viewer).json()["total"] == 2
    riskiest = client.get(f"{url}?sort=-failure_probability&page_size=1", headers=as_viewer).json()
    assert (riskiest["items"][0]["id"], riskiest["pages"]) == (1, 3)
    future = client.get(f"{url}?created_from=2999-01-01T00:00:00Z", headers=as_viewer).json()
    assert future["total"] == 0
    assert client.get(f"{url}?created_from=2026-01-01", headers=as_viewer).status_code == 422
    assert client.get(f"{url}?sort=top_factors", headers=as_viewer).status_code == 422


def test_model_information(
    client: TestClient,
    as_viewer: Headers,
    as_admin: Headers,
    gateway: InferenceGateway,
    db: Session,
) -> None:
    every = client.get(f"{API}/models", headers=as_viewer).json()
    # Active means "in production": exactly one per task. Candidates
    # trained later are listed too, but inactive, and never serve predictions.
    models = [m for m in every if m["is_active"]]
    assert [m["task"] for m in models] == [
        "ai4i", "cmapss_fd001", "cmapss_fd002", "cmapss_fd003", "cmapss_fd004",
    ]  # fmt: skip
    assert all(m["artifacts_ok"] for m in models)
    assert all(m["stage"] != "production" for m in every if not m["is_active"])
    on_disk = {e["task"]: e for e in gateway.registered_models() if e["is_production"]}
    for model in models:
        assert model["version"] == on_disk[model["task"]]["version"]
        assert model["selected_model"] == on_disk[model["task"]]["selected_model"]
        assert model["trained_at"] is not None

    ai4i = client.get(f"{API}/models?task=ai4i&active_only=true", headers=as_viewer).json()
    assert len(ai4i) == 1
    detail = client.get(f"{API}/models/{ai4i[0]['id']}", headers=as_viewer).json()
    assert detail["details"]["feature_count"] == 14
    assert 0 < detail["details"]["decision_threshold"] < 1
    assert "test" in detail["metrics"] and "validation" in detail["metrics"]
    assert client.get(f"{API}/models/99999", headers=as_viewer).status_code == 404

    # Syncing again changes nothing: it is idempotent.
    sync = client.post(f"{API}/models/sync", headers=as_admin)
    assert sync.status_code == 200
    assert (sync.json()["registered"], sync.json()["updated"], sync.json()["problems"]) == (
        0,
        0,
        [],
    )
    assert set(sync.json()["active"]) == set(on_disk)
    assert count(db, ModelVersion) == len(every)
