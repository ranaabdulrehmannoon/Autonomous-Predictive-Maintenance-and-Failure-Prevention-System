"""Dashboard summary, analytics, RUL accuracy, reading series, live readings, self-service."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from predmaint_api.config import ApiSettings
from predmaint_api.db.models import User
from predmaint_api.services.insights import HEALTH_WEIGHTS

from .conftest import (
    API,
    NORMAL_SNAPSHOT,
    PASSWORD,
    RISKY_SNAPSHOT,
    MachineFactory,
    auth_header,
)

Headers = dict[str, str]
Cycles = Callable[[int, int], list[dict[str, Any]]]


def stream_message(machine_id: int, seq: int, **body: Any) -> dict[str, Any]:
    return {
        "type": "reading",
        "machine_id": machine_id,
        "seq": seq,
        "stream_id": "insights-test",
        "source": "simulated",
        **body,
    }


# --- dashboard summary -------------------------------------------------------------


def test_summary_of_an_empty_system_is_honest(client: TestClient, as_viewer: Headers) -> None:
    body = client.get(f"{API}/dashboard/summary", headers=as_viewer).json()

    assert body["machines"] == {
        "total": 0,
        "inactive": 0,
        "unassessed": 0,
        "by_risk": {"healthy": 0, "warning": 0, "high": 0, "critical": 0},
    }
    assert body["health_index"] is None  # no assessments: no score, not a made-up 100
    assert body["active_anomalies"] == 0
    assert body["tickets"] == {"pending": 0, "high_or_critical": 0, "overdue": 0, "unassigned": 0}
    assert body["latest_assessment_at"] is None and body["latest_reading_at"] is None
    assert "not a model output" in body["health_index_formula"]


@pytest.mark.models
@pytest.mark.usefixtures("needs_models")
def test_summary_counts_machines_risk_anomalies_and_tickets(
    client: TestClient, make_machine: MachineFactory, as_engineer: Headers, as_admin: Headers
) -> None:
    healthy, risky, idle, retired = (make_machine() for _ in range(4))
    for machine, snapshot in ((healthy, NORMAL_SNAPSHOT), (risky, RISKY_SNAPSHOT)):
        response = client.post(
            f"{API}/machines/{machine['id']}/health-assessments",
            json={"snapshot": snapshot},
            headers=as_engineer,
        )
        assert response.status_code == 201
    client.post(f"{API}/machines/{retired['id']}/deactivate", headers=as_admin)
    client.post(
        f"{API}/maintenance/tickets",
        json={"machine_id": idle["id"], "title": "Routine check", "priority": "low"},
        headers=as_engineer,
    )

    body = client.get(f"{API}/dashboard/summary", headers=as_engineer).json()

    assert body["machines"]["total"] == 3  # the deactivated machine is not counted
    assert body["machines"]["inactive"] == 1
    assert body["machines"]["unassessed"] == 1
    assert body["machines"]["by_risk"] == {"healthy": 1, "warning": 0, "high": 0, "critical": 1}
    expected = (HEALTH_WEIGHTS["healthy"] + HEALTH_WEIGHTS["critical"]) / 2
    assert body["health_index"] == expected
    assert body["active_anomalies"] == 1  # the risky snapshot is anomalous
    # One automatic ticket for the critical machine, one manual low ticket.
    assert body["tickets"]["pending"] == 2
    assert body["tickets"]["high_or_critical"] == 1
    assert body["tickets"]["unassigned"] == 2
    assert body["events_last_24h"]["critical"] >= 1
    assert body["latest_assessment_at"] is not None and body["latest_reading_at"] is not None


# --- analytics ---------------------------------------------------------------------


@pytest.mark.models
@pytest.mark.usefixtures("needs_models")
def test_analytics_reports_daily_trends_and_per_machine_performance(
    client: TestClient, make_machine: MachineFactory, as_engineer: Headers
) -> None:
    risky, normal = make_machine(asset_tag="RISKY-1"), make_machine(asset_tag="NORMAL-1")
    for _ in range(2):
        client.post(
            f"{API}/machines/{risky['id']}/health-assessments",
            json={"snapshot": RISKY_SNAPSHOT},
            headers=as_engineer,
        )
    client.post(
        f"{API}/machines/{normal['id']}/health-assessments",
        json={"snapshot": NORMAL_SNAPSHOT},
        headers=as_engineer,
    )
    ticket = client.get(f"{API}/maintenance/tickets", headers=as_engineer).json()["items"][0]
    client.post(
        f"{API}/maintenance/tickets/{ticket['id']}/status",
        json={"status": "resolved"},
        headers=as_engineer,
    )

    body = client.get(f"{API}/analytics/overview?days=7", headers=as_engineer).json()

    assert body["days"] == 7 and len(body["daily"]) == 7
    dates = [d["date"] for d in body["daily"]]
    assert dates == sorted(dates)
    today = body["daily"][-1]
    assert today["assessments"]["critical"] == 2 and today["assessments"]["healthy"] == 1
    assert today["failure_predictions"] == 3
    assert 0 < today["mean_failure_probability"] < 1
    assert (today["anomaly_checks"], today["anomalies"]) == (3, 2)
    assert (today["tickets_opened"], today["tickets_resolved"]) == (1, 1)
    assert all(d["failure_predictions"] == 0 for d in body["daily"][:-1])  # no invented history

    maintenance = body["maintenance"]
    assert maintenance["by_status"]["resolved"] == 1
    assert maintenance["created_by_source"] == {"automatic": 1}
    assert maintenance["resolved_in_period"] == 1
    assert maintenance["mean_hours_to_resolve"] is not None
    assert maintenance["mean_hours_to_resolve"] >= 0

    machines = {m["asset_tag"]: m for m in body["machines"]}
    assert machines["RISKY-1"]["critical_assessments"] == 2
    assert machines["RISKY-1"]["anomalies"] == 2
    assert machines["NORMAL-1"]["high_risk_assessments"] == 0
    assert body["machines"][0]["asset_tag"] == "RISKY-1"  # riskiest first
    assert client.get(f"{API}/analytics/overview?days=0", headers=as_engineer).status_code == 422
    assert client.get(f"{API}/analytics/overview?days=366", headers=as_engineer).status_code == 422


# --- RUL accuracy ------------------------------------------------------------------


@pytest.mark.models
@pytest.mark.usefixtures("needs_models")
def test_rul_accuracy_uses_replay_ground_truth_only(
    client: TestClient, make_machine: MachineFactory, as_engineer: Headers, engine_cycles: Cycles
) -> None:
    engine = make_machine("turbofan_fd001", asset_tag="ENG-REPLAY")
    manual = make_machine("turbofan_fd001", asset_tag="ENG-MANUAL")
    total = 192  # engine 1 of FD001 fails after cycle 192
    with client.websocket_connect(f"{API}/ws/ingest", headers=as_engineer) as ws:
        assert ws.receive_json()["type"] == "ready"
        for cycle in engine_cycles(1, 60):
            number = cycle.pop("cycle")
            ws.send_json(
                stream_message(
                    engine["id"],
                    number,
                    source="dataset_replay",
                    cycle={"cycle": number, **cycle},
                    context={"replay": {"true_rul": total - number}},
                )
            )
            assert ws.receive_json()["type"] == "ack"
    # REST predictions on another engine have no ground truth and must be left out.
    client.post(
        f"{API}/machines/{manual['id']}/predictions/rul",
        json={"cycles": engine_cycles(1, 40)},
        headers=as_engineer,
    )

    body = client.get(f"{API}/predictions/rul/accuracy", headers=as_engineer).json()

    points = body["points"]
    assert points and {p["asset_tag"] for p in points} == {"ENG-REPLAY"}
    for point in points:
        assert point["true_rul_cycles"] == total - point["observed_cycles"]
        assert point["true_rul_capped"] == min(point["true_rul_cycles"], point["rul_upper_cap"])
        expected_error = point["predicted_rul_cycles"] - point["true_rul_capped"]
        assert point["error_cycles"] == pytest.approx(expected_error, abs=1e-3)
    summary = body["summary"]
    assert summary["count"] == len(points)
    assert summary["mae"] == pytest.approx(
        sum(abs(p["error_cycles"]) for p in points) / len(points), abs=1e-3
    )
    assert summary["rmse"] >= summary["mae"]
    filtered = client.get(
        f"{API}/predictions/rul/accuracy?machine_id={manual['id']}", headers=as_engineer
    ).json()
    assert filtered["points"] == [] and filtered["summary"] is None
    missing = client.get(f"{API}/predictions/rul/accuracy?machine_id=99999", headers=as_engineer)
    assert missing.status_code == 404


# --- reading series ----------------------------------------------------------------


def test_reading_series_returns_the_latest_readings_oldest_first(
    client: TestClient, make_machine: MachineFactory, as_engineer: Headers
) -> None:
    machine = make_machine()
    snapshots = [
        {**NORMAL_SNAPSHOT, "torque_nm": 30 + i, "recorded_at": f"2026-01-01T10:{i:02d}:00Z"}
        for i in range(12)
    ]
    client.post(
        f"{API}/machines/{machine['id']}/sensor-readings",
        json={"snapshots": snapshots},
        headers=as_engineer,
    )
    url = f"{API}/machines/{machine['id']}/sensor-readings/series"

    latest_five = client.get(f"{url}?limit=5", headers=as_engineer).json()

    assert [r["values"]["torque_nm"] for r in latest_five] == [37, 38, 39, 40, 41]
    assert latest_five[0]["recorded_at"] < latest_five[-1]["recorded_at"]
    assert len(client.get(url, headers=as_engineer).json()) == 12
    assert client.get(f"{url}?limit=0", headers=as_engineer).status_code == 422
    assert client.get(f"{url}?limit=2001", headers=as_engineer).status_code == 422
    missing = client.get(f"{API}/machines/99999/sensor-readings/series", headers=as_engineer)
    assert missing.status_code == 404


# --- live readings on the event feed -----------------------------------------------


@pytest.mark.models
@pytest.mark.usefixtures("needs_models")
def test_live_readings_reach_only_subscribers_who_ask_for_them(
    client: TestClient, make_machine: MachineFactory, as_engineer: Headers, as_viewer: Headers
) -> None:
    machine = make_machine()
    with (
        client.websocket_connect(
            f"{API}/ws/events?readings=true&machine_id={machine['id']}", headers=as_viewer
        ) as charts,
        client.websocket_connect(f"{API}/ws/events", headers=as_viewer) as alerts,
        client.websocket_connect(f"{API}/ws/ingest", headers=as_engineer) as ingest,
    ):
        assert charts.receive_json() == {
            "type": "ready",
            "machine_ids": [machine["id"]],
            "readings": True,
        }
        assert alerts.receive_json()["readings"] is False
        assert ingest.receive_json()["type"] == "ready"

        snapshot = {**NORMAL_SNAPSHOT, "vibration_mm_s": 1.9, "pressure_bar": 6.0}
        ingest.send_json(stream_message(machine["id"], 1, snapshot=snapshot))
        ack = ingest.receive_json()
        assert ack["type"] == "ack" and ack["inference"] is not None  # first reading runs models

        received = [charts.receive_json() for _ in range(1 + len(ack["events"]))]
        readings = [m for m in received if m["type"] == "reading"]
        assert len(readings) == 1
        live = readings[0]
        assert live["reading_id"] == ack["reading_id"]
        assert live["machine_id"] == machine["id"] and live["machine"] == machine["asset_tag"]
        assert live["values"]["vibration_mm_s"] == 1.9
        assert live["source"] == "simulated"
        assert live["risk_level"] == ack["inference"]["risk_level"]
        assert live["inference"] == ack["inference"]

        # The alert-only subscriber gets the events but never the reading.
        alert_messages = [alerts.receive_json() for _ in range(len(ack["events"]))]
        assert all(m["type"] == "event" for m in alert_messages)
        alerts.send_json({"type": "ping"})
        assert alerts.receive_json() == {"type": "pong"}

    status = client.get(f"{API}/stream/status", headers=as_engineer).json()
    assert status["events_published"] == len(ack["events"])  # readings are not counted


def test_readings_flag_must_be_parseable(client: TestClient, as_viewer: Headers) -> None:
    with client.websocket_connect(f"{API}/ws/events?readings=yes", headers=as_viewer) as ws:
        assert ws.receive_json()["readings"] is False  # anything but true/1 means off


# --- self-service profile and password ---------------------------------------------


def test_users_update_their_own_name(
    client: TestClient, viewer: User, as_viewer: Headers, as_admin: Headers
) -> None:
    response = client.patch(f"{API}/auth/me", json={"full_name": "Vera Viewer"}, headers=as_viewer)

    assert response.status_code == 200 and response.json()["full_name"] == "Vera Viewer"
    assert response.json()["role"] == "viewer"
    escalation = client.patch(
        f"{API}/auth/me", json={"full_name": "x", "role": "admin"}, headers=as_viewer
    )
    assert escalation.status_code == 422  # a role cannot be set through the profile
    assert (
        client.patch(f"{API}/auth/me", json={"full_name": ""}, headers=as_viewer).status_code == 422
    )
    audit = client.get(f"{API}/audit-logs?action=user.profile_updated", headers=as_admin).json()
    assert audit["total"] == 1 and audit["items"][0]["entity_id"] == viewer.id


def test_password_change_requires_the_current_password(
    client: TestClient, engineer: User, settings: ApiSettings, db: Session
) -> None:
    headers = auth_header(engineer, settings)
    url = f"{API}/auth/me/password"
    new = "a-new-password-42"

    wrong = client.post(
        url, json={"current_password": "wrong-pass-1", "new_password": new}, headers=headers
    )
    assert wrong.status_code == 422
    assert wrong.json()["error"]["details"][0]["field"] == "current_password"
    same = client.post(
        url, json={"current_password": PASSWORD, "new_password": PASSWORD}, headers=headers
    )
    assert same.status_code == 422
    weak = client.post(
        url, json={"current_password": PASSWORD, "new_password": "aaaaaaaaaaaa"}, headers=headers
    )
    assert weak.status_code == 422

    changed = client.post(
        url, json={"current_password": PASSWORD, "new_password": new}, headers=headers
    )

    assert changed.status_code == 204
    login = client.post(
        f"{API}/auth/login", data={"username": engineer.email, "password": PASSWORD}
    )
    assert login.status_code == 401
    login = client.post(f"{API}/auth/login", data={"username": engineer.email, "password": new})
    assert login.status_code == 200
    assert (
        client.post(url, json={"current_password": new, "new_password": "x" * 12}).status_code
        == 401
    )
