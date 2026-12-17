"""End-to-end tests for real-time WebSocket ingestion, inference policy, events, and simulator."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker
from starlette.websockets import WebSocketDisconnect

from predmaint.config import Settings as MlSettings
from predmaint.simulation import (
    EngineReplay,
    MachineConfig,
    ScenarioRunner,
    get_scenario,
)
from predmaint_api import cli, simulate
from predmaint_api.api.routes.streaming import (
    CLOSE_FORBIDDEN,
    CLOSE_TOO_MANY_ERRORS,
    CLOSE_UNAUTHENTICATED,
)
from predmaint_api.config import ApiSettings
from predmaint_api.db.enums import (
    NotificationSeverity,
    ReadingSource,
    TicketStatus,
    UserRole,
)
from predmaint_api.db.models import MachineEvent, MachineMonitorState, SensorReading, User
from predmaint_api.errors import ServiceUnavailableError
from predmaint_api.main import create_app
from predmaint_api.ml.gateway import InferenceGateway
from predmaint_api.schemas.streaming import MAX_CONTEXT_CHARS, ReadingMessage
from predmaint_api.security import create_access_token
from predmaint_api.services.base import RequestContext
from predmaint_api.services.events import EventHub
from predmaint_api.services.monitoring import ChannelLimit, evaluate_limits, update_baselines
from predmaint_api.services.streaming import StreamIngestionService
from tests.backend.conftest import (
    API,
    NORMAL_SNAPSHOT,
    RISKY_SNAPSHOT,
    MachineFactory,
    UserFactory,
    make_settings,
)


def _reading_msg(
    machine: str | int,
    *,
    seq: int = 1,
    stream_id: str | None = "run-1",
    source: str = "simulated",
    snapshot: dict[str, Any] | None = None,
    cycle: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "type": "reading",
        "seq": seq,
        "stream_id": stream_id,
        "source": source,
    }
    if isinstance(machine, int):
        msg["machine_id"] = machine
    else:
        msg["machine"] = machine
    if snapshot is not None:
        msg["snapshot"] = snapshot
    if cycle is not None:
        msg["cycle"] = cycle
    if context is not None:
        msg["context"] = context
    return msg


# --- unit tests for monitoring rules (limits, debounce, hysteresis, baselines) -----


def test_channel_limit_debounce_and_hysteresis_prevent_flapping() -> None:
    limit = ChannelLimit(
        channel="vibration_mm_s",
        direction="high",
        warning=4.5,
        alarm=7.1,
        debounce=3,
        hysteresis=0.10,
    )
    with pytest.raises(ValueError, match="alarm must be beyond warning"):
        ChannelLimit(channel="vibration_mm_s", direction="high", warning=8.0, alarm=5.0)

    low_limit = ChannelLimit(
        channel="pressure_bar",
        direction="low",
        warning=5.0,
        alarm=4.0,
        debounce=2,
        hysteresis=0.05,
    )
    states: dict[str, Any] = {}

    # 2 spikes above 4.5 followed by a normal reading never trigger (debounce=3)
    for v in (4.8, 4.9, 2.0):
        states, transitions = evaluate_limits((limit, low_limit), {"vibration_mm_s": v}, states)
        assert transitions == []
    assert states["vibration_mm_s"]["level"] == "normal"

    # 3 consecutive readings >= 4.5 transition normal -> warning
    for v in (4.6, 4.7, 4.8):
        states, transitions = evaluate_limits((limit,), {"vibration_mm_s": v}, states)
    assert len(transitions) == 1
    assert transitions[0].previous.value == "normal"
    assert transitions[0].current.value == "warning"
    assert transitions[0].worsened is True

    # Hovering at 4.30 (within 10% hysteresis band of 4.5 -> >= 4.05) stays in warning
    for _ in range(5):
        states, transitions = evaluate_limits((limit,), {"vibration_mm_s": 4.30}, states)
        assert transitions == []
    assert states["vibration_mm_s"]["level"] == "warning"

    # Dropping below hysteresis band (< 4.05) for 3 readings clears back to normal
    for _ in range(3):
        states, transitions = evaluate_limits((limit,), {"vibration_mm_s": 3.5}, states)
    assert len(transitions) == 1
    assert transitions[0].current.value == "normal"
    assert transitions[0].worsened is False

    # Low-direction limit (pressure_bar <= 4.0 for 2 readings -> alarm)
    for v in (3.8, 3.7):
        states, transitions = evaluate_limits((low_limit,), {"pressure_bar": v}, states)
    assert len(transitions) == 1 and transitions[0].current.value == "alarm"


def test_running_baseline_detects_sudden_jump_after_warmup() -> None:
    baselines: dict[str, Any] = {}
    for _ in range(25):
        baselines, jumped = update_baselines(
            baselines,
            {
                "air_temperature_k": 300.0,
                "process_temperature_k": 310.0,
                "rotational_speed_rpm": 1500.0,
                "torque_nm": 40.0,
            },
            sigma_trigger=4.0,
        )
        assert jumped == []

    baselines, jumped = update_baselines(
        baselines,
        {
            "air_temperature_k": 305.0,
            "process_temperature_k": 310.0,
            "rotational_speed_rpm": 1500.0,
            "torque_nm": 55.0,
        },
        sigma_trigger=4.0,
    )
    assert set(jumped) == {"air_temperature_k", "torque_nm"}


# --- WebSocket authentication, authorization, and protocol -------------------------


def test_websocket_authentication_and_role_permissions(
    client: TestClient,
    settings: ApiSettings,
    engineer: User,
    viewer: User,
    make_user: UserFactory,
) -> None:
    # 1. Missing token -> 4401 not_authenticated
    with client.websocket_connect(f"{API}/ws/ingest") as ws:
        err = ws.receive_json()
        assert err["type"] == "error" and err["code"] == "not_authenticated"
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == CLOSE_UNAUTHENTICATED

    # 2. Viewer is forbidden on /ws/ingest (4403) but allowed on /ws/events
    viewer_token, _ = create_access_token(viewer.id, settings)
    with client.websocket_connect(f"{API}/ws/ingest?token={viewer_token}") as ws:
        err = ws.receive_json()
        assert err["type"] == "error" and err["code"] == "permission_denied"
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == CLOSE_FORBIDDEN

    with client.websocket_connect(f"{API}/ws/events?token={viewer_token}") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}

    # 3. Inactive user is rejected
    inactive = make_user(UserRole.ENGINEER, email="inactive_ws@example.com", is_active=False)
    inactive_token, _ = create_access_token(inactive.id, settings)
    with client.websocket_connect(f"{API}/ws/ingest?token={inactive_token}") as ws:
        err = ws.receive_json()
        assert err["code"] == "not_authenticated"

    # 4. Engineer connects with Authorization header and exchanges ping/pong
    eng_token, _ = create_access_token(engineer.id, settings)
    with client.websocket_connect(
        f"{API}/ws/ingest", headers={"Authorization": f"Bearer {eng_token}"}
    ) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert "assess_every_n_readings" in ready["inference_policy"]
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}


# --- malformed payloads, validation, and consecutive-error cutoff ------------------


def test_malformed_messages_are_rejected_without_dropping_connection_until_limit(
    client: TestClient,
    as_engineer: dict[str, str],
    make_machine: MachineFactory,
) -> None:
    cnc = make_machine("cnc_milling_machine", asset_tag="CNC-BAD-1")
    engine_machine = make_machine("turbofan_fd001", asset_tag="ENG-BAD-1")

    with client.websocket_connect(f"{API}/ws/ingest", headers=as_engineer) as ws:
        assert ws.receive_json()["type"] == "ready"

        # Binary frame
        ws.send_bytes(b"\x00\x01")
        assert ws.receive_json()["code"] == "unsupported_frame"

        # Invalid JSON
        ws.send_text("{not-json")
        assert ws.receive_json()["code"] == "invalid_json"

        # JSON array instead of object
        ws.send_text("[1, 2, 3]")
        assert ws.receive_json()["code"] == "invalid_message"

        # Unknown type
        ws.send_json({"type": "subscribe", "seq": 10})
        reply = ws.receive_json()
        assert reply["code"] == "unknown_type" and reply["seq"] == 10

        # Both machine and machine_id provided
        ws.send_json(
            {
                "type": "reading",
                "machine": "CNC-BAD-1",
                "machine_id": cnc["id"],
                "source": "simulated",
                "snapshot": NORMAL_SNAPSHOT,
            }
        )
        assert ws.receive_json()["code"] == "validation_error"

        # Neither snapshot nor cycle provided
        ws.send_json({"type": "reading", "machine": "CNC-BAD-1", "source": "simulated"})
        assert ws.receive_json()["code"] == "validation_error"

        # Oversized context
        ws.send_json(
            _reading_msg(
                "CNC-BAD-1",
                snapshot=NORMAL_SNAPSHOT,
                context={"blob": "x" * (MAX_CONTEXT_CHARS + 100)},
            )
        )
        assert ws.receive_json()["code"] == "validation_error"

        # Out-of-range sensor value (negative Kelvin temperature)
        ws.send_json(
            _reading_msg(
                "CNC-BAD-1",
                snapshot={**NORMAL_SNAPSHOT, "air_temperature_k": -10.0},
            )
        )
        assert ws.receive_json()["code"] == "validation_error"

        # Unknown machine
        ws.send_json(_reading_msg("DOES-NOT-EXIST", snapshot=NORMAL_SNAPSHOT))
        assert ws.receive_json()["code"] == "not_found"

        # Profile mismatch: sending a CNC snapshot to a turbofan engine
        ws.send_json(_reading_msg(engine_machine["asset_tag"], snapshot=NORMAL_SNAPSHOT))
        assert ws.receive_json()["code"] == "conflict"

        # Out-of-sequence engine cycle (sending cycle 5 first instead of cycle 1)
        ws.send_json(
            _reading_msg(
                engine_machine["asset_tag"],
                source="dataset_replay",
                cycle={
                    "cycle": 5,
                    "op_setting_1": 0.0,
                    "op_setting_2": 0.0,
                    "op_setting_3": 100.0,
                    "sensors": {f"sensor_{i}": 1.0 for i in range(1, 22)},
                },
            )
        )
        assert ws.receive_json()["code"] == "conflict"

        # Connection is still alive: a valid reading succeeds and resets the error streak
        ws.send_json(_reading_msg("CNC-BAD-1", seq=1, snapshot=NORMAL_SNAPSHOT))
        ack = ws.receive_json()
        assert ack["type"] == "ack" and ack["reading_id"] is not None


def test_connection_closes_after_max_consecutive_errors(
    database_url: URL,
    engine: Any,
    gateway: InferenceGateway,
    session_factory: sessionmaker[Session],
    engineer: User,
) -> None:
    strict_settings = make_settings(database_url, stream_max_consecutive_errors=3)
    custom_app = create_app(strict_settings, engine=engine, gateway=gateway, run_bootstrap=False)
    token, _ = create_access_token(engineer.id, strict_settings)

    with (
        TestClient(custom_app) as tc,
        tc.websocket_connect(
            f"{API}/ws/ingest", headers={"Authorization": f"Bearer {token}"}
        ) as ws,
    ):
        assert ws.receive_json()["type"] == "ready"
        for _ in range(3):
            ws.send_text("not-json")
            assert ws.receive_json()["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == CLOSE_TOO_MANY_ERRORS


# --- real-time ingestion, inference policy, deduplication, and recovery ------------


def test_snapshot_streaming_inference_cadence_resend_deduplication_and_events(
    needs_models: None,
    client: TestClient,
    as_engineer: dict[str, str],
    make_machine: MachineFactory,
    db: Session,
) -> None:
    machine = make_machine("cnc_milling_machine", asset_tag="SIM-CNC-101")
    mid = int(machine["id"])

    with client.websocket_connect(f"{API}/ws/ingest", headers=as_engineer) as ws:
        assert ws.receive_json()["type"] == "ready"

        # Reading #1: always runs inference (reason="first_reading") and emits health_changed
        ws.send_json(
            _reading_msg(
                "SIM-CNC-101",
                seq=1,
                stream_id="s-101",
                snapshot={
                    **NORMAL_SNAPSHOT,
                    "vibration_mm_s": 1.8,
                    "pressure_bar": 6.0,
                    "operating_hours": 10.0,
                },
                context={"data_origin": "simulated", "scenario": "normal"},
            )
        )
        ack1 = ws.receive_json()
        assert ack1["type"] == "ack" and ack1["duplicate"] is False
        assert ack1["inference"]["reason"] == "first_reading"
        assert ack1["inference"]["risk_level"] == "healthy"
        assert [e["event_type"] for e in ack1["events"]] == ["health_changed"]

        # Resending (stream_id="s-101", seq=1) is recognised as a duplicate and ignored
        ws.send_json(
            _reading_msg(
                "SIM-CNC-101",
                seq=1,
                stream_id="s-101",
                snapshot=NORMAL_SNAPSHOT,
            )
        )
        dup_ack = ws.receive_json()
        assert dup_ack["type"] == "ack"
        assert dup_ack["duplicate"] is True
        assert dup_ack["reading_id"] is None
        assert dup_ack["inference"] is None

        # Readings #2..#10: steady normal readings -> #2..#10 only run inference at #11 (cadence=10)
        for seq in range(2, 11):
            ws.send_json(_reading_msg(mid, seq=seq, stream_id="s-101", snapshot=NORMAL_SNAPSHOT))
            ack = ws.receive_json()
            assert ack["inference"] is None
            assert ack["events"] == []

        # Reading #11 (10 readings since #1): scheduled inference runs; state is still healthy,
        # so zero duplicate health_changed events are emitted!
        ws.send_json(_reading_msg(mid, seq=11, stream_id="s-101", snapshot=NORMAL_SNAPSHOT))
        ack11 = ws.receive_json()
        assert ack11["inference"] is not None
        assert ack11["inference"]["reason"] == "scheduled"
        assert ack11["events"] == []

    # Verify database persistence of readings, provenance context, and monitor state
    stored_readings = (
        db.query(SensorReading)
        .filter(SensorReading.machine_id == mid)
        .order_by(SensorReading.id)
        .all()
    )
    assert len(stored_readings) == 11
    assert stored_readings[0].source is ReadingSource.SIMULATED
    assert stored_readings[0].context == {"data_origin": "simulated", "scenario": "normal"}
    assert stored_readings[0].values["vibration_mm_s"] == 1.8

    mon_state = db.get(MachineMonitorState, mid)
    assert mon_state is not None
    assert mon_state.readings_total == 11
    assert mon_state.last_stream_id == "s-101" and mon_state.last_seq == 11


def test_fault_escalation_deduplication_and_maintenance_recovery_over_websocket(
    needs_models: None,
    client: TestClient,
    as_engineer: dict[str, str],
    as_viewer: dict[str, str],
    make_machine: MachineFactory,
) -> None:
    machine = make_machine("cnc_milling_machine", asset_tag="SIM-CNC-FAULT")
    mid = int(machine["id"])

    # Connect a live event subscriber filtered to this machine
    with (
        client.websocket_connect(f"{API}/ws/events?machine_id={mid}", headers=as_viewer) as ev_ws,
        client.websocket_connect(f"{API}/ws/ingest", headers=as_engineer) as in_ws,
    ):
        assert ev_ws.receive_json()["type"] == "ready"
        assert in_ws.receive_json()["type"] == "ready"

        # 1. Start healthy (seq 1)
        in_ws.send_json(
            _reading_msg(mid, seq=1, snapshot={**NORMAL_SNAPSHOT, "vibration_mm_s": 1.8})
        )
        ack1 = in_ws.receive_json()
        assert ack1["inference"]["risk_level"] == "healthy"
        live_ev1 = ev_ws.receive_json()
        assert live_ev1["event_type"] == "health_changed" and live_ev1["machine_id"] == mid

        # 2. Send 3 readings with alarm-level vibration (8.5 mm/s >= 7.1 alarm, debounce=3)
        #    and critical failure telemetry on the 3rd reading (seq 4, >=3 readings since seq 1).
        for seq in (2, 3):
            in_ws.send_json(
                _reading_msg(mid, seq=seq, snapshot={**NORMAL_SNAPSHOT, "vibration_mm_s": 8.5})
            )
            assert in_ws.receive_json()["events"] == []

        in_ws.send_json(
            _reading_msg(mid, seq=4, snapshot={**RISKY_SNAPSHOT, "vibration_mm_s": 8.8})
        )
        ack4 = in_ws.receive_json()
        # Limit transition triggers early inference (reason="limit_change")
        assert ack4["inference"] is not None
        assert ack4["inference"]["reason"] == "limit_change"
        assert ack4["inference"]["risk_level"] == "critical"
        event_types_4 = {e["event_type"] for e in ack4["events"]}
        assert {
            "sensor_limit_exceeded",
            "health_changed",
            "risk_threshold_crossed",
            "critical_failure_predicted",
        }.issubset(event_types_4)
        assert ack4["ticket"] is not None
        ticket_id = ack4["ticket"]["ticket_id"]
        assert ack4["ticket"]["priority"] == "critical"

        # Drain the events from the live subscriber and verify they arrived in real time
        received_types = set()
        for _ in range(len(ack4["events"])):
            ev = ev_ws.receive_json()
            assert ev["machine_id"] == mid
            received_types.add(ev["event_type"])
        assert received_types == event_types_4

        # 3. Stay in critical fault for another full cadence cycle -> NO duplicate events!
        for seq in range(5, 15):
            in_ws.send_json(
                _reading_msg(mid, seq=seq, snapshot={**RISKY_SNAPSHOT, "vibration_mm_s": 8.9})
            )
            ack = in_ws.receive_json()
            assert ack["events"] == [], f"Unexpected duplicate event at seq {seq}: {ack['events']}"
        # And still only ONE open automatic ticket on this machine
        tickets_page = client.get(
            f"{API}/maintenance/tickets", params={"machine_id": mid}, headers=as_engineer
        ).json()
        assert tickets_page["total"] == 1
        assert tickets_page["items"][0]["id"] == ticket_id

        # 4. Perform maintenance: resolve the ticket and stream healthy post-maintenance readings
        res = client.post(
            f"{API}/maintenance/tickets/{ticket_id}/status",
            json={"status": TicketStatus.IN_PROGRESS.value},
            headers=as_engineer,
        )
        assert res.status_code == 200
        res = client.post(
            f"{API}/maintenance/tickets/{ticket_id}/status",
            json={
                "status": TicketStatus.RESOLVED.value,
                "note": "Replaced bearing and cutting tool.",
            },
            headers=as_engineer,
        )
        assert res.status_code == 200

        # 3 healthy readings clear the vibration limit (debounce=3) and run scheduled inference
        cleared_events: set[str] = set()
        for seq in range(15, 25):
            in_ws.send_json(
                _reading_msg(mid, seq=seq, snapshot={**NORMAL_SNAPSHOT, "vibration_mm_s": 1.7})
            )
            ack = in_ws.receive_json()
            for e in ack["events"]:
                cleared_events.add(e["event_type"])

        assert "sensor_limit_cleared" in cleared_events
        assert "health_changed" in cleared_events
        assert "risk_cleared" in cleared_events

    # Verify replay=N on /ws/events delivers recent events with replayed=True
    with client.websocket_connect(
        f"{API}/ws/events?machine_id={mid}&replay=5", headers=as_viewer
    ) as replay_ws:
        assert replay_ws.receive_json()["type"] == "ready"
        replayed = [replay_ws.receive_json() for _ in range(5)]
        assert all(item["replayed"] is True and item["machine_id"] == mid for item in replayed)

    # Verify REST /events and /stream/status endpoints
    ev_resp = client.get(
        f"{API}/events",
        params={"machine_id": mid, "severity": NotificationSeverity.CRITICAL.value},
        headers=as_viewer,
    )
    assert ev_resp.status_code == 200
    assert ev_resp.json()["total"] >= 2

    status_resp = client.get(f"{API}/stream/status", headers=as_engineer)
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["readings_stored"] == 24
    assert status_data["inference_runs"] >= 3
    assert status_data["events_published"] >= 6


# --- engine RUL streaming over WebSockets ------------------------------------------


def test_engine_cycle_streaming_waits_for_window_then_forecasts_rul(
    needs_models: None,
    client: TestClient,
    as_engineer: dict[str, str],
    make_machine: MachineFactory,
    ml_settings: MlSettings,
) -> None:
    make_machine("turbofan_fd001", asset_tag="SIM-ENG-001")
    replay = EngineReplay(ml_settings.raw_dir, "SIM-ENG-001", subset="FD001", unit=1)

    with client.websocket_connect(f"{API}/ws/ingest", headers=as_engineer) as ws:
        assert ws.receive_json()["type"] == "ready"
        acks = []
        for msg in replay.run(36):
            ws.send_json(msg)
            acks.append(ws.receive_json())

    # Cycles 1..29 (< rul_min_cycles=30): stored without running the RUL model
    assert all(a["type"] == "ack" and a["inference"] is None for a in acks[:29])

    # Cycle 30: window_filled -> RUL model runs for the first time
    ack30 = acks[29]
    assert ack30["inference"] is not None
    assert ack30["inference"]["reason"] == "window_filled"
    assert ack30["inference"]["observed_cycles"] == 30
    assert 0.0 <= ack30["inference"]["predicted_rul_cycles"] <= 125.0

    # Cycles 31..34: skipped; Cycle 35 (5 cycles after 30): scheduled RUL inference runs
    assert all(a["inference"] is None for a in acks[30:34])
    assert acks[34]["inference"] is not None
    assert acks[34]["inference"]["reason"] == "scheduled"
    assert acks[34]["inference"]["observed_cycles"] == 35


# --- savepoint resilience & selective inference policy -----------------------------


def test_inference_failure_is_isolated_by_savepoint_and_keeps_the_reading(
    client: TestClient,
    settings: ApiSettings,
    gateway: InferenceGateway,
    engineer: User,
    make_machine: MachineFactory,
    db: Session,
) -> None:
    machine = make_machine("cnc_milling_machine", asset_tag="SIM-SAVEPOINT")
    mid = int(machine["id"])

    msg = ReadingMessage.model_validate(_reading_msg(mid, seq=1, snapshot=NORMAL_SNAPSHOT))
    service = StreamIngestionService(db, settings, gateway, RequestContext())
    with patch.object(
        gateway, "assess_health", side_effect=ServiceUnavailableError("Model temporarily offline")
    ):
        result = service.process(msg, engineer)

    assert result.reading_id is not None
    assert result.inference is None
    assert result.inference_error == {
        "code": "service_unavailable",
        "message": "Model temporarily offline",
    }
    # The reading itself was still committed!
    assert db.get(SensorReading, result.reading_id) is not None
    # And no ghost events were published
    assert db.query(MachineEvent).filter(MachineEvent.machine_id == mid).count() == 0


def test_selective_inference_policy_without_health_assessment(
    needs_models: None,
    database_url: URL,
    gateway: InferenceGateway,
    engineer: User,
    make_machine: MachineFactory,
    db: Session,
) -> None:
    machine = make_machine("cnc_milling_machine", asset_tag="SIM-NO-HEALTH")
    mid = int(machine["id"])

    custom_settings = make_settings(
        database_url,
        stream_update_health=False,
        stream_predict_failure=True,
        stream_detect_anomaly=True,
    )
    service = StreamIngestionService(db, custom_settings, gateway, RequestContext())
    msg = ReadingMessage.model_validate(_reading_msg(mid, seq=1, snapshot=NORMAL_SNAPSHOT))
    res = service.process(msg, engineer)

    assert res.reading_id is not None
    assert res.inference is not None
    assert "failure_probability" in res.inference
    assert "anomaly_score" in res.inference
    assert "health_assessment_id" not in res.inference
    assert res.events == []


# --- simulator client, CLI dry-run, and multi-machine streaming --------------------


def test_simulator_cli_list_scenarios_and_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["simulate", "--list-scenarios"]) == 0
    listed = capsys.readouterr().out
    assert "bearing_degradation" in listed and "thermal_overload" in listed

    assert (
        cli.main(
            [
                "simulate",
                "--dry-run",
                "--machines",
                "2",
                "--engines",
                "1",
                "--steps",
                "2",
                "--seed",
                "7",
            ]
        )
        == 0
    )
    lines = [line for line in capsys.readouterr().out.strip().splitlines() if line.strip()]
    assert len(lines) == 6  # (2 CNC machines + 1 engine) * 2 steps each


def test_multi_machine_concurrent_streaming_and_describe_reply(
    needs_models: None,
    client: TestClient,
    as_engineer: dict[str, str],
    ml_settings: MlSettings,
) -> None:
    # Register 2 simulated CNC machines and 1 C-MAPSS replay engine via ensure_machines
    runners = [
        ScenarioRunner(
            MachineConfig(machine_id="SIM-FLEET-001", seed=1, product_type="L"),
            get_scenario("thermal_overload"),
        ),
        ScenarioRunner(
            MachineConfig(machine_id="SIM-FLEET-002", seed=2, product_type="M"),
            get_scenario("bearing_degradation"),
        ),
    ]
    sources: list[Any] = [simulate.SimulatedMachineSource(r, steps=15) for r in runners]
    sources.append(
        simulate.EngineReplaySource(
            EngineReplay(ml_settings.raw_dir, "SIM-FLEET-ENG-001", subset="FD001", unit=2),
            steps=32,
        )
    )

    token = as_engineer["Authorization"].split(" ", 1)[1]
    ids = simulate.ensure_machines(client, token, sources)
    assert set(ids) == {"SIM-FLEET-001", "SIM-FLEET-002", "SIM-FLEET-ENG-001"}
    # Calling ensure_machines a second time reuses existing machines idempotently
    assert simulate.ensure_machines(client, token, sources) == ids

    # Stream all 3 sources over WebSockets against the app
    notable_lines: list[str] = []
    for source in sources:
        report = simulate.MachineReport(source.machine_id, source.label)
        with client.websocket_connect(f"{API}/ws/ingest", headers=as_engineer) as ws:
            assert ws.receive_json()["type"] == "ready"
            while (message := source.next_message()) is not None:
                message["stream_id"] = f"stream-{source.machine_id}"
                ws.send_json(message)
                reply = ws.receive_json()
                simulate._record(report, reply)
                notable_lines.extend(simulate.describe_reply(report, message, reply))
        assert report.acknowledged == source.steps
        assert report.rejected == 0
        assert report.inference_runs >= 1

    assert any("model run" in line for line in notable_lines)
    assert any("EVENT" in line for line in notable_lines)


def test_stream_source_reconnects_and_resends_unacknowledged_message() -> None:
    runner = ScenarioRunner(
        MachineConfig(machine_id="SIM-RECONN-1", seed=5), get_scenario("normal")
    )
    source = simulate.SimulatedMachineSource(runner, steps=3)
    seen_seqs: list[int] = []
    attempts = 0

    class FakeWs:
        def __init__(self, drop_on_first_send: bool) -> None:
            self._drop = drop_on_first_send
            self._stage = "ready"
            self._last_msg: dict[str, Any] = {}

        async def __aenter__(self) -> FakeWs:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def send(self, text: str) -> None:
            import json as _json

            self._last_msg = _json.loads(text)
            if self._drop:
                self._drop = False
                raise OSError("simulated connection drop before ack")

        async def recv(self) -> str:
            import json as _json

            if self._stage == "ready":
                self._stage = "streaming"
                return _json.dumps({"type": "ready"})
            seq = int(self._last_msg["seq"])
            dup = seq in seen_seqs
            seen_seqs.append(seq)
            return _json.dumps(
                {
                    "type": "ack",
                    "seq": seq,
                    "machine_id": 1,
                    "reading_id": None if dup else seq,
                    "duplicate": dup,
                    "inference": None,
                    "inference_error": None,
                    "events": [],
                    "ticket": None,
                }
            )

    def fake_connect(*_args: Any, **_kwargs: Any) -> FakeWs:
        nonlocal attempts
        attempts += 1
        return FakeWs(drop_on_first_send=(attempts == 1))

    with patch("predmaint_api.simulate.connect", side_effect=fake_connect):
        report = asyncio.run(
            simulate.stream_source(
                source,
                "ws://localhost:8000/api/v1/ws/ingest",
                "tok",
                interval=0.0,
                reconnect_delay=0.001,
            )
        )

    assert report.reconnects == 1
    assert report.acknowledged == 3
    assert seen_seqs == [1, 2, 3]


def test_event_hub_drops_oldest_when_slow_subscriber_queue_fills() -> None:
    hub = EventHub(queue_size=2, history=10)
    loop = asyncio.new_event_loop()
    try:
        hub.bind(loop)
        q = hub.subscribe(machine_ids=[7])
        other_q = hub.subscribe(machine_ids=[99])
        for i in range(4):
            hub._fan_out({"id": i, "machine_id": 7})
        assert hub.dropped == 2
        assert q.qsize() == 2
        assert other_q.qsize() == 0
        assert [q.get_nowait()["id"], q.get_nowait()["id"]] == [2, 3]
        hub.unsubscribe(q)
        hub.unsubscribe(other_q)
        assert hub.subscriber_count == 0
    finally:
        hub.bind(None)
        loop.close()
