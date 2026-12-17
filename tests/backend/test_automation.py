"""Maintenance automation: outbox, signed delivery, and the workflow-facing API.

Runs against the real test database. Deliveries go through an in-process HTTP
transport, so signing, retries and dead-lettering are exercised without n8n
(the live n8n workflows are tested in ``tests/automation``).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterator
from datetime import timedelta
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import Engine, func, select, update
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

from predmaint_api.config import ApiSettings
from predmaint_api.db.enums import (
    ActivityType,
    AutomationRunStatus,
    EventType,
    MachineCriticality,
    NotificationSeverity,
    OutboxStatus,
    RiskLevel,
    ScheduleOrigin,
    ScheduleType,
    TicketPriority,
    TicketSource,
    TicketStatus,
    UserRole,
)
from predmaint_api.db.models import (
    AnomalyEvent,
    AutomationOutbox,
    AutomationRun,
    Machine,
    MachineEvent,
    MaintenanceActivity,
    MaintenanceSchedule,
    MaintenanceTicket,
    ModelVersion,
    RulPrediction,
    User,
)
from predmaint_api.main import create_app
from predmaint_api.ml.gateway import InferenceGateway
from predmaint_api.services.automation import (
    DELIVERY_HEADER,
    PAYLOAD_SCHEMA,
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    OutboxDispatcher,
    sign_payload,
    verify_signature,
)
from predmaint_api.services.automation_policy import AutomationPolicy
from predmaint_api.services.base import utcnow
from predmaint_api.services.events import EventService

from .conftest import API, RISKY_SNAPSHOT, MachineFactory, UserFactory, auth_header, make_settings

KEY = "automation-key-for-tests-" + "k" * 24
SECRET = "webhook-secret-for-tests-" + "s" * 24
WEBHOOK = "http://n8n.test/webhook/predmaint/machine-event"
ENGINE_HEADERS = {"X-Automation-Key": KEY}


def automation_settings(database_url: URL, **overrides: Any) -> ApiSettings:
    options: dict[str, Any] = {
        "automation_enabled": True,
        "automation_ticket_mode": "n8n",
        "automation_api_key": KEY,
        "automation_webhook_secret": SECRET,
        "automation_webhook_url": WEBHOOK,
        "automation_dispatch_in_process": False,
        "automation_max_attempts": 3,
    }
    options.update(overrides)
    return make_settings(database_url, **options)


@pytest.fixture(scope="session")
def automation_app(database_url: URL, engine: Engine, gateway: InferenceGateway) -> FastAPI:
    return create_app(
        automation_settings(database_url), engine=engine, gateway=gateway, run_bootstrap=False
    )


@pytest.fixture
def auto(automation_app: FastAPI, app: FastAPI) -> Iterator[TestClient]:
    """Client of the automation-enabled app (``app`` is requested for table cleanup)."""
    with TestClient(automation_app, raise_server_exceptions=False) as client:
        yield client


def ref(key: str, **extra: Any) -> dict[str, Any]:
    return {"idempotency_key": key, "workflow": "test-workflow", "execution_id": "exec-1", **extra}


def emit_event(
    automation_app: FastAPI, machine_id: int, event_type: EventType = EventType.HEALTH_CHANGED
) -> int:
    """Raise a machine event through the app's own session factory (and its hooks)."""
    with automation_app.state.session_factory() as session:
        machine = session.get(Machine, machine_id)
        assert machine is not None
        data = EventService(session).emit(
            machine,
            event_type,
            NotificationSeverity.CRITICAL,
            f"{machine.asset_tag}: test event",
            "Raised by a test.",
            payload={"from": "healthy", "to": "critical"},
        )
        session.commit()
        return int(data["id"])


def set_risk(db: Session, machine_id: int, risk: RiskLevel | None, **fields: Any) -> None:
    db.execute(
        update(Machine)
        .where(Machine.id == machine_id)
        .values(current_risk_level=risk, last_assessed_at=utcnow(), **fields)
    )
    db.commit()


# --- signing ------------------------------------------------------------------------------


def test_signatures_bind_body_and_timestamp() -> None:
    body = b'{"event":1}'
    signature = sign_payload(SECRET, 1_700_000_000, body)
    assert signature.startswith("v1=") and len(signature) == 3 + 64
    ok = verify_signature(SECRET, "1700000000", body, signature, now=1_700_000_010)
    assert ok
    assert not verify_signature(SECRET, "1700000000", body + b" ", signature, now=1_700_000_010)
    assert not verify_signature("other-" + SECRET, "1700000000", body, signature, now=1_700_000_010)
    # Replayed after the tolerance window, or with a forged timestamp.
    assert not verify_signature(SECRET, "1700000000", body, signature, now=1_700_000_400)
    assert not verify_signature(SECRET, "1700000001", body, signature, now=1_700_000_010)
    assert not verify_signature(SECRET, None, body, signature)
    assert not verify_signature(SECRET, "not-a-number", body, signature)


# --- configuration --------------------------------------------------------------------------


def test_policy_defaults_follow_the_risk_ladder() -> None:
    policy = AutomationPolicy()
    assert policy.rule_for(RiskLevel.HEALTHY).action == "monitor"
    assert policy.rule_for(RiskLevel.WARNING).action == "inspection"
    high, critical = policy.rule_for(RiskLevel.HIGH), policy.rule_for(RiskLevel.CRITICAL)
    assert (high.action, high.priority, high.notify) == ("ticket", TicketPriority.HIGH, True)
    assert (critical.priority, critical.due_hours) == (TicketPriority.CRITICAL, 24)


def test_policy_is_configurable_and_validated(database_url: URL) -> None:
    custom = make_settings(
        database_url,
        automation_policy={
            "risk": {"warning": {"action": "monitor"}},
            "planning": {"cycles_per_day": 12, "window_days": {"high": 2}},
        },
    )
    policy = custom.automation_policy
    assert policy.rule_for(RiskLevel.WARNING).action == "monitor"
    assert policy.rule_for(RiskLevel.CRITICAL).action == "ticket"  # default kept
    assert policy.planning.window_days[RiskLevel.HIGH] == 2
    assert policy.planning.window_days[RiskLevel.CRITICAL] == 1  # default kept
    with pytest.raises(ValidationError, match="needs priority and due_hours"):
        AutomationPolicy.model_validate({"risk": {"high": {"action": "ticket"}}})
    with pytest.raises(ValidationError, match="at least 32 characters"):
        make_settings(database_url, automation_api_key="short")
    # The template ships the secrets empty: that means "not configured", not an error.
    blank = make_settings(database_url, automation_api_key="", automation_webhook_secret="")
    assert blank.automation_api_key is None and blank.automation_webhook_secret is None
    assert not blank.automation_delivery_configured


# --- authentication ---------------------------------------------------------------------------


def test_automation_endpoints_require_the_key(auto: TestClient, client: TestClient) -> None:
    assert auto.get(f"{API}/automation/policy").status_code == 401
    wrong = auto.get(f"{API}/automation/policy", headers={"X-Automation-Key": "x" * 40})
    assert wrong.status_code == 401
    assert wrong.json()["error"]["code"] == "not_authenticated"
    # A user token is not a substitute for the key.
    assert auto.get(f"{API}/automation/reports/maintenance").status_code == 401
    # The default app has no key configured: the automation API is off.
    off = client.get(f"{API}/automation/policy", headers=ENGINE_HEADERS)
    assert off.status_code == 503


def test_failed_key_attempts_are_rate_limited(
    database_url: URL, engine: Engine, gateway: InferenceGateway, app: FastAPI
) -> None:
    strict = create_app(
        automation_settings(database_url, auth_rate_limit_per_minute=3),
        engine=engine,
        gateway=gateway,
        run_bootstrap=False,
    )
    with TestClient(strict, raise_server_exceptions=False) as client:
        codes = [
            client.get(
                f"{API}/automation/policy", headers={"X-Automation-Key": "y" * 40}
            ).status_code
            for _ in range(5)
        ]
        assert codes[:3] == [401, 401, 401] and codes[3:] == [429, 429]
        # The right key still works for other clients' sake (limit is on failures).
        assert client.get(f"{API}/automation/policy", headers=ENGINE_HEADERS).status_code == 200


def test_policy_endpoint_serves_configuration(auto: TestClient) -> None:
    body = auto.get(f"{API}/automation/policy", headers=ENGINE_HEADERS).json()
    assert body["ticket_mode"] == "n8n"
    assert body["risk"]["critical"]["priority"] == "critical"
    assert body["event_risk_floor"]["critical_failure_predicted"] == "critical"
    assert "health_changed" in body["event_types"]


# --- outbox -------------------------------------------------------------------------------------


def test_events_are_queued_in_the_same_transaction(
    auto: TestClient,
    automation_app: FastAPI,
    app: FastAPI,
    db: Session,
    make_machine: MachineFactory,
) -> None:
    machine = make_machine()
    event_id = emit_event(automation_app, machine["id"])
    row = db.scalars(select(AutomationOutbox)).one()
    assert (row.event_id, row.status, row.attempts) == (event_id, OutboxStatus.PENDING, 0)

    # Event types outside the configured list are not delivered.
    emit_event(automation_app, machine["id"], EventType.RISK_CLEARED)
    assert db.scalar(select(func.count()).select_from(AutomationOutbox)) == 1

    # A rolled-back event leaves no outbox row behind.
    with automation_app.state.session_factory() as session:
        machine_row = session.get(Machine, machine["id"])
        assert machine_row is not None
        EventService(session).emit(
            machine_row, EventType.ANOMALY_DETECTED, NotificationSeverity.WARNING, "t", "m"
        )
        session.rollback()
    assert db.scalar(select(func.count()).select_from(AutomationOutbox)) == 1

    # The default app has automation off: its events are not queued at all.
    with app.state.session_factory() as session:
        machine_row = session.get(Machine, machine["id"])
        assert machine_row is not None
        EventService(session).emit(
            machine_row, EventType.HEALTH_CHANGED, NotificationSeverity.INFO, "t", "m"
        )
        session.commit()
    assert db.scalar(select(func.count()).select_from(AutomationOutbox)) == 1


class Receiver:
    """A scripted webhook: records requests and answers with queued responses."""

    def __init__(self, *responses: int | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        outcome = self.responses.pop(0) if self.responses else 200
        if isinstance(outcome, Exception):
            raise outcome
        return httpx.Response(outcome, json={"ok": outcome < 300})


def dispatcher_for(automation_app: FastAPI, receiver: Receiver) -> OutboxDispatcher:
    return OutboxDispatcher(
        automation_app.state.session_factory,
        automation_app.state.settings,
        client=httpx.Client(transport=httpx.MockTransport(receiver)),
        rng=random.Random(7),  # noqa: S311 - reproducible jitter in tests
    )


def make_due(db: Session) -> None:
    db.execute(update(AutomationOutbox).values(next_attempt_at=utcnow() - timedelta(seconds=1)))
    db.commit()


def test_delivery_is_signed_and_marked_delivered(
    auto: TestClient, automation_app: FastAPI, db: Session, make_machine: MachineFactory
) -> None:
    machine = make_machine(criticality="high")
    event_id = emit_event(automation_app, machine["id"])
    receiver = Receiver(200)
    report = dispatcher_for(automation_app, receiver).deliver_due()
    assert (report.attempted, report.delivered) == (1, 1)

    request = receiver.requests[0]
    assert str(request.url) == WEBHOOK
    body = request.content
    assert verify_signature(
        SECRET, request.headers[TIMESTAMP_HEADER], body, request.headers[SIGNATURE_HEADER]
    )
    payload = json.loads(body)
    assert payload["schema"] == PAYLOAD_SCHEMA
    assert payload["event"]["id"] == event_id
    assert payload["event"]["type"] == "health_changed"
    assert payload["machine"]["asset_tag"] == machine["asset_tag"]
    assert payload["machine"]["criticality"] == "high"
    assert request.headers[DELIVERY_HEADER] == str(payload["delivery_id"])

    row = db.scalars(select(AutomationOutbox)).one()
    assert row.status is OutboxStatus.DELIVERED and row.delivered_at is not None
    # Nothing left to do.
    assert dispatcher_for(automation_app, receiver).deliver_due().attempted == 0


def test_failed_deliveries_back_off_then_go_dead_and_can_be_retried(
    auto: TestClient,
    automation_app: FastAPI,
    db: Session,
    make_machine: MachineFactory,
    as_admin: dict[str, str],
    as_engineer: dict[str, str],
) -> None:
    machine = make_machine()
    emit_event(automation_app, machine["id"])
    receiver = Receiver(503, httpx.ConnectError("refused"), 500)
    dispatcher = dispatcher_for(automation_app, receiver)

    assert dispatcher.deliver_due().retrying == 1
    row = db.scalars(select(AutomationOutbox)).one()
    assert (row.attempts, row.status, row.last_status_code) == (1, OutboxStatus.PENDING, 503)
    assert row.next_attempt_at > utcnow()  # backing off: not due yet
    assert dispatcher.deliver_due().attempted == 0

    make_due(db)
    assert dispatcher.deliver_due().retrying == 1
    db.refresh(row)
    assert row.attempts == 2 and "ConnectError" in (row.last_error or "")

    make_due(db)
    assert dispatcher.deliver_due().dead == 1  # max_attempts is 3 in these tests
    db.refresh(row)
    assert row.status is OutboxStatus.DEAD

    # Backoff doubles and is capped.
    delays = [dispatcher.backoff_seconds(n) for n in (1, 2, 3, 20)]
    assert 4 <= delays[0] <= 6 and 8 <= delays[1] <= 12 and 16 <= delays[2] <= 24
    assert delays[3] <= automation_app.state.settings.automation_retry_max_seconds

    # Only admins see and retry the outbox.
    assert auto.get(f"{API}/automation/outbox", headers=as_engineer).status_code == 403
    listed = auto.get(f"{API}/automation/outbox?status=dead", headers=as_admin).json()
    assert listed["total"] == 1 and listed["items"][0]["event_type"] == "health_changed"
    retried = auto.post(f"{API}/automation/outbox/{row.id}/retry", headers=as_admin)
    assert retried.status_code == 200 and retried.json()["status"] == "pending"
    assert dispatcher.deliver_due().delivered == 1
    again = auto.post(f"{API}/automation/outbox/{row.id}/retry", headers=as_admin)
    assert again.status_code == 409

    status = auto.get(f"{API}/automation/status", headers=as_engineer).json()
    assert status["enabled"] and status["delivery_configured"] and status["ticket_mode"] == "n8n"
    assert status["outbox"]["delivered"] == 1 and status["last_delivered_at"] is not None


# --- tickets ------------------------------------------------------------------------------------


def ticket_body(machine_id: int, key: str, **overrides: Any) -> dict[str, Any]:
    body = ref(
        key,
        machine_id=machine_id,
        risk_level="critical",
        priority="critical",
        condition="critical risk",
        recommended_action="Stop the machine and inspect the spindle.",
        evidence="failure probability 93.1%",
        due_hours=24,
        event_id=None,
    )
    body.update(overrides)
    return body


def test_ticket_is_created_once_and_assigned_by_workload(
    auto: TestClient,
    db: Session,
    make_machine: MachineFactory,
    make_user: UserFactory,
    engineer: User,
) -> None:
    busy = make_user(UserRole.ENGINEER, full_name="Busy Engineer")
    free = make_user(UserRole.ENGINEER, full_name="Free Engineer")
    make_user(UserRole.ENGINEER, full_name="Inactive Engineer", is_active=False)
    machine = make_machine()
    other = make_machine()
    # Workloads: busy 2 items, the fixture engineer 1, free 0.
    for assignee in (busy, busy, engineer):
        db.add(
            MaintenanceTicket(
                machine_id=other["id"],
                title="Existing work",
                priority=TicketPriority.LOW,
                assigned_to_id=assignee.id,
            )
        )
    db.commit()

    first = auto.post(
        f"{API}/automation/tickets",
        json=ticket_body(machine["id"], "evt:1:ticket"),
        headers=ENGINE_HEADERS,
    )
    assert first.status_code == 200, first.text
    created = first.json()
    assert created["action"] == "created" and not created["duplicate"]
    assert created["ticket"]["priority"] == "critical"
    assert created["ticket"]["assigned_to"]["id"] == free.id
    assert created["assigned_now"] is True

    # The same key again: the stored result, no second ticket.
    repeat = auto.post(
        f"{API}/automation/tickets",
        json=ticket_body(machine["id"], "evt:1:ticket"),
        headers=ENGINE_HEADERS,
    ).json()
    assert repeat["duplicate"] is True and repeat["ticket"]["id"] == created["ticket"]["id"]

    # Another event for the same unresolved condition: confirmed, not duplicated.
    confirmed = auto.post(
        f"{API}/automation/tickets",
        json=ticket_body(machine["id"], "evt:2:ticket"),
        headers=ENGINE_HEADERS,
    ).json()
    assert (
        confirmed["action"] == "already_open"
        and confirmed["ticket"]["id"] == created["ticket"]["id"]
    )
    tickets = db.scalars(
        select(MaintenanceTicket).where(MaintenanceTicket.machine_id == machine["id"])
    ).all()
    assert len(tickets) == 1 and tickets[0].source is TicketSource.AUTOMATIC
    runs = {r.idempotency_key: r for r in db.scalars(select(AutomationRun))}
    assert runs["evt:1:ticket"].status is AutomationRunStatus.SUCCEEDED
    assert runs["evt:2:ticket"].status is AutomationRunStatus.SKIPPED  # nothing changed
    assert runs["evt:1:ticket"].execution_id == "exec-1"


def test_machine_context_reports_stored_results_and_this_events_runs(
    auto: TestClient,
    automation_app: FastAPI,
    make_machine: MachineFactory,
    engineer: User,
) -> None:
    machine = make_machine()
    event_id = emit_event(automation_app, machine["id"])
    url = f"{API}/automation/machines/{machine['id']}/context"
    fresh = auto.get(f"{url}?event_id={event_id}", headers=ENGINE_HEADERS).json()
    assert fresh["event_runs"] == [] and fresh["assessment"] is None
    assert fresh["machine"]["asset_tag"] == machine["asset_tag"]

    key = f"machine-event:{event_id}:ticket"
    auto.post(
        f"{API}/automation/tickets",
        json=ticket_body(machine["id"], key, event_id=event_id),
        headers=ENGINE_HEADERS,
    )
    redelivered = auto.get(f"{url}?event_id={event_id}", headers=ENGINE_HEADERS).json()
    assert [r["idempotency_key"] for r in redelivered["event_runs"]] == [key]
    assert redelivered["event_runs"][0]["notified"] is False
    assert redelivered["active_tickets"][0]["priority"] == "critical"
    other = auto.get(f"{url}?event_id={event_id + 1000}", headers=ENGINE_HEADERS).json()
    assert other["event_runs"] == []
    missing = auto.get(f"{url}?assessment_id=999999", headers=ENGINE_HEADERS)
    assert missing.status_code == 404


def test_ticket_priority_escalates(
    auto: TestClient, db: Session, make_machine: MachineFactory, engineer: User
) -> None:
    machine = make_machine()
    high = ticket_body(
        machine["id"], "evt:10:ticket", risk_level="high", priority="high", due_hours=72
    )
    first = auto.post(f"{API}/automation/tickets", json=high, headers=ENGINE_HEADERS).json()
    assert first["ticket"]["priority"] == "high"
    escalated = auto.post(
        f"{API}/automation/tickets",
        json=ticket_body(machine["id"], "evt:11:ticket"),
        headers=ENGINE_HEADERS,
    ).json()
    assert escalated["action"] == "escalated"
    assert escalated["ticket"]["priority"] == "critical"
    assert escalated["ticket"]["id"] == first["ticket"]["id"]


def test_failed_ticket_attempts_are_recorded_and_retryable(
    auto: TestClient, db: Session, make_machine: MachineFactory, engineer: User
) -> None:
    machine = make_machine()
    db.execute(
        update(Machine)
        .where(Machine.id == machine["id"])
        .values(is_active=False, deactivated_at=utcnow())
    )
    db.commit()
    body = ticket_body(machine["id"], "evt:20:ticket")
    refused = auto.post(f"{API}/automation/tickets", json=body, headers=ENGINE_HEADERS)
    assert refused.status_code == 409
    run = db.scalars(select(AutomationRun)).one()
    assert run.status is AutomationRunStatus.FAILED and "deactivated" in (run.error or "")

    db.execute(
        update(Machine)
        .where(Machine.id == machine["id"])
        .values(is_active=True, deactivated_at=None)
    )
    db.commit()
    retried = auto.post(f"{API}/automation/tickets", json=body, headers=ENGINE_HEADERS)
    assert retried.status_code == 200 and retried.json()["action"] == "created"
    db.refresh(run)
    status: AutomationRunStatus = run.status  # re-read after refresh
    assert status is AutomationRunStatus.SUCCEEDED and run.attempts == 2 and run.error is None

    missing = auto.post(
        f"{API}/automation/tickets",
        json=ticket_body(999_999, "evt:21:ticket"),
        headers=ENGINE_HEADERS,
    )
    assert missing.status_code == 404
    invalid = auto.post(
        f"{API}/automation/tickets",
        json=ticket_body(machine["id"], "bad key!"),
        headers=ENGINE_HEADERS,
    )
    assert invalid.status_code == 422


# --- inspections and runs ---------------------------------------------------------------


def test_inspection_is_recommended_once(
    auto: TestClient, db: Session, make_machine: MachineFactory, engineer: User
) -> None:
    machine = make_machine()
    body = ref(
        "evt:30:inspection",
        machine_id=machine["id"],
        risk_level="warning",
        reason="Warning risk: tool wear is high.",
        due_in_days=7,
    )
    created = auto.post(f"{API}/automation/inspections", json=body, headers=ENGINE_HEADERS).json()
    assert created["action"] == "created"
    assert created["schedule"]["origin"] == "risk_inspection"
    assert created["schedule"]["assigned_to"]["id"] == engineer.id
    body["idempotency_key"] = "evt:31:inspection"
    again = auto.post(f"{API}/automation/inspections", json=body, headers=ENGINE_HEADERS).json()
    assert again["action"] == "already_scheduled"
    assert again["schedule"]["id"] == created["schedule"]["id"]
    schedules = db.scalars(select(MaintenanceSchedule)).all()
    assert len(schedules) == 1 and schedules[0].schedule_type is ScheduleType.INSPECTION


def test_runs_are_recorded_and_merged(auto: TestClient, db: Session) -> None:
    body = ref("evt:40:decision", status="skipped", action="monitor", detail={"risk": "healthy"})
    first = auto.post(f"{API}/automation/runs", json=body, headers=ENGINE_HEADERS)
    assert first.status_code == 200 and first.json()["status"] == "skipped"
    update_body = ref(
        "evt:40:decision", status="succeeded", notified=True, detail={"telegram": "sent"}
    )
    merged = auto.post(f"{API}/automation/runs", json=update_body, headers=ENGINE_HEADERS).json()
    assert merged["result"] == {"risk": "healthy", "telegram": "sent"}
    assert merged["notified"] is True and merged["action"] == "monitor"
    assert db.scalar(select(func.count()).select_from(AutomationRun)) == 1


def test_runs_about_unknown_records_are_still_recorded(auto: TestClient, db: Session) -> None:
    body = ref(
        "evt:404:failure", event_id=987_654, machine_id=987_654, status="failed", error="404"
    )
    recorded = auto.post(f"{API}/automation/runs", json=body, headers=ENGINE_HEADERS)
    assert recorded.status_code == 200, recorded.text
    run = recorded.json()
    assert run["event_id"] is None and run["machine_id"] is None
    assert run["result"]["unknown_references"] == {"event_id": 987_654, "machine_id": 987_654}


def test_people_can_list_runs(
    auto: TestClient, as_viewer: dict[str, str], as_engineer: dict[str, str]
) -> None:
    auto.post(
        f"{API}/automation/runs",
        json=ref("evt:41:decision", status="skipped", action="monitor"),
        headers=ENGINE_HEADERS,
    )
    assert auto.get(f"{API}/automation/runs", headers=as_viewer).status_code == 403
    page = auto.get(f"{API}/automation/runs?action=monitor", headers=as_engineer).json()
    assert page["total"] == 1 and page["items"][0]["idempotency_key"] == "evt:41:decision"


# --- reminders ------------------------------------------------------------------------------


def test_reminders_are_claimed_once_per_due_date(
    auto: TestClient, db: Session, make_machine: MachineFactory, engineer: User
) -> None:
    machine = make_machine()
    now = utcnow()
    soon = MaintenanceTicket(
        machine_id=machine["id"],
        title="Due soon",
        priority=TicketPriority.HIGH,
        due_at=now + timedelta(hours=3),
    )
    overdue = MaintenanceTicket(
        machine_id=machine["id"],
        title="Overdue",
        priority=TicketPriority.LOW,
        due_at=now - timedelta(hours=2),
    )
    later = MaintenanceTicket(
        machine_id=machine["id"], title="Later", due_at=now + timedelta(days=5)
    )
    done = MaintenanceTicket(
        machine_id=machine["id"],
        title="Done",
        due_at=now,
        status=TicketStatus.RESOLVED,
        resolved_at=now,
    )
    schedule = MaintenanceSchedule(
        machine_id=machine["id"], title="Calibrate", next_due_at=now + timedelta(hours=10)
    )
    db.add_all([soon, overdue, later, done, schedule])
    db.commit()

    claim = {"workflow": "reminders", "execution_id": "e1", "window_hours": 24}
    first = auto.post(
        f"{API}/automation/reminders/claim", json=claim, headers=ENGINE_HEADERS
    ).json()
    titles = {item["title"]: item for item in first["claimed"]}
    assert set(titles) == {"Due soon", "Overdue", "Calibrate"}
    assert titles["Overdue"]["overdue"] is True and titles["Due soon"]["overdue"] is False
    # Unconfirmed claims are not handed out again straight away...
    second = auto.post(
        f"{API}/automation/reminders/claim", json=claim, headers=ENGINE_HEADERS
    ).json()
    assert second["claimed"] == []
    # ...but are after the reclaim delay (the notification never got confirmed).
    db.execute(
        update(AutomationRun)
        .where(AutomationRun.result["title"].astext == "Calibrate")
        .values(updated_at=utcnow() - timedelta(minutes=20))
    )
    db.commit()
    third = auto.post(
        f"{API}/automation/reminders/claim", json=claim, headers=ENGINE_HEADERS
    ).json()
    assert [item["title"] for item in third["claimed"]] == ["Calibrate"]

    keys = [item["key"] for item in first["claimed"]]
    confirmed = auto.post(
        f"{API}/automation/reminders/confirm",
        json={"keys": keys, "delivered": True},
        headers=ENGINE_HEADERS,
    ).json()
    assert confirmed == {"confirmed": 3}
    db.execute(update(AutomationRun).values(updated_at=utcnow() - timedelta(hours=1)))
    db.commit()
    assert (
        auto.post(f"{API}/automation/reminders/claim", json=claim, headers=ENGINE_HEADERS).json()[
            "claimed"
        ]
        == []
    )
    # A new due date is a new reminder.
    db.execute(
        update(MaintenanceTicket)
        .where(MaintenanceTicket.id == soon.id)
        .values(due_at=now + timedelta(hours=5))
    )
    db.commit()
    fresh = auto.post(
        f"{API}/automation/reminders/claim", json=claim, headers=ENGINE_HEADERS
    ).json()
    assert [item["title"] for item in fresh["claimed"]] == ["Due soon"]


# --- report -----------------------------------------------------------------------------------


def test_report_matches_the_database(
    auto: TestClient,
    db: Session,
    make_machine: MachineFactory,
    engineer: User,
    models_available: bool,
) -> None:
    machines = [make_machine() for _ in range(5)]
    set_risk(db, machines[0]["id"], RiskLevel.HEALTHY)
    set_risk(db, machines[1]["id"], RiskLevel.WARNING)
    set_risk(db, machines[2]["id"], RiskLevel.CRITICAL)
    set_risk(db, machines[3]["id"], RiskLevel.HIGH)
    db.execute(
        update(Machine)
        .where(Machine.id == machines[4]["id"])
        .values(is_active=False, deactivated_at=utcnow())
    )
    now = utcnow()
    open_ticket = MaintenanceTicket(
        machine_id=machines[2]["id"],
        title="Open",
        priority=TicketPriority.CRITICAL,
        due_at=now - timedelta(hours=1),
    )
    old = MaintenanceTicket(machine_id=machines[3]["id"], title="Old", priority=TicketPriority.HIGH)
    db.add_all([open_ticket, old])
    db.flush()
    db.execute(
        update(MaintenanceTicket)
        .where(MaintenanceTicket.id == old.id)
        .values(created_at=now - timedelta(days=3))
    )
    db.add(
        MaintenanceActivity(
            ticket_id=open_ticket.id,
            activity_type=ActivityType.INSPECTION,
            description="Checked the spindle",
            performed_by_id=engineer.id,
            performed_at=now - timedelta(hours=2),
        )
    )
    db.add(
        MaintenanceActivity(
            ticket_id=old.id,
            activity_type=ActivityType.NOTE,
            description="Too old for the report",
            performed_at=now - timedelta(days=2),
        )
    )
    for _ in range(2):
        db.add(
            MachineEvent(
                machine_id=machines[2]["id"],
                event_type=EventType.ANOMALY_DETECTED,
                severity=NotificationSeverity.WARNING,
                title="anomaly",
                message="m",
            )
        )
    version = db.scalars(select(ModelVersion)).first()
    if version is not None:
        for offset, is_anomaly in ((1, True), (2, True), (50, True), (3, False)):
            db.add(
                AnomalyEvent(
                    machine_id=machines[1]["id"],
                    model_version_id=version.id,
                    anomaly_score=0.9,
                    is_anomaly=is_anomaly,
                    anomaly_threshold=0.5,
                    top_deviating_features=[],
                    created_at=now - timedelta(hours=offset),
                )
            )
    db.commit()

    report = auto.get(
        f"{API}/automation/reports/maintenance?hours=24", headers=ENGINE_HEADERS
    ).json()
    assert report["machines"] == {
        "monitored": 4,
        "inactive": 1,
        "by_risk": {"healthy": 1, "warning": 1, "high": 1, "critical": 1},
        "unassessed": 0,
    }
    assert report["tickets"]["open"] == 2
    assert report["tickets"]["open_by_priority"]["critical"] == 1
    assert report["tickets"]["overdue"] == 1
    assert report["tickets"]["opened_in_period"] == 1
    assert report["anomalies"]["anomaly_events"] == 2
    if version is not None:
        assert report["anomalies"]["new_detections"] == 2  # the 50-hour-old one is outside
        assert report["anomalies"]["machines_with_new_detections"] == 1
    assert [a["description"] for a in report["recent_activities"]] == ["Checked the spindle"]
    assert report["recent_activities"][0]["performed_by"] == engineer.full_name
    assert [m["risk_level"] for m in report["attention"]] == ["critical", "high"]
    # Independent check of the open-ticket figure straight from the table.
    assert report["tickets"]["open"] == db.scalar(
        select(func.count()).where(MaintenanceTicket.status.in_(["open", "in_progress", "on_hold"]))
    )


# --- planning ---------------------------------------------------------------------------------


def plan(client: TestClient, **body: Any) -> dict[str, Any]:
    response = client.post(f"{API}/automation/maintenance-plan", json=body, headers=ENGINE_HEADERS)
    assert response.status_code == 200, response.text
    result: dict[str, Any] = response.json()
    return result


def decisions_by_tag(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {d["machine"]["asset_tag"]: d for d in result["decisions"]}


def test_planner_schedules_by_risk_and_criticality_once(
    auto: TestClient,
    db: Session,
    make_machine: MachineFactory,
    make_user: UserFactory,
    engineer: User,
    as_engineer: dict[str, str],
) -> None:
    second_engineer = make_user(UserRole.ENGINEER, full_name="Second")
    critical = make_machine(criticality="critical")
    high = make_machine()
    healthy = make_machine()
    unassessed = make_machine()
    set_risk(db, critical["id"], RiskLevel.CRITICAL)
    set_risk(db, high["id"], RiskLevel.HIGH)
    set_risk(db, healthy["id"], RiskLevel.HEALTHY)
    del unassessed

    preview = auto.post(f"{API}/automation/maintenance-plan/preview", headers=as_engineer).json()
    assert preview["dry_run"] is True
    assert db.scalar(select(func.count()).select_from(MaintenanceSchedule)) == 0

    result = plan(auto, dry_run=False, workflow="planner", idempotency_key="plan:run:1")
    by_tag = decisions_by_tag(result)
    assert set(by_tag) == {critical["asset_tag"], high["asset_tag"], healthy["asset_tag"]}
    assert by_tag[healthy["asset_tag"]]["outcome"] == "not_needed"
    assert by_tag[critical["asset_tag"]]["outcome"] == "created"
    assert by_tag[high["asset_tag"]]["outcome"] == "created"
    # Critical risk (1 day) on a critical machine (x0.5) is due in about 12 hours.
    schedules = {s.machine_id: s for s in db.scalars(select(MaintenanceSchedule))}
    critical_due = schedules[critical["id"]].next_due_at - utcnow()
    assert timedelta(hours=11) < critical_due < timedelta(hours=13)
    high_due = schedules[high["id"]].next_due_at - utcnow()
    assert timedelta(days=2, hours=23) < high_due < timedelta(days=3, hours=1)
    assert all(s.origin is ScheduleOrigin.RISK_PLAN for s in schedules.values())
    # The most urgent machine is planned first; work is spread over engineers.
    assert schedules[critical["id"]].assigned_to_id == engineer.id
    assert schedules[high["id"]].assigned_to_id == second_engineer.id
    assert "not a predicted failure date" in (schedules[critical["id"]].description or "")

    # Running again changes nothing: the jobs exist already.
    second = plan(auto, dry_run=False, workflow="planner", idempotency_key="plan:run:2")
    assert second["summary"] == {"covered": 2, "not_needed": 1}
    assert db.scalar(select(func.count()).select_from(MaintenanceSchedule)) == 2
    # Repeating a run's key replays its result.
    replay = plan(auto, dry_run=False, workflow="planner", idempotency_key="plan:run:1")
    assert replay["duplicate"] is True

    # A machine that becomes more urgent has its planned job moved earlier.
    set_risk(db, high["id"], RiskLevel.CRITICAL)
    moved = decisions_by_tag(plan(auto, dry_run=False, machine_id=high["id"]))
    assert moved[high["asset_tag"]]["outcome"] == "rescheduled"
    db.expire_all()
    assert db.get(MaintenanceSchedule, schedules[high["id"]].id).next_due_at - utcnow() < timedelta(  # type: ignore[union-attr]
        days=1, minutes=1
    )
    assert db.scalar(select(func.count()).select_from(MaintenanceSchedule)) == 2


def test_planner_respects_existing_manual_schedules(
    auto: TestClient, db: Session, make_machine: MachineFactory, engineer: User
) -> None:
    machine = make_machine()
    set_risk(db, machine["id"], RiskLevel.HIGH)
    db.add(
        MaintenanceSchedule(
            machine_id=machine["id"],
            title="Weekly service tomorrow",
            next_due_at=utcnow() + timedelta(days=1),
        )
    )
    db.commit()
    result = decisions_by_tag(plan(auto, dry_run=False))
    assert result[machine["asset_tag"]]["outcome"] == "covered"
    assert db.scalar(select(func.count()).select_from(MaintenanceSchedule)) == 1


def test_planner_counts_open_tickets_due_in_time_as_the_same_job(
    auto: TestClient, db: Session, make_machine: MachineFactory, engineer: User
) -> None:
    due_soon, due_late, no_due = make_machine(), make_machine(), make_machine()
    for machine in (due_soon, due_late, no_due):
        set_risk(db, machine["id"], RiskLevel.CRITICAL)
    now = utcnow()
    db.add_all(
        [
            MaintenanceTicket(
                machine_id=due_soon["id"], title="Fix it", due_at=now + timedelta(hours=6)
            ),
            MaintenanceTicket(
                machine_id=due_late["id"], title="Later", due_at=now + timedelta(days=10)
            ),
            MaintenanceTicket(machine_id=no_due["id"], title="Someday"),
        ]
    )
    db.commit()
    result = decisions_by_tag(plan(auto, dry_run=False))
    assert result[due_soon["asset_tag"]]["outcome"] == "covered"
    assert result[due_soon["asset_tag"]]["ticket"]["title"] == "Fix it"
    # A ticket due after the target, or with no due date, does not cover it.
    assert result[due_late["asset_tag"]]["outcome"] == "created"
    assert result[no_due["asset_tag"]]["outcome"] == "created"


def test_planner_uses_rul_only_when_cycles_convert_to_days(
    database_url: URL,
    engine: Engine,
    gateway: InferenceGateway,
    auto: TestClient,
    db: Session,
    make_machine: MachineFactory,
    engineer: User,
) -> None:
    version = db.scalars(select(ModelVersion)).first()
    if version is None:
        pytest.skip("no model versions registered")
    machine = make_machine(type_code="turbofan_fd001")
    set_risk(db, machine["id"], RiskLevel.WARNING)
    db.add(
        RulPrediction(
            machine_id=machine["id"],
            model_version_id=version.id,
            subset="FD001",
            observed_cycles=150,
            predicted_rul_cycles=40.0,
            rul_upper_cap=125,
            risk_level=RiskLevel.WARNING,
            model_family="lstm",
            top_factors=[],
        )
    )
    db.commit()

    # Without cycles_per_day the RUL is reported but does not set a date.
    default = decisions_by_tag(plan(auto, dry_run=True))[machine["asset_tag"]]
    assert default["rul_cycles"] == 40.0
    assert any("no date derived" in line for line in default["basis"])
    assert default["target_due_at"] > (utcnow() + timedelta(days=13)).isoformat()

    # 40 cycles at 10 cycles/day with safety 0.5 -> 2 days, sooner than 14.
    tuned = create_app(
        automation_settings(database_url, automation_policy={"planning": {"cycles_per_day": 10}}),
        engine=engine,
        gateway=gateway,
        run_bootstrap=False,
    )
    with TestClient(tuned, raise_server_exceptions=False) as client:
        decision = decisions_by_tag(plan(client, dry_run=True))[machine["asset_tag"]]
    assert any("= 2.0 days" in line for line in decision["basis"])
    due = decision["target_due_at"]
    assert (utcnow() + timedelta(days=1, hours=23)).isoformat() < due
    assert due < (utcnow() + timedelta(days=2, hours=1)).isoformat()


# --- ticket ownership ----------------------------------------------------------------------


AssessFn = Callable[[TestClient, dict[str, str], int], dict[str, Any]]


def assess_risky(client: TestClient, headers: dict[str, str], machine_id: int) -> dict[str, Any]:
    response = client.post(
        f"{API}/machines/{machine_id}/health-assessments",
        json={"snapshot": RISKY_SNAPSHOT},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    result: dict[str, Any] = response.json()
    return result


def test_in_n8n_mode_the_api_opens_no_tickets_and_queues_events(
    needs_models: None,
    auto: TestClient,
    automation_app: FastAPI,
    db: Session,
    make_machine: MachineFactory,
    engineer: User,
) -> None:
    machine = make_machine()
    headers = auth_header(engineer, automation_app.state.settings)
    result = assess_risky(auto, headers, machine["id"])
    assert result["overall_risk_level"] in ("high", "critical")
    assert result["ticket"] is None
    assert db.scalar(select(func.count()).select_from(MaintenanceTicket)) == 0
    queued = db.scalars(select(AutomationOutbox)).all()
    types = {row.event.event_type for row in queued}
    assert EventType.HEALTH_CHANGED in types


def test_in_api_mode_the_api_still_opens_tickets(
    needs_models: None,
    client: TestClient,
    db: Session,
    make_machine: MachineFactory,
    as_engineer: dict[str, str],
) -> None:
    machine = make_machine()
    result = assess_risky(client, as_engineer, machine["id"])
    assert result["ticket"] is not None and result["ticket"]["action"] == "created"
    assert db.scalar(select(func.count()).select_from(AutomationOutbox)) == 0


def test_machine_criticality_is_stored_and_editable(
    client: TestClient, make_machine: MachineFactory, as_engineer: dict[str, str]
) -> None:
    machine = make_machine(criticality="critical")
    assert machine["criticality"] == "critical"
    assert make_machine()["criticality"] == "medium"
    edited = client.patch(
        f"{API}/machines/{machine['id']}", json={"criticality": "low"}, headers=as_engineer
    )
    assert edited.json()["criticality"] == MachineCriticality.LOW.value
    nulled = client.patch(
        f"{API}/machines/{machine['id']}", json={"criticality": None}, headers=as_engineer
    )
    assert nulled.status_code == 422


# --- concurrency ------------------------------------------------------------------------


def _parallel(app: FastAPI, bodies: list[dict[str, Any]], path: str) -> list[httpx.Response]:
    from concurrent.futures import ThreadPoolExecutor

    def send(body: dict[str, Any]) -> httpx.Response:
        with TestClient(app, raise_server_exceptions=False) as client:
            response: httpx.Response = client.post(
                f"{API}{path}", json=body, headers=ENGINE_HEADERS
            )
            return response

    with ThreadPoolExecutor(max_workers=len(bodies)) as pool:
        return list(pool.map(send, bodies))


def test_simultaneous_redeliveries_open_exactly_one_ticket(
    auto: TestClient,
    automation_app: FastAPI,
    db: Session,
    make_machine: MachineFactory,
    engineer: User,
) -> None:
    machine = make_machine()
    # The same event delivered six times at once (the same key)...
    same = _parallel(
        automation_app, [ticket_body(machine["id"], "evt:50:ticket")] * 6, "/automation/tickets"
    )
    assert all(r.status_code in (200, 409) for r in same), [r.text for r in same]
    ok = [r.json() for r in same if r.status_code == 200]
    assert sum(1 for r in ok if not r["duplicate"]) == 1
    # ...and six different events for the same machine at once.
    different = _parallel(
        automation_app,
        [ticket_body(machine["id"], f"evt:{60 + n}:ticket") for n in range(6)],
        "/automation/tickets",
    )
    assert [r.status_code for r in different] == [200] * 6, [r.text for r in different]
    assert {r.json()["action"] for r in different} == {"already_open"}
    assert db.scalar(select(func.count()).where(MaintenanceTicket.machine_id == machine["id"])) == 1
    assert (
        db.scalar(
            select(func.count()).where(
                AutomationRun.idempotency_key == "evt:50:ticket",
                AutomationRun.status == AutomationRunStatus.SUCCEEDED,
            )
        )
        == 1
    )


# --- prompt delivery ---------------------------------------------------------------------


def test_committing_queued_events_wakes_the_dispatcher(
    automation_app: FastAPI, engine: Engine, db: Session, make_machine: MachineFactory
) -> None:
    from sqlalchemy.orm import sessionmaker

    from predmaint_api.services.automation import attach_automation_outbox

    machine = make_machine()
    calls: list[int] = []
    factory = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    attach_automation_outbox(
        factory, automation_app.state.settings, on_committed=lambda: calls.append(1)
    )

    def raise_event(event_type: EventType, *, commit: bool) -> None:
        with factory() as session:
            row = session.get(Machine, machine["id"])
            assert row is not None
            EventService(session).emit(row, event_type, NotificationSeverity.INFO, "t", "m")
            session.commit() if commit else session.rollback()

    raise_event(EventType.HEALTH_CHANGED, commit=False)
    assert calls == []  # rolled back: nothing to deliver
    raise_event(EventType.RISK_CLEARED, commit=True)
    assert calls == []  # not a configured event type
    raise_event(EventType.HEALTH_CHANGED, commit=True)
    assert calls == [1]


def test_the_delivery_loop_delivers_new_events_without_waiting_for_its_poll(
    auto: TestClient, automation_app: FastAPI, db: Session, make_machine: MachineFactory
) -> None:
    import asyncio
    import time

    from predmaint_api.services.automation import attach_automation_outbox, run_dispatcher

    machine = make_machine()
    receiver = Receiver()
    dispatcher = dispatcher_for(automation_app, receiver)
    from sqlalchemy.orm import sessionmaker

    factory = sessionmaker(bind=automation_app.state.engine, expire_on_commit=False)
    attach_automation_outbox(factory, automation_app.state.settings, on_committed=dispatcher.wake)

    async def scenario() -> float:
        stop = asyncio.Event()
        loop_task = asyncio.create_task(run_dispatcher(dispatcher, 60.0, stop))
        await asyncio.sleep(0.3)  # the loop's first (empty) pass is done; next poll in 60 s
        started = time.monotonic()

        def raise_event() -> None:
            with factory() as session:
                row = session.get(Machine, machine["id"])
                assert row is not None
                EventService(session).emit(
                    row, EventType.HEALTH_CHANGED, NotificationSeverity.CRITICAL, "t", "m"
                )
                session.commit()

        await asyncio.to_thread(raise_event)
        while not receiver.requests and time.monotonic() - started < 10:
            await asyncio.sleep(0.05)
        elapsed = time.monotonic() - started
        stop.set()
        await loop_task
        return elapsed

    elapsed = asyncio.run(scenario())
    assert receiver.requests, "the event was not delivered"
    assert elapsed < 3, f"delivery took {elapsed:.1f}s; the loop should wake on commit"
    assert db.scalars(select(AutomationOutbox)).one().status is OutboxStatus.DELIVERED


def test_the_env_template_loads_once_the_jwt_secret_is_set(
    repo_root: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Copying .env.example and setting only the required JWT secret must work."""
    monkeypatch.setenv("PDM_API_JWT_SECRET", "template-check-" + "x" * 32)
    settings = ApiSettings(_env_file=repo_root / ".env.example")  # type: ignore[call-arg]
    assert settings.automation_enabled is False
    assert settings.automation_api_key is None
    assert settings.automation_ticket_mode == "api"
    assert settings.automation_policy.rule_for(RiskLevel.CRITICAL).action == "ticket"
