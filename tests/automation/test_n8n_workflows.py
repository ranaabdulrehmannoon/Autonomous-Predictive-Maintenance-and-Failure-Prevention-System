"""The n8n workflows, end to end against the running stack.

Each scenario starts where production starts: a real model assessment through
the API. The event travels through the outbox to n8n, n8n reads the stored
results back and acts through the automation API, and notifications land in
the mock sink. Run with::

    uv run pytest tests/automation --automation-live -v
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

import httpx
from sqlalchemy import func, select

from predmaint_api.db.enums import ACTIVE_TICKET_STATUSES, RiskLevel
from predmaint_api.db.models import AutomationOutbox, Machine, MaintenanceTicket
from predmaint_api.services.automation import delivery_payload

from .conftest import N8N, Live, compact, compose, wait_for

MachineFactory = Callable[..., dict[str, Any]]
WEBHOOKS = [
    "predmaint/machine-event",
    "predmaint/run/reminders",
    "predmaint/run/daily-summary",
    "predmaint/run/weekly-report",
    "predmaint/run/maintenance-plan",
]
EXPECTED_WORKFLOWS = {
    "pmNotify00000001",
    "pmErrorHandler01",
    "pmMachineEvent01",
    "pmReminders00001",
    "pmDailySummary01",
    "pmWeeklyReport01",
    "pmScheduler00001",
}


def stored_event_body(live: Live, outbox_id: int) -> bytes:
    """The exact body the API delivers for an outbox entry."""
    with live.factory() as session:
        row = session.get(AutomationOutbox, outbox_id)
        assert row is not None
        return compact(delivery_payload(row))


def decision_runs(live: Live, machine_id: int) -> dict[str, dict[str, Any]]:
    return {run["idempotency_key"]: run for run in live.runs(machine_id)}


# --- infrastructure ----------------------------------------------------------------------


def test_n8n_is_healthy_with_every_workflow_imported_and_published(live: Live) -> None:
    assert httpx.get(f"{N8N}/healthz", timeout=5).status_code == 200
    assert httpx.get(f"{N8N}/healthz/readiness", timeout=5).status_code == 200
    listed = compose("exec", "-T", "n8n", "n8n", "list:workflow")
    assert listed.returncode == 0, listed.stderr
    ids = {line.split("|")[0] for line in listed.stdout.splitlines() if "|" in line}
    assert ids >= EXPECTED_WORKFLOWS, listed.stdout
    # Every webhook is registered (published) and refuses unsigned calls.
    for path in WEBHOOKS:
        response = httpx.post(f"{N8N}/webhook/{path}", json={}, timeout=30)
        assert response.status_code == 401, (path, response.status_code, response.text)


def test_forged_stale_and_malformed_requests_are_rejected(live: Live) -> None:
    body = compact({"schema": "predmaint.machine_event.v1", "event": {}, "machine": {}})
    forged = live.signed_post("predmaint/machine-event", body, secret="x" * 48)
    assert forged.status_code == 401 and forged.json()["error"] == "invalid signature"
    stale = live.signed_post("predmaint/machine-event", body, timestamp=int(time.time()) - 600)
    assert stale.status_code == 401 and "window" in stale.json()["error"]
    malformed = live.signed_post("predmaint/machine-event", body)
    assert malformed.status_code == 422
    assert "event.id must be a positive integer" in malformed.json()["error"]
    # A scheduled workflow cannot be started without the signature either.
    assert (
        httpx.post(f"{N8N}/webhook/predmaint/run/maintenance-plan", timeout=30).status_code == 401
    )


# --- risk scenarios ---------------------------------------------------------------------


def test_low_risk_keeps_monitoring(live: Live, make_machine: MachineFactory) -> None:
    machine = make_machine()
    live.assess(machine["id"], "healthy")
    rows = live.wait_delivered(machine["id"])
    assert {row["event_type"] for row in rows} == {"health_changed"}
    runs = wait_for(
        lambda: decision_runs(live, machine["id"]) or None, what="the monitoring decision"
    )
    (run,) = runs.values()
    assert run["action"] == "monitor" and run["status"] == "skipped"
    assert run["result"]["risk"] == "healthy"
    assert live.tickets(machine["id"]) == []
    assert live.schedules(machine["id"]) == []
    assert live.messages_about(machine["asset_tag"]) == []


def test_medium_risk_recommends_one_inspection(live: Live, make_machine: MachineFactory) -> None:
    machine = make_machine()
    live.assess(machine["id"], "warning")
    live.wait_delivered(machine["id"])
    schedules = wait_for(lambda: live.schedules(machine["id"]), what="an inspection")
    (schedule,) = schedules
    assert schedule["origin"] == "risk_inspection" and schedule["schedule_type"] == "inspection"
    assert schedule["assigned_to"] is not None
    assert live.tickets(machine["id"]) == []
    # The default policy does not notify for medium risk.
    assert live.messages_about(machine["asset_tag"]) == []
    # A second warning event recommends nothing new.
    live.assess(machine["id"], "warning")
    time.sleep(5)
    assert len(live.schedules(machine["id"])) == 1


def test_high_risk_opens_an_assigned_ticket_and_notifies(
    live: Live, make_machine: MachineFactory
) -> None:
    machine = make_machine()
    live.assess(machine["id"], "high")
    live.wait_delivered(machine["id"])
    (ticket,) = wait_for(lambda: live.tickets(machine["id"]), what="a ticket")
    assert ticket["priority"] == "high" and ticket["source"] == "automatic"
    assert ticket["assigned_to"] is not None
    (message,) = wait_for(
        lambda: live.messages_about(machine["asset_tag"]), what="the Telegram notification"
    )
    assert f"High risk: {machine['asset_tag']}" in message["text"]
    assert f"New maintenance ticket #{ticket['id']}: priority high" in message["text"]
    assert "failure probability" in message["text"]  # the real model evidence
    (email,) = wait_for(
        lambda: live.messages_about(machine["asset_tag"], "email"), what="the e-mail"
    )
    assert email["to"] and "High risk" in email["subject"]


def test_critical_risk_opens_a_critical_ticket_with_an_immediate_alert(
    live: Live, make_machine: MachineFactory
) -> None:
    machine = make_machine(criticality="critical")
    started = time.monotonic()
    assessment = live.assess(machine["id"], "critical")
    (message,) = wait_for(
        lambda: live.messages_about(machine["asset_tag"]), interval=0.25, what="the alert"
    )
    elapsed = time.monotonic() - started
    assert message["text"].startswith(
        f"<b>[CRITICAL] CRITICAL failure risk: {machine['asset_tag']}"
    )
    (ticket,) = live.tickets(machine["id"])
    assert ticket["priority"] == "critical"
    assert assessment["ticket"] is None  # opened by n8n, not by the API
    assert elapsed < 30, f"critical alert took {elapsed:.1f}s"
    # n8n records the delivery right after sending.
    ticket_runs = wait_for(
        lambda: [
            run
            for run in decision_runs(live, machine["id"]).values()
            if run["idempotency_key"].endswith(":ticket") and run["notified"]
        ],
        what="the ticket run marked as notified",
    )
    assert len(ticket_runs) == 1


# --- deduplication -------------------------------------------------------------------------


def test_repeated_and_redelivered_events_do_not_repeat_actions(
    live: Live, make_machine: MachineFactory
) -> None:
    machine = make_machine()
    live.assess(machine["id"], "critical")
    rows = live.wait_delivered(machine["id"])
    wait_for(lambda: live.messages_about(machine["asset_tag"]), what="the first alert")
    # Several events (risk change, anomaly, critical failure) for one condition:
    # one ticket, one alert.
    assert len(rows) >= 2
    assert len(live.tickets(machine["id"])) == 1

    # The same condition reported again by a new assessment.
    live.assess(machine["id"], "critical")
    # Delivered events are not re-queued by the API...
    retry = live.http.post(
        f"http://127.0.0.1:8000/api/v1/automation/outbox/{rows[0]['id']}/retry",
        headers=live.headers,
    )
    assert retry.status_code == 409
    # ...but at-least-once delivery means n8n can see one twice: send each again.
    for row in rows:
        response = live.signed_post("predmaint/machine-event", stored_event_body(live, row["id"]))
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "processed"
    time.sleep(3)
    assert len(live.tickets(machine["id"])) == 1
    assert len(live.messages_about(machine["asset_tag"])) == 1
    assert len(live.messages_about(machine["asset_tag"], "email")) == 1


# --- failures and retries --------------------------------------------------------------------


def test_failed_notifications_are_retried_through_redelivery(
    live: Live, make_machine: MachineFactory
) -> None:
    machine = make_machine()
    # Every attempt n8n makes on its first run fails (3 tries per channel).
    live.arm_failures("telegram", 3, 502)
    live.arm_failures("email", 3, 451)
    live.assess(machine["id"], "high")

    def first_attempt_failed() -> dict[str, Any] | None:
        rows = [r for r in live.outbox(machine["id"]) if r["event_type"] == "health_changed"]
        return (
            rows[0]
            if rows and rows[0]["attempts"] >= 1 and rows[0]["status"] == "pending"
            else None
        )

    row = wait_for(first_attempt_failed, timeout=90, what="a failed first delivery")
    assert row["last_status_code"] == 503
    # The ticket exists already; only the notification failed.
    assert len(live.tickets(machine["id"])) == 1
    # The API redelivers after its backoff; the notification goes out once.
    live.wait_delivered(machine["id"], timeout=120)
    (message,) = wait_for(lambda: live.messages_about(machine["asset_tag"]), what="the alert")
    assert "High risk" in message["text"]
    assert len(live.tickets(machine["id"])) == 1
    wait_for(
        lambda: any(
            r["idempotency_key"].endswith(":ticket") and r["notified"]
            for r in live.runs(machine["id"])
        ),
        what="the ticket run marked as notified",
    )


def test_transient_telegram_errors_are_retried_inside_n8n(
    live: Live, make_machine: MachineFactory
) -> None:
    machine = make_machine()
    live.arm_failures("telegram", 2, 500)  # fewer than n8n's 3 tries
    live.assess(machine["id"], "high")
    rows = live.wait_delivered(machine["id"])
    assert all(row["attempts"] == 1 for row in rows)  # no redelivery was needed
    assert len(wait_for(lambda: live.messages_about(machine["asset_tag"]), what="the alert")) == 1


def test_permanent_backend_errors_are_acknowledged_and_recorded(live: Live) -> None:
    event_id = 990_000_000 + int(time.time()) % 1_000_000
    payload = {
        "schema": "predmaint.machine_event.v1",
        "delivery_id": 1,
        "attempt": 1,
        "event": {
            "id": event_id,
            "type": "health_changed",
            "severity": "critical",
            "title": "missing machine",
            "message": "test",
            "payload": {"to": "critical"},
            "health_assessment_id": None,
            "sensor_reading_id": None,
            "created_at": "2026-11-14T00:00:00+00:00",
        },
        "machine": {"id": 999_999_999, "asset_tag": "NOPE", "name": "missing"},
    }
    response = live.signed_post("predmaint/machine-event", compact(payload))
    # 404 from the backend: retrying cannot help, so the delivery is acknowledged.
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "rejected"
    failures = live.get(
        "/automation/runs", workflow="PredMaint - Machine risk event", status="failed", page_size=50
    )["items"]
    run = next(r for r in failures if r["idempotency_key"] == f"machine-event:{event_id}:failure")
    assert run["result"]["http_status"] == 404 and run["result"]["permanent"] is True
    assert run["result"]["unknown_references"]["machine_id"] == 999_999_999


# --- scheduling, reminders, reports ------------------------------------------------------------


def test_risk_based_scheduling_plans_each_job_once(
    live: Live, make_machine: MachineFactory
) -> None:
    machine = make_machine(criticality="critical")
    live.assess(machine["id"], "high")
    live.wait_delivered(machine["id"])
    wait_for(lambda: live.tickets(machine["id"]), what="the high-risk ticket")
    # High risk (3 days) on a critical machine (x0.5) needs work within 36 h; the
    # ticket is due in 72 h, so the planner schedules maintenance before it.
    live.run_workflow("maintenance-plan")
    (schedule,) = wait_for(lambda: live.schedules(machine["id"]), what="the planned job")
    assert schedule["origin"] == "risk_plan" and schedule["assigned_to"] is not None
    assert "not a predicted failure date" in schedule["description"]
    notices = wait_for(
        lambda: live.messages_about(f"Scheduled: {machine['asset_tag']}"),
        what="the planning notice",
    )
    assert "(high risk, critical criticality)" in notices[0]["text"]

    live.run_workflow("maintenance-plan")
    time.sleep(2)
    assert len(live.schedules(machine["id"])) == 1
    assert len(live.messages_about(f"Scheduled: {machine['asset_tag']}")) == 1


def test_reminders_are_sent_once_per_due_date(live: Live, make_machine: MachineFactory) -> None:
    machine = make_machine()
    title = f"Reminder check {machine['asset_tag']}"
    due = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 2 * 3600))
    live.post(
        "/maintenance/tickets",
        {"machine_id": machine["id"], "title": title, "priority": "medium", "due_at": due},
        expect=201,
    )
    live.run_workflow("reminders")
    (message,) = wait_for(lambda: live.messages_about(title), what="the reminder")
    assert "Maintenance reminders" in message["text"]
    live.run_workflow("reminders")
    time.sleep(2)
    assert len(live.messages_about(title)) == 1


def _number(pattern: str, text: str) -> int:
    match = re.search(pattern, text)
    assert match, f"{pattern!r} not found in {text!r}"
    return int(match.group(1))


def test_daily_summary_matches_the_database(live: Live) -> None:
    before = len(live.messages_about("Daily machine health summary"))
    live.run_workflow("daily-summary")
    messages = wait_for(
        lambda: (
            (m := live.messages_about("Daily machine health summary")) and len(m) > before and m
        ),
        what="the summary",
    )
    text = messages[-1]["text"]
    with live.factory() as session:
        counts = dict(
            session.execute(
                select(Machine.current_risk_level, func.count())
                .where(Machine.is_active)
                .group_by(Machine.current_risk_level)
            ).all()
        )
        monitored = sum(counts.values())
        open_tickets = session.scalar(
            select(func.count()).where(MaintenanceTicket.status.in_(ACTIVE_TICKET_STATUSES))
        )
    assert _number(r"Monitored machines: (\d+)", text) == monitored
    for level in RiskLevel:
        assert _number(rf"{level.value} (\d+)", text) == counts.get(level, 0), level
    assert _number(r"Open tickets: (\d+)", text) == open_tickets
    emails = live.messages_about("Daily machine health summary", "email")
    assert emails and emails[-1]["html"] and "<li>" in emails[-1]["html"]


def test_weekly_report_is_sent_with_tables(live: Live) -> None:
    live.run_workflow("weekly-report")
    emails = wait_for(
        lambda: live.messages_about("Weekly maintenance report", "email"), what="the report e-mail"
    )
    html = emails[-1]["html"]
    for heading in (
        "Machines",
        "Anomalies",
        "Maintenance tickets",
        "Recent maintenance activities",
    ):
        assert f"<h3>{heading}</h3>" in html


# --- access and the error handler ----------------------------------------------------------------


def owner_session(live: Live) -> httpx.Client:
    """A session as the n8n owner (the account managed by N8N_OWNER_* in .env)."""
    import uuid

    from tests.automation.conftest import read_env

    browser = str(uuid.uuid4())
    login = httpx.post(
        f"{N8N}/rest/login",
        headers={"browser-id": browser},
        json={
            "emailOrLdapLoginId": read_env("N8N_OWNER_EMAIL"),
            "password": read_env("N8N_OWNER_PASSWORD"),
        },
        timeout=30,
    )
    assert login.status_code == 200, login.text
    # The cookie is Secure; browsers send it to localhost, httpx needs it explicitly.
    cookie = login.cookies.get("n8n-auth")
    return httpx.Client(
        base_url=N8N,
        headers={"browser-id": browser, "Cookie": f"n8n-auth={cookie}"},
        timeout=60,
    )


def test_n8n_requires_the_owner_account(live: Live) -> None:
    assert httpx.get(f"{N8N}/rest/workflows", timeout=10).status_code == 401
    assert httpx.get(f"{N8N}/api/v1/workflows", timeout=10).status_code in (401, 404)
    wrong = httpx.post(
        f"{N8N}/rest/login",
        json={"emailOrLdapLoginId": "admin@example.com", "password": "not-the-password-1"},
        timeout=30,
    )
    assert wrong.status_code == 401
    with owner_session(live) as session:
        names = {w["name"] for w in session.get("/rest/workflows").json()["data"]}
    assert "PredMaint - Machine risk event" in names


def test_unexpected_workflow_failures_reach_the_error_handler(live: Live) -> None:
    import uuid

    with owner_session(live) as session:
        created = session.post(
            "/rest/workflows",
            json={
                "name": "PredMaint - temporary failure probe",
                "nodes": [
                    {
                        "id": str(uuid.uuid4()),
                        "name": "Hook",
                        "type": "n8n-nodes-base.webhook",
                        "typeVersion": 2,
                        "position": [0, 0],
                        "webhookId": str(uuid.uuid4()),
                        "parameters": {
                            "httpMethod": "POST",
                            "path": "predmaint-test/failure-probe",
                            "responseMode": "onReceived",
                            "options": {},
                        },
                    },
                    {
                        "id": str(uuid.uuid4()),
                        "name": "Explode",
                        "type": "n8n-nodes-base.code",
                        "typeVersion": 2,
                        "position": [220, 0],
                        "parameters": {
                            "mode": "runOnceForAllItems",
                            "jsCode": "throw new Error('deliberate failure for the error handler')",
                        },
                    },
                ],
                "connections": {
                    "Hook": {"main": [[{"node": "Explode", "type": "main", "index": 0}]]}
                },
                "settings": {"executionOrder": "v1", "errorWorkflow": "pmErrorHandler01"},
            },
        )
        assert created.status_code == 200, created.text
        workflow = created.json()["data"]
        try:
            activated = session.post(
                f"/rest/workflows/{workflow['id']}/activate",
                json={"versionId": workflow["versionId"]},
            )
            assert activated.status_code == 200, activated.text
            started = httpx.post(f"{N8N}/webhook/predmaint-test/failure-probe", json={}, timeout=30)
            assert started.status_code == 200
            (alert,) = wait_for(
                lambda: live.messages_about(
                    "Automation failure: PredMaint - temporary failure probe"
                ),
                what="the operator alert",
            )
            assert "Node: Explode" in alert["text"]
            assert "deliberate failure for the error handler" in alert["text"]
            failures = live.get("/automation/runs", action="workflow_error", page_size=20)["items"]
            run = next(
                r for r in failures if r["workflow"] == "PredMaint - temporary failure probe"
            )
            assert run["status"] == "failed" and run["result"]["node"] == "Explode"
        finally:
            session.post(f"/rest/workflows/{workflow['id']}/deactivate", json={})
            session.post(f"/rest/workflows/{workflow['id']}/archive", json={})
            assert session.delete(f"/rest/workflows/{workflow['id']}").status_code == 200


# --- persistence ---------------------------------------------------------------------------------


def test_workflows_persist_across_restart_and_queued_events_are_delivered(
    live: Live, make_machine: MachineFactory
) -> None:
    machine = make_machine()
    stopped = compose("stop", "n8n")
    assert stopped.returncode == 0, stopped.stderr
    try:
        # n8n is down: the event waits in the outbox, failing and backing off.
        live.assess(machine["id"], "critical")
        wait_for(
            lambda: any(
                r["attempts"] >= 1 and r["status"] == "pending" for r in live.outbox(machine["id"])
            ),
            what="a failed delivery while n8n is down",
        )
        assert all(r["status"] == "pending" for r in live.outbox(machine["id"]))
        # Recreate the container WITHOUT re-importing: whatever runs now comes
        # from the persistent volume alone (workflows, credentials, owner).
        started = compose(
            "up",
            "-d",
            "--force-recreate",
            "--wait",
            "n8n",
            env={"N8N_IMPORT_WORKFLOWS_ON_START": "false"},
        )
        assert started.returncode == 0, started.stderr
        flag = compose("exec", "-T", "n8n", "printenv", "N8N_IMPORT_WORKFLOWS_ON_START")
        assert flag.stdout.strip() == "false"
        listed = compose("exec", "-T", "n8n", "n8n", "list:workflow")
        ids = {line.split("|")[0] for line in listed.stdout.splitlines() if "|" in line}
        assert ids >= EXPECTED_WORKFLOWS
        assert (
            httpx.post(f"{N8N}/webhook/predmaint/machine-event", json={}, timeout=30).status_code
            == 401
        )
        # An operator retries the queued events now instead of waiting for the backoff.
        # (The API's own backoff may already have delivered some of them.)
        for row in live.outbox(machine["id"]):
            if row["status"] != "delivered":
                retried = live.http.post(
                    f"http://127.0.0.1:8000/api/v1/automation/outbox/{row['id']}/retry",
                    headers=live.headers,
                )
                assert retried.status_code in (200, 409), retried.text
        live.wait_delivered(machine["id"], timeout=120)
        (ticket,) = wait_for(lambda: live.tickets(machine["id"]), what="the ticket")
        assert ticket["priority"] == "critical"
        wait_for(lambda: live.messages_about(machine["asset_tag"], "email"), what="the e-mail")
    finally:
        # Back to the normal configuration (re-import on start).
        restored = compose("up", "-d", "--force-recreate", "--wait", "n8n")
        assert restored.returncode == 0, restored.stderr
