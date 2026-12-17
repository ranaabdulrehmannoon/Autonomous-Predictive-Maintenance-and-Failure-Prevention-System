"""Maintenance tickets, activities, audit trail, schedules, notifications, audit log."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from predmaint_api.config import ApiSettings
from predmaint_api.db.enums import UserRole
from predmaint_api.db.models import AuditLog, MaintenanceTicket, User

from .conftest import API, MachineFactory, UserFactory, auth_header

Headers = dict[str, str]
TICKETS = f"{API}/maintenance/tickets"
SCHEDULES = f"{API}/maintenance/schedules"


def iso(delta: timedelta) -> str:
    return (datetime.now(UTC) + delta).isoformat()


@pytest.fixture
def machine(make_machine: MachineFactory) -> dict[str, Any]:
    return make_machine(asset_tag="CNC-001")


@pytest.fixture
def ticket(client: TestClient, machine: dict[str, Any], as_engineer: Headers) -> dict[str, Any]:
    response = client.post(
        TICKETS,
        json={"machine_id": machine["id"], "title": "Replace worn tool", "priority": "high"},
        headers=as_engineer,
    )
    assert response.status_code == 201, response.text
    created: dict[str, Any] = response.json()
    return created


def set_status(
    client: TestClient, ticket_id: int, status: str, headers: Headers, **extra: Any
) -> Any:
    return client.post(
        f"{TICKETS}/{ticket_id}/status", json={"status": status, **extra}, headers=headers
    )


# --- create ------------------------------------------------------------------------


def test_create_ticket(
    client: TestClient, machine: dict[str, Any], engineer: User, as_engineer: Headers
) -> None:
    due = iso(timedelta(days=2))

    response = client.post(
        TICKETS,
        json={
            "machine_id": machine["id"],
            "title": "Inspect coolant pump",
            "description": "Unusual noise",
            "priority": "critical",
            "due_at": due,
        },
        headers=as_engineer,
    )

    assert response.status_code == 201
    body = response.json()
    assert (body["status"], body["priority"], body["source"]) == ("open", "critical", "manual")
    assert body["machine"] == {"id": machine["id"], "asset_tag": "CNC-001", "name": machine["name"]}
    assert body["created_by_id"] == engineer.id
    assert body["assigned_to"] is None and body["is_overdue"] is False
    assert body["resolved_at"] is None and body["closed_at"] is None
    assert datetime.fromisoformat(body["due_at"]) == datetime.fromisoformat(due)
    assert client.get(f"{TICKETS}/{body['id']}", headers=as_engineer).json()["activities"] == []


@pytest.mark.parametrize(
    "change",
    [
        {"machine_id": 99999},
        {"title": "ab"},
        {"priority": "urgent"},
        {"due_at": "2026-01-01T00:00:00"},
        {"assigned_to_id": 99999},
        {"status": "closed"},  # status is not settable on creation
    ],
)
def test_invalid_tickets_are_rejected(
    client: TestClient,
    machine: dict[str, Any],
    as_engineer: Headers,
    change: dict[str, Any],
    db: Session,
) -> None:
    body = {"machine_id": machine["id"], "title": "Valid title", **change}

    assert client.post(TICKETS, json=body, headers=as_engineer).status_code == 422
    assert db.scalar(select(func.count()).select_from(MaintenanceTicket)) == 0


# --- update, assign, priority, due date --------------------------------------------


def test_update_priority_and_due_date(
    client: TestClient, ticket: dict[str, Any], as_engineer: Headers
) -> None:
    url = f"{TICKETS}/{ticket['id']}"
    due = iso(timedelta(days=5))

    updated = client.patch(url, json={"priority": "low", "due_at": due}, headers=as_engineer)
    assert updated.status_code == 200
    assert updated.json()["priority"] == "low" and updated.json()["title"] == ticket["title"]
    assert datetime.fromisoformat(updated.json()["due_at"]) == datetime.fromisoformat(due)

    cleared = client.patch(url, json={"due_at": None}, headers=as_engineer)
    assert cleared.json()["due_at"] is None and cleared.json()["priority"] == "low"

    assert client.patch(url, json={"priority": None}, headers=as_engineer).status_code == 422
    assert client.patch(url, json={"status": "closed"}, headers=as_engineer).status_code == 422
    assert (
        client.patch(f"{TICKETS}/99999", json={"title": "abc"}, headers=as_engineer).status_code
        == 404
    )


def test_overdue_is_computed_from_the_due_date_and_status(
    client: TestClient, ticket: dict[str, Any], as_engineer: Headers
) -> None:
    url = f"{TICKETS}/{ticket['id']}"

    late = client.patch(url, json={"due_at": iso(timedelta(hours=-1))}, headers=as_engineer)
    assert late.json()["is_overdue"] is True
    assert [
        t["id"] for t in client.get(f"{TICKETS}?overdue=true", headers=as_engineer).json()["items"]
    ] == [ticket["id"]]
    assert client.get(f"{TICKETS}?overdue=false", headers=as_engineer).json()["total"] == 0

    resolved = set_status(client, ticket["id"], "resolved", as_engineer)
    assert resolved.json()["is_overdue"] is False  # finished work is not overdue
    assert client.get(f"{TICKETS}?overdue=true", headers=as_engineer).json()["total"] == 0


def test_assignment_notifies_the_engineer(
    client: TestClient,
    ticket: dict[str, Any],
    as_admin: Headers,
    engineer: User,
    as_engineer: Headers,
    viewer: User,
    make_user: UserFactory,
) -> None:
    url = f"{TICKETS}/{ticket['id']}/assign"

    assigned = client.post(url, json={"assigned_to_id": engineer.id}, headers=as_admin)

    assert assigned.status_code == 200
    assert assigned.json()["assigned_to"]["email"] == "engineer@example.com"
    inbox = client.get(f"{API}/notifications?unread_only=true", headers=as_engineer).json()
    assert inbox["total"] == 1
    assert inbox["items"][0]["type"] == "ticket_assigned"
    assert inbox["items"][0]["ticket_id"] == ticket["id"]
    assert (
        client.get(f"{TICKETS}?assigned_to_id={engineer.id}", headers=as_admin).json()["total"] == 1
    )

    assert (
        client.post(url, json={"assigned_to_id": engineer.id}, headers=as_admin).status_code == 409
    )
    assert client.post(url, json={"assigned_to_id": viewer.id}, headers=as_admin).status_code == 422
    inactive = make_user(UserRole.ENGINEER, is_active=False)
    assert (
        client.post(url, json={"assigned_to_id": inactive.id}, headers=as_admin).status_code == 422
    )
    assert client.post(url, json={}, headers=as_admin).status_code == 422

    unassigned = client.post(url, json={"assigned_to_id": None}, headers=as_admin)
    assert unassigned.json()["assigned_to"] is None
    assert client.get(f"{TICKETS}?unassigned=true", headers=as_admin).json()["total"] == 1
    kinds = [
        a["activity_type"]
        for a in client.get(f"{TICKETS}/{ticket['id']}/activities", headers=as_admin).json()
    ]
    assert kinds == ["assignment", "assignment"]


def test_assigning_to_yourself_sends_no_notification(
    client: TestClient, ticket: dict[str, Any], engineer: User, as_engineer: Headers
) -> None:
    client.post(
        f"{TICKETS}/{ticket['id']}/assign",
        json={"assigned_to_id": engineer.id},
        headers=as_engineer,
    )

    assert client.get(f"{API}/notifications", headers=as_engineer).json()["total"] == 0


# --- status workflow ---------------------------------------------------------------


def test_full_ticket_lifecycle(
    client: TestClient, ticket: dict[str, Any], as_engineer: Headers, db: Session
) -> None:
    tid = ticket["id"]

    started = set_status(client, tid, "in_progress", as_engineer, note="Parts ordered")
    assert started.status_code == 200 and started.json()["status"] == "in_progress"
    paused = set_status(client, tid, "on_hold", as_engineer)
    assert paused.json()["status"] == "on_hold"
    set_status(client, tid, "in_progress", as_engineer)
    resolved = set_status(client, tid, "resolved", as_engineer, note="Tool replaced")
    assert resolved.json()["resolved_at"] is not None and resolved.json()["closed_at"] is None

    reopened = set_status(client, tid, "in_progress", as_engineer, note="Fault returned")
    assert reopened.json()["status"] == "in_progress" and reopened.json()["resolved_at"] is None

    set_status(client, tid, "resolved", as_engineer)
    closed = set_status(client, tid, "closed", as_engineer)
    assert closed.json()["status"] == "closed"
    assert closed.json()["closed_at"] is not None and closed.json()["resolved_at"] is not None

    activities = client.get(f"{TICKETS}/{tid}/activities", headers=as_engineer).json()
    assert len(activities) == 7 and {a["activity_type"] for a in activities} == {"status_change"}
    assert activities[0]["description"] == "Status changed from open to in_progress. Parts ordered"


@pytest.mark.parametrize(
    ("path", "illegal"),
    [
        ([], "closed"),  # open -> closed skips resolution
        ([], "open"),  # no-op
        (["on_hold"], "resolved"),
        (["in_progress"], "open"),
        (["resolved"], "on_hold"),
        (["resolved", "closed"], "in_progress"),  # closed is final
        (["cancelled"], "open"),  # cancelled is final
    ],
)
def test_illegal_status_changes_are_conflicts(
    client: TestClient, ticket: dict[str, Any], as_engineer: Headers, path: list[str], illegal: str
) -> None:
    for step in path:
        assert set_status(client, ticket["id"], step, as_engineer).status_code == 200

    response = set_status(client, ticket["id"], illegal, as_engineer)

    assert response.status_code == 409
    current = path[-1] if path else "open"
    assert client.get(f"{TICKETS}/{ticket['id']}", headers=as_engineer).json()["status"] == current
    assert set_status(client, ticket["id"], "finished", as_engineer).status_code == 422
    assert set_status(client, 99999, "resolved", as_engineer).status_code == 404


def test_finished_tickets_cannot_be_edited(
    client: TestClient, ticket: dict[str, Any], engineer: User, as_engineer: Headers
) -> None:
    set_status(client, ticket["id"], "cancelled", as_engineer)
    url = f"{TICKETS}/{ticket['id']}"

    assert client.patch(url, json={"priority": "low"}, headers=as_engineer).status_code == 409
    assert (
        client.post(
            f"{url}/assign", json={"assigned_to_id": engineer.id}, headers=as_engineer
        ).status_code
        == 409
    )
    assert (
        client.post(
            f"{url}/activities", json={"description": "Late note"}, headers=as_engineer
        ).status_code
        == 409
    )


def test_status_change_notifies_the_assignee_but_not_the_actor(
    client: TestClient,
    ticket: dict[str, Any],
    engineer: User,
    as_engineer: Headers,
    as_admin: Headers,
) -> None:
    client.post(
        f"{TICKETS}/{ticket['id']}/assign",
        json={"assigned_to_id": engineer.id},
        headers=as_engineer,
    )

    set_status(client, ticket["id"], "in_progress", as_engineer)  # by the assignee: no message
    assert client.get(f"{API}/notifications", headers=as_engineer).json()["total"] == 0

    set_status(client, ticket["id"], "on_hold", as_admin)  # by someone else
    inbox = client.get(f"{API}/notifications", headers=as_engineer).json()
    assert inbox["total"] == 1 and inbox["items"][0]["type"] == "ticket_status"
    assert "on hold" in inbox["items"][0]["title"]


# --- activities and audit trail ----------------------------------------------------


def test_recording_maintenance_activities(
    client: TestClient, ticket: dict[str, Any], engineer: User, as_engineer: Headers
) -> None:
    url = f"{TICKETS}/{ticket['id']}/activities"
    earlier = iso(timedelta(hours=-3))

    repair = client.post(
        url,
        json={
            "activity_type": "repair",
            "description": "Replaced spindle bearing",
            "performed_at": earlier,
        },
        headers=as_engineer,
    )
    note = client.post(url, json={"description": "Test run OK"}, headers=as_engineer)

    assert repair.status_code == note.status_code == 201
    assert repair.json()["performed_by_id"] == engineer.id
    assert note.json()["activity_type"] == "note"
    listed = client.get(url, headers=as_engineer).json()
    assert [a["activity_type"] for a in listed] == ["repair", "note"]  # by time performed
    detail = client.get(f"{TICKETS}/{ticket['id']}", headers=as_engineer).json()
    assert [a["id"] for a in detail["activities"]] == [repair.json()["id"], note.json()["id"]]

    for bad in (
        {"description": ""},
        {"activity_type": "status_change", "description": "x"},  # system-only type
        {"description": "x", "performed_at": iso(timedelta(days=1))},
    ):
        assert client.post(url, json=bad, headers=as_engineer).status_code == 422, bad
    assert client.get(f"{TICKETS}/99999/activities", headers=as_engineer).status_code == 404


def test_audit_trail_records_every_change_in_order(
    client: TestClient,
    ticket: dict[str, Any],
    engineer: User,
    as_engineer: Headers,
    as_admin: Headers,
    admin: User,
) -> None:
    tid = ticket["id"]
    client.patch(f"{TICKETS}/{tid}", json={"priority": "critical"}, headers=as_engineer)
    client.post(f"{TICKETS}/{tid}/assign", json={"assigned_to_id": engineer.id}, headers=as_admin)
    client.post(f"{TICKETS}/{tid}/activities", json={"description": "Checked"}, headers=as_engineer)
    set_status(client, tid, "resolved", as_admin, note="Done")
    client.patch(f"{TICKETS}/{tid}", json={"priority": "critical"}, headers=as_engineer)  # rejected

    trail = client.get(f"{TICKETS}/{tid}/audit-trail", headers=as_engineer).json()

    assert [e["action"] for e in trail["items"]] == [
        "ticket.created",
        "ticket.updated",
        "ticket.assigned",
        "ticket.activity_recorded",
        "ticket.status_changed",
    ]
    assert [e["actor"]["email"] for e in trail["items"]] == [
        "engineer@example.com", "engineer@example.com", "admin@example.com",
        "engineer@example.com", "admin@example.com",
    ]  # fmt: skip
    updated, assigned, status = trail["items"][1], trail["items"][2], trail["items"][4]
    assert updated["changes"] == {"priority": {"from": "high", "to": "critical"}}
    assert assigned["changes"] == {"assigned_to_id": {"from": None, "to": engineer.id}}
    assert status["changes"] == {"status": {"from": "open", "to": "resolved"}, "note": "Done"}
    assert all(
        e["entity_type"] == "maintenance_ticket" and e["entity_id"] == tid for e in trail["items"]
    )
    assert all(e["request_id"] and e["created_at"] for e in trail["items"])
    assert client.get(f"{TICKETS}/99999/audit-trail", headers=as_engineer).status_code == 404


# --- listing -----------------------------------------------------------------------


def test_ticket_filters_sorting_and_pagination(
    client: TestClient,
    machine: dict[str, Any],
    make_machine: MachineFactory,
    as_engineer: Headers,
    as_viewer: Headers,
) -> None:
    other = make_machine(asset_tag="CNC-002")
    specs = [
        (machine, "Alpha", "low", None),
        (machine, "Bravo", "critical", timedelta(days=1)),
        (other, "Charlie", "medium", timedelta(days=3)),
        (other, "Delta", "high", timedelta(days=2)),
    ]
    ids = {}
    for target, title, priority, due in specs:
        body = {"machine_id": target["id"], "title": title, "priority": priority}
        if due:
            body["due_at"] = iso(due)
        ids[title] = client.post(TICKETS, json=body, headers=as_engineer).json()["id"]
    set_status(client, ids["Charlie"], "in_progress", as_engineer)
    set_status(client, ids["Delta"], "cancelled", as_engineer)

    def titles(query: str) -> list[str]:
        response = client.get(f"{TICKETS}?{query}", headers=as_viewer)
        assert response.status_code == 200, response.text
        return [t["title"] for t in response.json()["items"]]

    assert titles("") == ["Delta", "Charlie", "Bravo", "Alpha"]  # newest first
    assert titles(f"machine_id={other['id']}&sort=title") == ["Charlie", "Delta"]
    assert titles("status=open&sort=title") == ["Alpha", "Bravo"]
    assert titles("active=true&sort=title") == ["Alpha", "Bravo", "Charlie"]
    assert titles("active=false") == ["Delta"]
    assert titles("priority=critical") == ["Bravo"]
    assert titles("source=automatic") == []
    # Priority sorts by severity, not alphabetically.
    assert titles("sort=-priority") == ["Bravo", "Delta", "Charlie", "Alpha"]
    assert titles("sort=priority") == ["Alpha", "Charlie", "Delta", "Bravo"]
    assert titles("sort=due_at") == ["Bravo", "Delta", "Charlie", "Alpha"]  # no due date last
    page = client.get(f"{TICKETS}?sort=title&page_size=3&page=2", headers=as_viewer).json()
    assert (page["total"], page["pages"], [t["title"] for t in page["items"]]) == (4, 2, ["Delta"])
    assert client.get(f"{TICKETS}?status=done", headers=as_viewer).status_code == 422
    assert client.get(f"{TICKETS}?sort=description", headers=as_viewer).status_code == 422
    assert client.get(f"{TICKETS}/99999", headers=as_viewer).status_code == 404


# --- schedules ---------------------------------------------------------------------


def test_recurring_schedule_moves_forward_when_completed(
    client: TestClient, machine: dict[str, Any], as_engineer: Headers, as_viewer: Headers
) -> None:
    created = client.post(
        SCHEDULES,
        json={
            "machine_id": machine["id"],
            "title": "Lubricate spindle",
            "schedule_type": "preventive",
            "interval_days": 30,
            "next_due_at": iso(timedelta(days=-1)),
        },
        headers=as_engineer,
    )
    assert created.status_code == 201
    schedule = created.json()
    assert schedule["is_active"] and schedule["last_completed_at"] is None

    done_at = datetime.now(UTC) - timedelta(hours=1)
    completed = client.post(
        f"{SCHEDULES}/{schedule['id']}/complete",
        json={"completed_at": done_at.isoformat(), "note": "All good"},
        headers=as_engineer,
    )

    assert completed.status_code == 200
    body = completed.json()
    assert body["is_active"] is True
    assert datetime.fromisoformat(body["last_completed_at"]) == done_at
    assert datetime.fromisoformat(body["next_due_at"]) == done_at + timedelta(days=30)
    assert client.get(f"{SCHEDULES}/{schedule['id']}", headers=as_viewer).json() == body


def test_one_off_schedule_retires_when_completed(
    client: TestClient, machine: dict[str, Any], as_engineer: Headers
) -> None:
    schedule = client.post(
        SCHEDULES,
        json={
            "machine_id": machine["id"],
            "title": "Annual overhaul",
            "schedule_type": "overhaul",
            "next_due_at": iso(timedelta(days=10)),
        },
        headers=as_engineer,
    ).json()
    url = f"{SCHEDULES}/{schedule['id']}/complete"

    completed = client.post(url, json={}, headers=as_engineer)

    assert completed.json()["is_active"] is False
    assert client.post(url, json={}, headers=as_engineer).status_code == 409
    future = client.post(url, json={"completed_at": iso(timedelta(days=2))}, headers=as_engineer)
    assert future.status_code in (409, 422)


def test_schedule_update_list_and_validation(
    client: TestClient,
    machine: dict[str, Any],
    make_machine: MachineFactory,
    as_engineer: Headers,
    as_viewer: Headers,
) -> None:
    other = make_machine(asset_tag="CNC-002")
    soon = client.post(
        SCHEDULES,
        json={"machine_id": machine["id"], "title": "Soon", "next_due_at": iso(timedelta(days=2))},
        headers=as_engineer,
    ).json()
    later = client.post(
        SCHEDULES,
        json={"machine_id": other["id"], "title": "Later", "next_due_at": iso(timedelta(days=40))},
        headers=as_engineer,
    ).json()

    listing = client.get(SCHEDULES, headers=as_viewer).json()
    assert [s["title"] for s in listing["items"]] == ["Soon", "Later"]  # soonest first
    due_week = client.get(
        f"{SCHEDULES}?due_before={iso(timedelta(days=7)).replace('+', '%2B')}", headers=as_viewer
    )
    assert [s["id"] for s in due_week.json()["items"]] == [soon["id"]]
    assert (
        client.get(f"{SCHEDULES}?machine_id={other['id']}", headers=as_viewer).json()["total"] == 1
    )

    updated = client.patch(
        f"{SCHEDULES}/{later['id']}",
        json={"interval_days": 90, "is_active": False},
        headers=as_engineer,
    )
    assert (updated.json()["interval_days"], updated.json()["is_active"]) == (90, False)
    assert client.get(f"{SCHEDULES}?is_active=true", headers=as_viewer).json()["total"] == 1

    base = {"machine_id": machine["id"], "title": "Valid", "next_due_at": iso(timedelta(days=1))}
    for change in (
        {"machine_id": 99999},
        {"interval_days": 0},
        {"schedule_type": "random"},
        {"next_due_at": None},
        {"title": "x"},
    ):
        assert (
            client.post(SCHEDULES, json={**base, **change}, headers=as_engineer).status_code == 422
        )
    assert (
        client.patch(
            f"{SCHEDULES}/{soon['id']}", json={"title": None}, headers=as_engineer
        ).status_code
        == 422
    )
    assert client.get(f"{SCHEDULES}/99999", headers=as_viewer).status_code == 404


# --- notifications -----------------------------------------------------------------


def test_notifications_are_private_and_can_be_marked_read(
    client: TestClient,
    machine: dict[str, Any],
    engineer: User,
    as_engineer: Headers,
    as_admin: Headers,
    make_user: UserFactory,
    settings: ApiSettings,
) -> None:
    second = make_user(UserRole.ENGINEER)
    as_second = auth_header(second, settings)
    for index, assignee in enumerate((engineer, engineer, second)):
        client.post(
            TICKETS,
            json={
                "machine_id": machine["id"],
                "title": f"Job {index}",
                "assigned_to_id": assignee.id,
            },
            headers=as_admin,
        )

    mine = client.get(f"{API}/notifications", headers=as_engineer).json()
    assert mine["total"] == 2 and all(not n["is_read"] for n in mine["items"])
    assert client.get(f"{API}/notifications/unread-count", headers=as_engineer).json() == {
        "unread": 2
    }
    assert client.get(f"{API}/notifications", headers=as_second).json()["total"] == 1

    first_id = mine["items"][0]["id"]
    read = client.post(f"{API}/notifications/{first_id}/read", headers=as_engineer)
    assert read.status_code == 200
    assert read.json()["is_read"] is True and read.json()["read_at"] is not None
    assert client.get(f"{API}/notifications/unread-count", headers=as_engineer).json() == {
        "unread": 1
    }
    assert (
        client.get(f"{API}/notifications?unread_only=true", headers=as_engineer).json()["total"]
        == 1
    )

    # Someone else's notification looks exactly like a missing one.
    assert client.post(f"{API}/notifications/{first_id}/read", headers=as_second).status_code == 404
    assert client.post(f"{API}/notifications/99999/read", headers=as_engineer).status_code == 404

    assert client.post(f"{API}/notifications/read-all", headers=as_engineer).json() == {
        "marked_read": 1
    }
    assert client.get(f"{API}/notifications/unread-count", headers=as_engineer).json() == {
        "unread": 0
    }
    assert client.get(f"{API}/notifications/unread-count", headers=as_second).json() == {
        "unread": 1
    }


# --- audit log ---------------------------------------------------------------------


def test_audit_log_is_filterable_and_append_only_through_the_api(
    client: TestClient,
    ticket: dict[str, Any],
    machine: dict[str, Any],
    engineer: User,
    as_admin: Headers,
    as_engineer: Headers,
    db: Session,
) -> None:
    set_status(client, ticket["id"], "in_progress", as_engineer)
    url = f"{API}/audit-logs"

    everything = client.get(f"{url}?page_size=100", headers=as_admin).json()
    actions = [e["action"] for e in everything["items"]]
    assert actions == ["ticket.status_changed", "ticket.created", "machine.created"]  # newest first
    assert client.get(f"{url}?entity_type=machine", headers=as_admin).json()["total"] == 1
    by_actor = client.get(f"{url}?actor_id={engineer.id}", headers=as_admin).json()
    assert by_actor["total"] == 3
    one = client.get(
        f"{url}?entity_type=maintenance_ticket&entity_id={ticket['id']}&action=ticket.created",
        headers=as_admin,
    ).json()
    assert one["total"] == 1 and one["items"][0]["changes"]["priority"] == "high"
    assert (
        client.get(f"{url}?created_from=2999-01-01T00:00:00Z", headers=as_admin).json()["total"]
        == 0
    )
    entry = everything["items"][0]
    assert entry["ip_address"] and entry["request_id"]

    # There is no endpoint that edits or deletes audit entries.
    for method in ("post", "patch", "put", "delete"):
        assert client.request(method, url, headers=as_admin).status_code == 405
    assert db.scalar(select(func.count()).select_from(AuditLog)) == 3
