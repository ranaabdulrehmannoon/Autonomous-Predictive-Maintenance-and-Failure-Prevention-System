"""Behaviour under simultaneous requests: locking and unique constraints hold."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from predmaint_api.db.models import (
    MachineHealthAssessment,
    MaintenanceTicket,
    SensorReading,
    User,
)

from .conftest import API, PASSWORD, RISKY_SNAPSHOT, MachineFactory

Headers = dict[str, str]
WORKERS = 6


def in_parallel(app: FastAPI, call: Any) -> list[Any]:
    """Run ``call(client)`` from several threads at once, each with its own client."""

    def run(_: int) -> Any:
        return call(TestClient(app, raise_server_exceptions=False))

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(run, range(WORKERS)))


@pytest.mark.models
@pytest.mark.usefixtures("needs_models")
def test_simultaneous_critical_assessments_open_exactly_one_ticket(
    app: FastAPI, make_machine: MachineFactory, as_engineer: Headers, db: Session
) -> None:
    machine = make_machine()
    url = f"{API}/machines/{machine['id']}/health-assessments"
    # Load the models once so the threads really do overlap in the database.
    TestClient(app).post(
        f"{API}/machines/{make_machine()['id']}/predictions/failure",
        json=RISKY_SNAPSHOT,
        headers=as_engineer,
    )

    responses = in_parallel(
        app, lambda client: client.post(url, json={"snapshot": RISKY_SNAPSHOT}, headers=as_engineer)
    )

    assert [r.status_code for r in responses] == [201] * WORKERS
    actions = sorted(r.json()["ticket"]["action"] for r in responses)
    assert actions == ["already_open"] * (WORKERS - 1) + ["created"]
    assert len({r.json()["ticket"]["ticket_id"] for r in responses}) == 1
    tickets = db.scalars(
        select(MaintenanceTicket).where(MaintenanceTicket.machine_id == machine["id"])
    ).all()
    assert len(tickets) == 1
    # Every request was fully recorded: nothing was lost to the contention.
    assessments = db.scalar(
        select(func.count())
        .select_from(MachineHealthAssessment)
        .where(MachineHealthAssessment.machine_id == machine["id"])
    )
    assert assessments == WORKERS
    assert len(tickets[0].activities) == WORKERS


def test_simultaneous_registration_of_one_email_creates_one_account(
    app: FastAPI, db: Session
) -> None:
    body = {"email": "race@example.com", "full_name": "Race", "password": PASSWORD}

    responses = in_parallel(app, lambda client: client.post(f"{API}/auth/register", json=body))

    assert sorted(r.status_code for r in responses) == [201] + [409] * (WORKERS - 1)
    assert db.scalar(select(func.count()).select_from(User)) == 1


def test_simultaneous_appends_of_the_same_engine_cycle_store_it_once(
    app: FastAPI, make_machine: MachineFactory, as_engineer: Headers, db: Session
) -> None:
    engine = make_machine("turbofan_fd001")
    cycle = {
        "cycle": 1,
        "op_setting_1": 0.0,
        "op_setting_2": 0.0,
        "op_setting_3": 100.0,
        "sensors": {"sensor_2": 642.0},
    }
    url = f"{API}/machines/{engine['id']}/sensor-readings"

    responses = in_parallel(
        app, lambda client: client.post(url, json={"cycles": [cycle]}, headers=as_engineer)
    )

    assert sorted(r.status_code for r in responses) == [201] + [409] * (WORKERS - 1)
    assert db.scalar(select(func.count()).select_from(SensorReading)) == 1


def test_simultaneous_status_changes_apply_one_at_a_time(
    app: FastAPI, make_machine: MachineFactory, as_engineer: Headers, db: Session
) -> None:
    machine = make_machine()
    ticket = (
        TestClient(app)
        .post(
            f"{API}/maintenance/tickets",
            json={"machine_id": machine["id"], "title": "Race me"},
            headers=as_engineer,
        )
        .json()
    )
    url = f"{API}/maintenance/tickets/{ticket['id']}/status"

    responses = in_parallel(
        app, lambda client: client.post(url, json={"status": "resolved"}, headers=as_engineer)
    )

    # One request resolves it; the rest see it already resolved.
    assert sorted(r.status_code for r in responses) == [200] + [409] * (WORKERS - 1)
    stored = db.get(MaintenanceTicket, ticket["id"])
    assert stored is not None and stored.status.value == "resolved"
    assert len(stored.activities) == 1
