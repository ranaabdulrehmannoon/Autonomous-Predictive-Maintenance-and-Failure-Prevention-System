"""Machine types, machine CRUD, listing, and sensor reading storage."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from predmaint_api.db.models import AuditLog, Machine, SensorReading

from .conftest import API, NORMAL_SNAPSHOT, MachineFactory, machine_type_id

Headers = dict[str, str]


# --- machine types -----------------------------------------------------------------


def test_default_machine_types_cover_every_trained_model(
    client: TestClient, as_viewer: Headers
) -> None:
    types = client.get(f"{API}/machine-types", headers=as_viewer).json()

    assert [t["code"] for t in types] == [
        "cnc_milling_machine",
        "turbofan_fd001",
        "turbofan_fd002",
        "turbofan_fd003",
        "turbofan_fd004",
    ]
    by_code = {t["code"]: t for t in types}
    assert by_code["cnc_milling_machine"]["monitoring_profile"] == "ai4i_snapshot"
    assert by_code["cnc_milling_machine"]["cmapss_subset"] is None
    assert by_code["turbofan_fd003"]["monitoring_profile"] == "cmapss_engine"
    assert by_code["turbofan_fd003"]["cmapss_subset"] == "FD003"


def test_admin_creates_a_machine_type(client: TestClient, as_admin: Headers) -> None:
    body = {"code": "lathe", "name": "Lathe", "monitoring_profile": "ai4i_snapshot"}

    created = client.post(f"{API}/machine-types", json=body, headers=as_admin)

    assert created.status_code == 201
    fetched = client.get(f"{API}/machine-types/{created.json()['id']}", headers=as_admin)
    assert fetched.json()["code"] == "lathe"
    assert client.post(f"{API}/machine-types", json=body, headers=as_admin).status_code == 409
    assert client.get(f"{API}/machine-types/9999", headers=as_admin).status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"code": "Bad Code", "name": "x", "monitoring_profile": "ai4i_snapshot"},
        {"code": "engine", "name": "x", "monitoring_profile": "cmapss_engine"},  # subset missing
        {
            "code": "mill",
            "name": "x",
            "monitoring_profile": "ai4i_snapshot",
            "cmapss_subset": "FD001",
        },
        {
            "code": "engine",
            "name": "x",
            "monitoring_profile": "cmapss_engine",
            "cmapss_subset": "FD9",
        },
        {"code": "mill", "name": "x", "monitoring_profile": "vibration"},
    ],
)
def test_invalid_machine_types_are_rejected(
    client: TestClient, as_admin: Headers, body: dict[str, Any]
) -> None:
    assert client.post(f"{API}/machine-types", json=body, headers=as_admin).status_code == 422


# --- create and read ---------------------------------------------------------------


def test_register_machine(client: TestClient, as_engineer: Headers, db: Session) -> None:
    type_id = machine_type_id(client, as_engineer, "cnc_milling_machine")
    body = {
        "asset_tag": "CNC-001",
        "name": "Mill line 1",
        "machine_type_id": type_id,
        "location": "Hall A",
        "installed_at": "2024-03-01T09:00:00+05:00",
    }

    response = client.post(f"{API}/machines", json=body, headers=as_engineer)

    assert response.status_code == 201
    machine = response.json()
    assert machine["asset_tag"] == "CNC-001"
    assert machine["machine_type"]["code"] == "cnc_milling_machine"
    assert machine["is_active"] is True
    assert machine["current_risk_level"] is None
    assert machine["installed_at"] == "2024-03-01T04:00:00Z"  # stored and returned in UTC
    stored = db.get(Machine, machine["id"])
    assert stored is not None and stored.created_by_id is not None
    audit = db.scalar(select(AuditLog).where(AuditLog.action == "machine.created"))
    assert audit is not None and audit.entity_id == machine["id"]


def test_asset_tag_must_be_unique(
    client: TestClient, make_machine: MachineFactory, as_engineer: Headers
) -> None:
    machine = make_machine(asset_tag="DUP-1")

    again = client.post(
        f"{API}/machines",
        json={
            "asset_tag": "DUP-1",
            "name": "Other",
            "machine_type_id": machine["machine_type"]["id"],
        },
        headers=as_engineer,
    )

    assert again.status_code == 409
    assert "DUP-1" in again.json()["error"]["message"]


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"machine_type_id": 99999}, None),
        ({"asset_tag": "has space"}, "asset_tag"),
        ({"asset_tag": ""}, "asset_tag"),
        ({"name": ""}, "name"),
        ({"installed_at": "2024-03-01T09:00:00"}, "installed_at"),  # no time zone
        ({"unexpected": 1}, "unexpected"),
    ],
)
def test_invalid_machines_are_rejected(
    client: TestClient, as_engineer: Headers, change: dict[str, Any], field: str | None
) -> None:
    type_id = machine_type_id(client, as_engineer, "cnc_milling_machine")
    body = {"asset_tag": "OK-1", "name": "Mill", "machine_type_id": type_id, **change}

    response = client.post(f"{API}/machines", json=body, headers=as_engineer)

    assert response.status_code == 422
    if field:
        assert any(d["field"] == field for d in response.json()["error"]["details"])


def test_machine_detail_includes_activity_summary(
    client: TestClient, make_machine: MachineFactory, as_engineer: Headers, as_viewer: Headers
) -> None:
    machine = make_machine()
    client.post(
        f"{API}/machines/{machine['id']}/sensor-readings",
        json={"snapshots": [NORMAL_SNAPSHOT, NORMAL_SNAPSHOT]},
        headers=as_engineer,
    )
    client.post(
        f"{API}/maintenance/tickets",
        json={"machine_id": machine["id"], "title": "Check spindle"},
        headers=as_engineer,
    )

    detail = client.get(f"{API}/machines/{machine['id']}", headers=as_viewer)

    assert detail.status_code == 200
    body = detail.json()
    assert (body["open_tickets"], body["sensor_readings"]) == (1, 2)
    assert body["latest_reading_at"] is not None
    assert client.get(f"{API}/machines/99999", headers=as_viewer).status_code == 404


# --- list --------------------------------------------------------------------------


@pytest.fixture
def fleet(make_machine: MachineFactory) -> list[dict[str, Any]]:
    return [
        make_machine(asset_tag="CNC-B", name="Beta mill", location="Hall A"),
        make_machine(asset_tag="CNC-A", name="Alpha mill", location="Hall B"),
        make_machine("turbofan_fd001", asset_tag="ENG-1", name="Engine one", location="Hangar"),
        make_machine("turbofan_fd002", asset_tag="ENG-2", name="Engine two", location="Hangar"),
        make_machine(asset_tag="CNC-C", name="Gamma 100%_done", location=None),
    ]


def tags(client: TestClient, headers: Headers, query: str) -> list[str]:
    response = client.get(f"{API}/machines?{query}", headers=headers)
    assert response.status_code == 200, response.text
    return [m["asset_tag"] for m in response.json()["items"]]


def test_list_filters_and_search(
    client: TestClient, fleet: list[dict[str, Any]], as_viewer: Headers, as_admin: Headers
) -> None:
    assert tags(client, as_viewer, "") == ["CNC-A", "CNC-B", "CNC-C", "ENG-1", "ENG-2"]
    assert tags(client, as_viewer, "monitoring_profile=cmapss_engine") == ["ENG-1", "ENG-2"]
    type_id = fleet[2]["machine_type"]["id"]
    assert tags(client, as_viewer, f"machine_type_id={type_id}") == ["ENG-1"]
    assert tags(client, as_viewer, "search=hangar") == ["ENG-1", "ENG-2"]
    assert tags(client, as_viewer, "search=alpha") == ["CNC-A"]
    # LIKE wildcards in the search term are matched literally.
    assert tags(client, as_viewer, "search=100%25_done") == ["CNC-C"]
    assert tags(client, as_viewer, "search=%25") == ["CNC-C"]

    client.post(f"{API}/machines/{fleet[0]['id']}/deactivate", headers=as_admin)
    assert tags(client, as_viewer, "is_active=false") == ["CNC-B"]
    assert "CNC-B" not in tags(client, as_viewer, "is_active=true")


def test_list_sorting(client: TestClient, fleet: list[dict[str, Any]], as_viewer: Headers) -> None:
    assert tags(client, as_viewer, "sort=name") == ["CNC-A", "CNC-B", "ENG-1", "ENG-2", "CNC-C"]
    assert tags(client, as_viewer, "sort=-asset_tag") == [
        "ENG-2",
        "ENG-1",
        "CNC-C",
        "CNC-B",
        "CNC-A",
    ]
    assert tags(client, as_viewer, "sort=created_at")[0] == "CNC-B"
    assert tags(client, as_viewer, "sort=location")[-1] == "CNC-C"  # NULL sorts last

    bad = client.get(f"{API}/machines?sort=hashed_password", headers=as_viewer)
    assert bad.status_code == 422
    assert "asset_tag" in bad.json()["error"]["details"]["sortable_fields"]


def test_list_pagination(
    client: TestClient, fleet: list[dict[str, Any]], as_viewer: Headers
) -> None:
    first = client.get(f"{API}/machines?page_size=2", headers=as_viewer).json()
    third = client.get(f"{API}/machines?page_size=2&page=3", headers=as_viewer).json()
    beyond = client.get(f"{API}/machines?page_size=2&page=9", headers=as_viewer).json()

    assert (first["total"], first["pages"], first["page"], first["page_size"]) == (5, 3, 1, 2)
    assert [m["asset_tag"] for m in first["items"]] == ["CNC-A", "CNC-B"]
    assert [m["asset_tag"] for m in third["items"]] == ["ENG-2"]
    assert beyond["items"] == [] and beyond["total"] == 5
    for query in ("page=0", "page_size=0", "page_size=101", "page=abc"):
        assert client.get(f"{API}/machines?{query}", headers=as_viewer).status_code == 422, query


# --- update and deactivate ---------------------------------------------------------


def test_update_changes_only_the_given_fields_and_is_audited(
    client: TestClient, make_machine: MachineFactory, as_engineer: Headers, as_admin: Headers
) -> None:
    machine = make_machine(location="Hall A", description="Original")

    response = client.patch(
        f"{API}/machines/{machine['id']}",
        json={"name": "Renamed", "location": None},
        headers=as_engineer,
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["name"], body["location"], body["description"]) == ("Renamed", None, "Original")
    assert body["asset_tag"] == machine["asset_tag"]
    audit = client.get(
        f"{API}/audit-logs?entity_type=machine&entity_id={machine['id']}&action=machine.updated",
        headers=as_admin,
    ).json()
    assert audit["items"][0]["changes"] == {
        "name": {"from": machine["name"], "to": "Renamed"},
        "location": {"from": "Hall A", "to": None},
    }


def test_update_rejects_immutable_and_invalid_fields(
    client: TestClient, make_machine: MachineFactory, as_engineer: Headers
) -> None:
    machine = make_machine()
    url = f"{API}/machines/{machine['id']}"

    assert client.patch(url, json={"asset_tag": "NEW"}, headers=as_engineer).status_code == 422
    assert client.patch(url, json={"machine_type_id": 2}, headers=as_engineer).status_code == 422
    assert client.patch(url, json={"name": None}, headers=as_engineer).status_code == 422
    assert (
        client.patch(f"{API}/machines/9999", json={"name": "x"}, headers=as_engineer).status_code
        == 404
    )
    # A no-op update succeeds and writes no audit entry.
    assert client.patch(url, json={"name": machine["name"]}, headers=as_engineer).status_code == 200


def test_deactivate_keeps_history_and_blocks_new_data(
    client: TestClient,
    make_machine: MachineFactory,
    as_engineer: Headers,
    as_admin: Headers,
    db: Session,
) -> None:
    machine = make_machine()
    url = f"{API}/machines/{machine['id']}"
    readings = {"snapshots": [NORMAL_SNAPSHOT]}
    assert (
        client.post(f"{url}/sensor-readings", json=readings, headers=as_engineer).status_code == 201
    )

    deactivated = client.post(f"{url}/deactivate", headers=as_admin)

    assert deactivated.status_code == 200
    assert deactivated.json()["is_active"] is False
    assert deactivated.json()["deactivated_at"] is not None
    assert client.post(f"{url}/deactivate", headers=as_admin).status_code == 409
    blocked = client.post(f"{url}/sensor-readings", json=readings, headers=as_engineer)
    assert blocked.status_code == 409
    assert "deactivated" in blocked.json()["error"]["message"]
    # History is still there and still readable.
    assert db.scalar(select(func.count()).select_from(SensorReading)) == 1
    assert client.get(f"{url}/sensor-readings", headers=as_engineer).json()["total"] == 1

    reactivated = client.post(f"{url}/activate", headers=as_admin)
    assert reactivated.json()["is_active"] is True
    assert reactivated.json()["deactivated_at"] is None
    assert client.post(f"{url}/activate", headers=as_admin).status_code == 409
    assert (
        client.post(f"{url}/sensor-readings", json=readings, headers=as_engineer).status_code == 201
    )


# --- sensor readings ---------------------------------------------------------------


def test_snapshot_readings_are_stored_with_provenance(
    client: TestClient, make_machine: MachineFactory, as_engineer: Headers
) -> None:
    machine = make_machine()
    url = f"{API}/machines/{machine['id']}/sensor-readings"
    body = {
        "snapshots": [
            {**NORMAL_SNAPSHOT, "recorded_at": "2026-01-01T10:00:00Z", "source": "simulated"},
            {**NORMAL_SNAPSHOT, "recorded_at": "2026-01-02T10:00:00Z", "torque_nm": 50.0},
        ]
    }

    stored = client.post(url, json=body, headers=as_engineer)

    assert stored.status_code == 201
    assert stored.json()["stored"] == 2
    page = client.get(url, headers=as_engineer).json()
    assert page["total"] == 2
    newest, oldest = page["items"]
    assert newest["recorded_at"] == "2026-01-02T10:00:00Z"
    assert (oldest["source"], newest["source"]) == ("simulated", "manual")
    assert newest["values"]["torque_nm"] == 50.0 and newest["values"]["type"] == "M"
    assert newest["cycle"] is None
    filtered = client.get(f"{url}?recorded_to=2026-01-01T23:00:00Z", headers=as_engineer).json()
    assert filtered["total"] == 1
    ascending = client.get(f"{url}?sort=recorded_at", headers=as_engineer).json()
    assert ascending["items"][0]["recorded_at"] == "2026-01-01T10:00:00Z"


def cycle(number: int, **overrides: Any) -> dict[str, Any]:
    return {
        "cycle": number,
        "op_setting_1": 0.0,
        "op_setting_2": 0.0,
        "op_setting_3": 100.0,
        "sensors": {"sensor_2": 642.0, "sensor_3": 1589.0},
        **overrides,
    }


def test_engine_cycle_history_must_be_continuous_and_append_only(
    client: TestClient, make_machine: MachineFactory, as_engineer: Headers
) -> None:
    engine = make_machine("turbofan_fd001")
    url = f"{API}/machines/{engine['id']}/sensor-readings"

    def post(*numbers: int) -> Any:
        return client.post(url, json={"cycles": [cycle(n) for n in numbers]}, headers=as_engineer)

    must_start_at_one = post(5, 6)
    assert must_start_at_one.status_code == 409
    assert must_start_at_one.json()["error"]["details"]["next_expected_cycle"] == 1

    assert post(2, 1, 3).status_code == 201  # order within a request does not matter
    assert post(1, 2).status_code == 409
    rewrite = post(3)
    assert rewrite.status_code == 409
    assert "already stored" in rewrite.json()["error"]["message"]
    gap = post(6, 7)
    assert gap.status_code == 409
    assert gap.json()["error"]["details"] == {"last_stored_cycle": 3, "next_expected_cycle": 4}
    assert post(4, 6).status_code == 422  # gap inside one request
    assert post(4, 4).status_code == 422  # duplicate inside one request
    assert post(4, 5).status_code == 201

    page = client.get(f"{url}?sort=cycle", headers=as_engineer).json()
    assert [r["cycle"] for r in page["items"]] == [1, 2, 3, 4, 5]
    assert page["items"][0]["values"]["sensor_2"] == 642.0


def test_readings_must_match_the_machine_type(
    client: TestClient, make_machine: MachineFactory, as_engineer: Headers
) -> None:
    mill, engine = make_machine(), make_machine("turbofan_fd001")

    wrong_for_mill = client.post(
        f"{API}/machines/{mill['id']}/sensor-readings",
        json={"cycles": [cycle(1)]},
        headers=as_engineer,
    )
    wrong_for_engine = client.post(
        f"{API}/machines/{engine['id']}/sensor-readings",
        json={"snapshots": [NORMAL_SNAPSHOT]},
        headers=as_engineer,
    )

    assert wrong_for_mill.status_code == wrong_for_engine.status_code == 409
    assert wrong_for_mill.json()["error"]["details"] == {
        "required_profile": "cmapss_engine",
        "machine_profile": "ai4i_snapshot",
    }


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"snapshots": [], "cycles": None},
        {"snapshots": [NORMAL_SNAPSHOT], "cycles": [cycle(1)]},
        {"snapshots": [{**NORMAL_SNAPSHOT, "torque_nm": -1}]},
        {"snapshots": [{**NORMAL_SNAPSHOT, "air_temperature_k": 25}]},  # Celsius, not Kelvin
        {"snapshots": [{**NORMAL_SNAPSHOT, "type": "X"}]},
        {"snapshots": [{k: v for k, v in NORMAL_SNAPSHOT.items() if k != "torque_nm"}]},
        {"snapshots": [{**NORMAL_SNAPSHOT, "source": "guess"}]},
        {"snapshots": [{**NORMAL_SNAPSHOT, "recorded_at": "2026-01-01T10:00:00"}]},
        {"cycles": [cycle(0)]},
        {"cycles": [cycle(1, sensors={})]},
        {"cycles": [cycle(1, sensors={"sensor_22": 1.0})]},
        {"cycles": [cycle(1, sensors={"temperature": 1.0})]},
        {"cycles": [cycle(1, op_setting_1="high")]},
    ],
)
def test_invalid_readings_are_rejected(
    client: TestClient,
    make_machine: MachineFactory,
    as_engineer: Headers,
    body: dict[str, Any],
    db: Session,
) -> None:
    machine = make_machine()

    response = client.post(
        f"{API}/machines/{machine['id']}/sensor-readings", json=body, headers=as_engineer
    )

    assert response.status_code == 422, response.text
    assert db.scalar(select(func.count()).select_from(SensorReading)) == 0
