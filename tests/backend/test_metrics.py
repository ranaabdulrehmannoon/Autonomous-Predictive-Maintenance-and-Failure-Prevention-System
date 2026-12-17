"""Prometheus metrics at GET /metrics: only quantities the system records."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from tests.backend.conftest import API, NORMAL_SNAPSHOT, MachineFactory


def sample(text: str, name: str, **labels: str) -> float | None:
    """The value of one sample in the exposition format, or None when absent."""
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(name):
            continue
        match = re.match(rf"^{re.escape(name)}(\{{(?P<labels>.*)\}})? (?P<value>\S+)$", line)
        if not match:
            continue
        found = dict(re.findall(r'(\w+)="([^"]*)"', match["labels"] or ""))
        if all(found.get(key) == value for key, value in labels.items()):
            return float(match["value"])
    return None


def scrape(client: TestClient) -> str:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    text: str = response.text
    return text


def test_metrics_report_database_state(client: TestClient) -> None:
    text = scrape(client)
    assert sample(text, "predmaint_database_up") == 1
    assert sample(text, "predmaint_database_query_seconds") is not None
    # Families from the database exist even when empty (HELP/TYPE lines are emitted).
    for family in (
        "predmaint_automation_outbox",
        "predmaint_open_tickets",
        "predmaint_drift_status",
    ):
        assert f"# TYPE {family} gauge" in text


def test_http_requests_are_counted_by_route_template(
    client: TestClient, as_viewer: dict[str, str], make_machine: MachineFactory
) -> None:
    machine = make_machine()
    route = f"{API}/machines/{{machine_id}}"
    before = (
        sample(
            scrape(client), "predmaint_http_requests_total", method="GET", route=route, status="200"
        )
        or 0
    )
    for _ in range(3):
        assert client.get(f"{API}/machines/{machine['id']}", headers=as_viewer).status_code == 200
    client.get(f"{API}/machines/999999", headers=as_viewer)
    client.get("/no/such/path")
    text = scrape(client)
    assert sample(
        text, "predmaint_http_requests_total", method="GET", route=route, status="200"
    ) == (before + 3)
    assert (sample(text, "predmaint_http_requests_total", route=route, status="404") or 0) >= 1
    assert sample(text, "predmaint_http_requests_total", route="unmatched", status="404")
    # No raw path (with an id) ever becomes a label.
    assert f'route="{API}/machines/{machine["id"]}"' not in text
    assert sample(text, "predmaint_http_request_duration_seconds_count", route=route)


def test_stored_readings_and_tickets_are_reported(
    client: TestClient, as_engineer: dict[str, str], make_machine: MachineFactory
) -> None:
    machine = make_machine()
    labels = {"profile": "ai4i_snapshot", "source": "simulated"}
    before = sample(scrape(client), "predmaint_readings_stored_total", **labels) or 0
    body = {"snapshots": [{**NORMAL_SNAPSHOT, "source": "simulated"}] * 4}
    response = client.post(
        f"{API}/machines/{machine['id']}/sensor-readings", json=body, headers=as_engineer
    )
    assert response.status_code == 201, response.text
    ticket = client.post(
        f"{API}/maintenance/tickets",
        json={"machine_id": machine["id"], "title": "Check spindle", "priority": "high"},
        headers=as_engineer,
    )
    assert ticket.status_code == 201, ticket.text
    text = scrape(client)
    assert sample(text, "predmaint_readings_stored_total", **labels) == before + 4
    assert sample(text, "predmaint_open_tickets", priority="high") == 1


@pytest.mark.usefixtures("needs_models")
def test_inferences_are_counted_with_their_result(
    client: TestClient, as_engineer: dict[str, str], make_machine: MachineFactory
) -> None:
    machine = make_machine()
    before = sample(scrape(client), "predmaint_inferences_total", kind="failure", result="ok") or 0
    response = client.post(
        f"{API}/machines/{machine['id']}/predictions/failure",
        json=NORMAL_SNAPSHOT,
        headers=as_engineer,
    )
    assert response.status_code == 201, response.text
    text = scrape(client)
    assert sample(text, "predmaint_inferences_total", kind="failure", result="ok") == before + 1
    assert sample(text, "predmaint_inference_duration_seconds_count", kind="failure")


def test_metrics_can_be_disabled(database_url: object) -> None:
    from predmaint_api.main import create_app
    from tests.backend.conftest import make_settings

    app = create_app(make_settings(database_url, metrics_enabled=False), run_bootstrap=False)  # type: ignore[arg-type]
    with TestClient(app) as client:
        assert client.get("/metrics").status_code == 404
