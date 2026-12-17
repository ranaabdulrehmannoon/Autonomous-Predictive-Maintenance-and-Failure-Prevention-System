"""Fixtures for the live automation suite (API + n8n + notification sink).

These tests drive the real running stack: the API on port 8000 with
automation enabled in ``n8n`` ticket mode, n8n and the mock sink from
``docker compose --profile automation``, and the development database.
They are opt-in (``--automation-live``) because they need those services and
change data: every machine they create is tagged ``AUTO-...`` and deleted
afterwards, together with its events, tickets, schedules and runs.
"""

from __future__ import annotations

import json
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from predmaint_api.config import ApiSettings, load_api_settings
from predmaint_api.db.enums import UserRole
from predmaint_api.db.models import Machine, User
from predmaint_api.db.session import build_engine, build_session_factory
from predmaint_api.security import create_access_token
from predmaint_api.services.automation import SIGNATURE_HEADER, TIMESTAMP_HEADER, sign_payload
from tests.conftest import REPO_ROOT

API = "http://127.0.0.1:8000/api/v1"
N8N = "http://127.0.0.1:5678"
SINK = "http://127.0.0.1:8025"
TAG_PREFIX = "AUTO-"

# Real AI4I 2020 rows (by UDI) that the trained models put at each risk level.
# Found by running the inference engine over the dataset; the tests assert the
# level the API returns, so a retrained model that disagrees fails loudly.
SNAPSHOTS: dict[str, dict[str, Any]] = {
    "healthy": {  # UDI 1997
        "type": "M",
        "air_temperature_k": 298.4,
        "process_temperature_k": 308.0,
        "rotational_speed_rpm": 1416,
        "torque_nm": 38.2,
        "tool_wear_min": 198,
    },
    "warning": {  # UDI 156: unusual operating state, low failure probability
        "type": "H",
        "air_temperature_k": 298.4,
        "process_temperature_k": 308.2,
        "rotational_speed_rpm": 1987,
        "torque_nm": 19.8,
        "tool_wear_min": 198,
    },
    "high": {  # UDI 78: worn tool
        "type": "L",
        "air_temperature_k": 298.8,
        "process_temperature_k": 308.9,
        "rotational_speed_rpm": 1455,
        "torque_nm": 41.3,
        "tool_wear_min": 208,
    },
    "critical": {  # UDI 51: recorded failure in the dataset
        "type": "L",
        "air_temperature_k": 298.9,
        "process_temperature_k": 309.1,
        "rotational_speed_rpm": 2861,
        "torque_nm": 4.6,
        "tool_wear_min": 143,
    },
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if "tests/automation" not in item.path.as_posix():
            continue
        item.add_marker(pytest.mark.automation)
        if not config.getoption("--automation-live"):
            item.add_marker(
                pytest.mark.skip(reason="live automation suite: pass --automation-live to run it")
            )


def read_env(name: str) -> str:
    """A value from the repository ``.env`` (the stack's configuration)."""
    for line in (REPO_ROOT / ".env").read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == name:
            return value.strip()
    raise AssertionError(f"{name} is not set in .env")


def wait_for(
    check: Callable[[], Any], *, timeout: float = 60, interval: float = 1, what: str = "condition"
) -> Any:
    """Poll ``check`` until it returns something truthy."""
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        last = check()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"timed out after {timeout:.0f}s waiting for {what}; last value: {last!r}")


class Live:
    """Handles to the running services."""

    def __init__(self, settings: ApiSettings, factory: sessionmaker[Session], admin: User) -> None:
        self.settings = settings
        self.factory = factory
        token, _ = create_access_token(admin.id, settings)
        self.headers = {"Authorization": f"Bearer {token}"}
        assert settings.automation_api_key is not None
        assert settings.automation_webhook_secret is not None
        self.key_headers = {"X-Automation-Key": settings.automation_api_key.get_secret_value()}
        self.secret = settings.automation_webhook_secret.get_secret_value()
        self.http = httpx.Client(timeout=120)

    # --- API ---

    def get(self, path: str, **params: Any) -> Any:
        response = self.http.get(f"{API}{path}", headers=self.headers, params=params)
        assert response.status_code == 200, f"GET {path}: {response.status_code} {response.text}"
        return response.json()

    def post(self, path: str, body: Any = None, *, expect: int = 200) -> Any:
        response = self.http.post(f"{API}{path}", headers=self.headers, json=body)
        assert response.status_code == expect, (
            f"POST {path}: {response.status_code} {response.text}"
        )
        return response.json() if response.content else None

    def assess(self, machine_id: int, level: str) -> dict[str, Any]:
        result: dict[str, Any] = self.post(
            f"/machines/{machine_id}/health-assessments",
            {"snapshot": SNAPSHOTS[level]},
            expect=201,
        )
        assert result["overall_risk_level"] == level, (
            f"the model now rates this snapshot {result['overall_risk_level']}, not {level}"
        )
        return result

    def outbox(self, machine_id: int) -> list[dict[str, Any]]:
        items = self.get("/automation/outbox", page_size=100)["items"]
        return [item for item in items if item["machine_id"] == machine_id]

    def wait_delivered(
        self, machine_id: int, *, count: int | None = None, timeout: float = 90
    ) -> list[dict[str, Any]]:
        def done() -> list[dict[str, Any]] | None:
            rows = self.outbox(machine_id)
            if (
                rows
                and all(r["status"] == "delivered" for r in rows)
                and (count is None or len(rows) >= count)
            ):
                return rows
            return None

        rows: list[dict[str, Any]] = wait_for(
            done, timeout=timeout, what=f"deliveries for machine {machine_id}"
        )
        return rows

    def runs(self, machine_id: int) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = self.get(
            "/automation/runs", machine_id=machine_id, page_size=100
        )["items"]
        return items

    def tickets(self, machine_id: int) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = self.get(
            "/maintenance/tickets", machine_id=machine_id, page_size=100
        )["items"]
        return items

    def schedules(self, machine_id: int) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = self.get(
            "/maintenance/schedules", machine_id=machine_id, page_size=100
        )["items"]
        return items

    # --- n8n ---

    def signed_post(
        self, path: str, body: bytes, *, secret: str | None = None, timestamp: int | None = None
    ) -> httpx.Response:
        sent_at = timestamp if timestamp is not None else int(time.time())
        headers = {
            "Content-Type": "application/json",
            TIMESTAMP_HEADER: str(sent_at),
            SIGNATURE_HEADER: sign_payload(secret or self.secret, sent_at, body),
        }
        return self.http.post(f"{N8N}/webhook/{path}", content=body, headers=headers)

    def run_workflow(self, target: str) -> dict[str, Any]:
        response = self.signed_post(f"predmaint/run/{target}", b"{}")
        assert response.status_code == 200, response.text
        result: dict[str, Any] = response.json()
        return result

    # --- sink ---

    def messages(self, channel: str | None = None) -> list[dict[str, Any]]:
        params = {"channel": channel} if channel else {}
        items: list[dict[str, Any]] = self.http.get(f"{SINK}/_messages", params=params).json()
        return items

    def messages_about(self, text: str, channel: str = "telegram") -> list[dict[str, Any]]:
        return [
            m for m in self.messages(channel) if text in (m.get("text") or m.get("subject") or "")
        ]

    def arm_failures(self, channel: str, count: int, status: int = 500) -> None:
        self.http.post(
            f"{SINK}/_control/fail", json={"channel": channel, "count": count, "status": status}
        )

    def clear_failures(self) -> None:
        for channel in ("telegram", "email"):
            self.arm_failures(channel, 0)


def compose(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    import os

    return subprocess.run(
        ["docker", "compose", "--profile", "automation", *args],
        cwd=REPO_ROOT,
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


@pytest.fixture(scope="session")
def live() -> Iterator[Live]:
    settings = load_api_settings(REPO_ROOT)
    problems = []
    for name, url in (
        ("API", f"{API}/health"),
        ("n8n", f"{N8N}/healthz/readiness"),
        ("mock sink", f"{SINK}/_health"),
    ):
        try:
            if httpx.get(url, timeout=5).status_code != 200:
                problems.append(f"{name} is not healthy at {url}")
        except httpx.HTTPError as exc:
            problems.append(f"{name} is not reachable at {url}: {exc}")
    if problems:
        pytest.fail("; ".join(problems) + " (start the stack: see docs/AUTOMATION.md)")
    if not (settings.automation_api_key and settings.automation_webhook_secret):
        pytest.fail("AUTOMATION_API_KEY and AUTOMATION_WEBHOOK_SECRET must be set in .env")
    engine = build_engine(settings)
    factory = build_session_factory(engine)
    with factory() as session:
        admin = session.scalars(
            select(User).where(User.role == UserRole.ADMIN, User.is_active).order_by(User.id)
        ).first()
        engineers = session.scalars(
            select(User).where(User.role == UserRole.ENGINEER, User.is_active)
        ).all()
    if admin is None or not engineers:
        pytest.fail("the development database needs an active admin and engineer")
    handle = Live(settings, factory, admin)
    status = handle.get("/automation/status")
    if not (status["enabled"] and status["delivery_configured"] and status["ticket_mode"] == "n8n"):
        pytest.fail(
            f"the running API must have automation enabled in n8n ticket mode, got {status}"
        )
    yield handle
    handle.clear_failures()
    with factory() as session:
        session.execute(delete(Machine).where(Machine.asset_tag.like(f"{TAG_PREFIX}%")))
        session.commit()
    engine.dispose()
    handle.http.close()


@pytest.fixture
def make_machine(live: Live) -> Callable[..., dict[str, Any]]:
    types = {t["code"]: t["id"] for t in live.get("/machine-types")}

    def factory(
        criticality: str = "medium", type_code: str = "cnc_milling_machine"
    ) -> dict[str, Any]:
        tag = f"{TAG_PREFIX}{uuid.uuid4().hex[:8].upper()}"
        machine: dict[str, Any] = live.post(
            "/machines",
            {
                "asset_tag": tag,
                "name": f"Automation test {tag}",
                "machine_type_id": types[type_code],
                "criticality": criticality,
                "location": "Automation test cell",
            },
            expect=201,
        )
        return machine

    return factory


def compact(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
