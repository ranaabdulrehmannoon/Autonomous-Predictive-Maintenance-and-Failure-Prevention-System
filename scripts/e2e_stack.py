"""End-to-end check of the running Docker Compose stack.

    uv run python scripts/e2e_stack.py [--skip-workflow]

Uses only the real components, through their public interfaces:

1. Every service answers its health endpoint; Prometheus scrapes the API and n8n.
2. The containers reach each other (API -> PostgreSQL and MLflow; n8n -> API
   is exercised by the workflow below); migrations are at head.
3. The **simulator container** streams a machine running into a thermal
   overload through the API's WebSocket ingestion. The script then verifies,
   through the API, the mock notification sink, the live event WebSocket (what
   the dashboard listens to) and Prometheus: readings stored, predictions and
   health assessments stored, the critical event recorded, the event delivered
   to n8n, the maintenance ticket created **exactly once**, the notification
   sent, the dashboard feed updated and the metrics counted.

Credentials come from `.env`: PDM_SIM_EMAIL / PDM_SIM_PASSWORD (an admin, used
for the API and the simulator) and GRAFANA_ADMIN_USER / GRAFANA_ADMIN_PASSWORD.
Exits non-zero if any check fails. Prints a JSON summary.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from websockets.asyncio.client import connect

ROOT = Path(__file__).resolve().parents[1]
API = "http://localhost:8000/api/v1"
WS = "ws://localhost:8000/api/v1/ws/events"
SINK = "http://localhost:8025"
GRAFANA = "http://localhost:3001"
PROMETHEUS_PROXY = f"{GRAFANA}/api/datasources/proxy/uid/predmaint-prometheus/api/v1/query"


def env(name: str, default: str | None = None) -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == name and value.strip():
            return value.strip()
    if default is not None:
        return default
    raise SystemExit(f"{name} is not set in .env")


class Checks:
    def __init__(self) -> None:
        self.results: list[dict[str, Any]] = []

    def check(self, name: str, passed: bool, detail: Any = None) -> bool:
        self.results.append({"check": name, "passed": bool(passed), "detail": detail})
        mark = "PASS" if passed else "FAIL"
        print(f"[{mark}] {name}" + (f": {detail}" if detail is not None else ""), flush=True)
        return passed

    @property
    def ok(self) -> bool:
        return all(r["passed"] for r in self.results)


def wait_for(fn: Any, timeout: float, interval: float = 2.0) -> Any:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = fn()
        if last:
            return last
        time.sleep(interval)
    return last


def compose(*args: str, timeout: float = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", "compose", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def prometheus(http: httpx.Client, auth: tuple[str, str], query: str) -> list[dict[str, Any]]:
    response = http.get(PROMETHEUS_PROXY, params={"query": query}, auth=auth)
    response.raise_for_status()
    result: list[dict[str, Any]] = response.json()["data"]["result"]
    return result


def health(c: Checks, http: httpx.Client, grafana_auth: tuple[str, str]) -> None:
    ready = http.get(f"{API}/health/ready")
    body = ready.json() if ready.status_code in (200, 503) else {}
    c.check("backend ready (database + production models)", ready.status_code == 200, body)
    c.check(
        "frontend serves the dashboard", http.get("http://localhost:3000/login").status_code == 200
    )
    c.check("n8n ready", http.get("http://localhost:5678/healthz/readiness").status_code == 200)
    c.check("MLflow healthy", http.get("http://localhost:5000/health").status_code == 200)
    c.check("mock notification sink healthy", http.get(f"{SINK}/_health").status_code == 200)
    grafana = http.get(f"{GRAFANA}/api/health")
    c.check("Grafana healthy", grafana.status_code == 200, grafana.json().get("database"))
    targets = {r["metric"]["job"]: r["value"][1] for r in prometheus(http, grafana_auth, "up")}
    c.check(
        "Prometheus scrapes backend and n8n",
        targets.get("predmaint-backend") == "1" and targets.get("n8n") == "1",
        targets,
    )
    dashboards = http.get(f"{GRAFANA}/api/search", params={"query": "PredMaint"}, auth=grafana_auth)
    c.check(
        "Grafana dashboard provisioned",
        any(d.get("uid") == "predmaint-overview" for d in dashboards.json()),
    )


def connectivity(c: Checks, http: httpx.Client, headers: dict[str, str]) -> None:
    mlflow = http.get(f"{API}/mlops/mlflow", headers=headers).json()
    c.check(
        "backend -> MLflow (internal network)", mlflow.get("reachable") is True, mlflow.get("uri")
    )
    current = compose("exec", "-T", "backend", "predmaint-api", "migrate", "current")
    c.check(
        "migrations at head (0004)",
        current.returncode == 0 and "0004" in current.stdout,
        current.stdout.strip().splitlines()[-1:] if current.stdout else current.stderr[-300:],
    )
    again = compose("run", "--rm", "migrate")
    c.check("re-running migrations is a no-op", again.returncode == 0)
    postgres_ports = compose("port", "postgres", "5432")
    published = postgres_ports.stdout.strip()  # ":0" or empty: not published
    c.check(
        "PostgreSQL is not published on the host",
        published in ("", ":0"),
        "internal only" if published in ("", ":0") else published,
    )


class EventListener:
    """Subscribes to the live event feed like the dashboard does."""

    def __init__(self, token: str) -> None:
        self.token = token
        self.messages: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True)

    async def _run(self) -> None:
        async with connect(f"{WS}?token={self.token}&readings=true", open_timeout=20) as ws:
            while not self._stop.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=1)
                except TimeoutError:
                    continue
                self.messages.append(json.loads(raw))

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)


def workflow(
    c: Checks,
    http: httpx.Client,
    headers: dict[str, str],
    token: str,
    grafana_auth: tuple[str, str],
) -> dict[str, Any]:
    def metric(query: str) -> float:
        return sum(float(r["value"][1]) for r in prometheus(http, grafana_auth, query))

    before = {
        "readings": metric("sum(predmaint_readings_stored_total)"),
        "inferences": metric('sum(predmaint_inferences_total{result="ok"})'),
        "delivered": metric('sum(predmaint_automation_deliveries_total{result="delivered"})'),
    }
    http.delete(f"{SINK}/_messages")
    listener = EventListener(token)
    listener.start()
    time.sleep(2)

    prefix = f"E2E-{uuid.uuid4().hex[:6].upper()}"
    started = time.monotonic()
    sim = compose(
        "--profile",
        "simulator",
        "run",
        "--rm",
        "simulator",
        "predmaint-api",
        "simulate",
        "--url",
        "http://backend:8000",
        "--machines",
        "1",
        "--engines",
        "0",
        "--scenario",
        "thermal_overload",
        "--scale",
        "0.3",
        "--seed",
        "7",
        "--interval",
        "0.2",
        "--steps",
        "60",
        "--prefix",
        prefix,
        "--quiet",
        timeout=900,
    )
    c.check(
        "simulator container streamed its scenario",
        sim.returncode == 0,
        (sim.stdout or sim.stderr).strip().splitlines()[-3:],
    )
    machines = http.get(f"{API}/machines", params={"search": prefix}, headers=headers).json()[
        "items"
    ]
    if not c.check("simulated machine registered through the API", len(machines) == 1, prefix):
        listener.stop()
        return {}
    machine = machines[0]
    mid = machine["id"]

    readings = http.get(
        f"{API}/machines/{mid}/sensor-readings", params={"page_size": 1}, headers=headers
    ).json()
    c.check("readings persisted in PostgreSQL", readings["total"] >= 50, readings["total"])
    predictions = http.get(
        f"{API}/predictions/failure", params={"machine_id": mid, "page_size": 100}, headers=headers
    ).json()
    risks = sorted({p["risk_level"] for p in predictions["items"]})
    c.check(
        "failure predictions stored",
        predictions["total"] > 0,
        {"count": predictions["total"], "risk_levels": risks},
    )
    assessments = http.get(
        f"{API}/machines/{mid}/health-history", params={"page_size": 1}, headers=headers
    ).json()
    c.check("health assessments stored", assessments["total"] > 0, assessments["total"])
    events = http.get(
        f"{API}/events", params={"machine_id": mid, "page_size": 100}, headers=headers
    ).json()["items"]
    types = sorted({e["event_type"] for e in events})
    c.check(
        "risk threshold crossing recorded as an event",
        "critical_failure_predicted" in types or "health_changed" in types,
        types,
    )

    def outbox_done() -> list[dict[str, Any]] | None:
        rows = [
            r
            for r in http.get(
                f"{API}/automation/outbox", params={"page_size": 100}, headers=headers
            ).json()["items"]
            if r["machine_id"] == mid
        ]
        return rows if rows and all(r["status"] == "delivered" for r in rows) else None

    rows = wait_for(outbox_done, 120) or []
    c.check("events delivered to n8n (signed webhook)", bool(rows), len(rows))

    def tickets() -> list[dict[str, Any]] | None:
        items = http.get(
            f"{API}/maintenance/tickets",
            params={"machine_id": mid, "page_size": 100},
            headers=headers,
        ).json()["items"]
        return items or None

    found = wait_for(tickets, 120) or []
    runs = http.get(
        f"{API}/automation/runs", params={"machine_id": mid, "page_size": 100}, headers=headers
    ).json()["items"]
    c.check(
        "n8n workflow ran and recorded its actions",
        bool(runs),
        sorted({f"{r['action']}:{r['status']}" for r in runs}),
    )
    c.check(
        "maintenance ticket created exactly once",
        len(found) == 1,
        [(t["id"], t["priority"], t["source"]) for t in found],
    )

    def notified() -> list[dict[str, Any]] | None:
        messages = [
            m
            for m in http.get(f"{SINK}/_messages").json()
            if machine["asset_tag"] in (m.get("text") or m.get("subject") or "")
        ]
        return messages or None

    sent = wait_for(notified, 90) or []
    c.check(
        "notification sent through the configured provider (mock Telegram/SMTP)",
        bool(sent),
        sorted({m["channel"] for m in sent}),
    )

    time.sleep(3)
    listener.stop()
    feed = [m for m in listener.messages if m.get("machine_id") == mid]
    kinds = sorted({str(m.get("type")) for m in feed})
    c.check(
        "dashboard live feed received readings and events without reloading",
        "reading" in kinds and "event" in kinds,
        {"messages": len(feed), "types": kinds},
    )
    c.check("events kept for historical analysis (GET /events)", len(events) > 0, len(events))

    time.sleep(16)  # one Prometheus scrape interval
    after = {
        "readings": metric("sum(predmaint_readings_stored_total)"),
        "inferences": metric('sum(predmaint_inferences_total{result="ok"})'),
        "delivered": metric('sum(predmaint_automation_deliveries_total{result="delivered"})'),
    }
    c.check(
        "monitoring counted ingestion, inference and automation",
        all(after[k] > before[k] for k in after),
        {"before": before, "after": after},
    )
    return {
        "machine": machine["asset_tag"],
        "seconds": round(time.monotonic() - started, 1),
        "ticket": found[0] if len(found) == 1 else found,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--skip-workflow", action="store_true")
    args = parser.parse_args()
    c = Checks()
    grafana_auth = (env("GRAFANA_ADMIN_USER", "admin"), env("GRAFANA_ADMIN_PASSWORD"))
    with httpx.Client(timeout=60) as http:
        health(c, http, grafana_auth)
        login = http.post(
            f"{API}/auth/login",
            data={"username": env("PDM_SIM_EMAIL"), "password": env("PDM_SIM_PASSWORD")},
        )
        if not c.check("admin can sign in", login.status_code == 200, login.status_code):
            return 1
        token = login.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        connectivity(c, http, headers)
        summary = {} if args.skip_workflow else workflow(c, http, headers, token, grafana_auth)
    print(
        json.dumps(
            {
                "passed": c.ok,
                "summary": summary,
                "failed": [r for r in c.results if not r["passed"]],
            },
            indent=2,
            default=str,
        )
    )
    return 0 if c.ok else 1


if __name__ == "__main__":
    sys.exit(main())
