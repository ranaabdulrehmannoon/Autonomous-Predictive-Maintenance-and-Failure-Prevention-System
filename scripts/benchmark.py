"""Measure the running Docker Compose stack (no invented numbers: everything is timed here).

    uv run python scripts/benchmark.py [--requests 50] [--output reports/benchmark.json]

Measures, against http://localhost:8000 with the stack from docker-compose.yml:

* API latency (client-side wall time, sequential requests, warm caches) for
  read endpoints and the model-backed endpoints;
* sensor ingestion throughput through the real WebSocket path, using the
  simulator container with no delay between readings;
* PostgreSQL plans and execution times of the hottest queries (EXPLAIN ANALYZE);
* container memory and CPU (docker stats).

Prints a JSON report and writes it to --output. Test conditions (machine,
container limits, data volume) are recorded in the report.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
API = "http://localhost:8000/api/v1"
SNAPSHOT = {
    "type": "M",
    "air_temperature_k": 300.1,
    "process_temperature_k": 310.2,
    "rotational_speed_rpm": 1520.0,
    "torque_nm": 41.0,
    "tool_wear_min": 120.0,
}


def env(name: str) -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == name and value.strip():
            return value.strip()
    raise SystemExit(f"{name} is not set in .env")


def compose(*args: str, timeout: float = 900) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", "compose", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def timed(http: httpx.Client, method: str, url: str, n: int, **kwargs: Any) -> dict[str, Any]:
    durations, statuses = [], set()
    for _ in range(n):
        started = time.perf_counter()
        response = http.request(method, url, **kwargs)
        durations.append((time.perf_counter() - started) * 1000)
        statuses.add(response.status_code)
    durations.sort()
    return {
        "requests": n,
        "status_codes": sorted(statuses),
        "p50_ms": round(statistics.median(durations), 1),
        "p95_ms": round(durations[max(0, int(len(durations) * 0.95) - 1)], 1),
        "max_ms": round(durations[-1], 1),
        "mean_ms": round(statistics.fmean(durations), 1),
    }


def api_latency(http: httpx.Client, headers: dict[str, str], n: int) -> dict[str, Any]:
    types = {t["code"]: t["id"] for t in http.get(f"{API}/machine-types", headers=headers).json()}
    cnc = http.post(
        f"{API}/machines",
        headers=headers,
        json={
            "asset_tag": f"BENCH-{uuid.uuid4().hex[:6].upper()}",
            "name": "Benchmark machine",
            "machine_type_id": types["cnc_milling_machine"],
        },
    ).json()
    mid = cnc["id"]
    results = {
        "GET /health (liveness)": timed(http, "GET", f"{API}/health", n),
        "GET /health/ready (DB + models)": timed(http, "GET", f"{API}/health/ready", n),
        "GET /machines (page of 20)": timed(http, "GET", f"{API}/machines", n, headers=headers),
        "GET /machines/{id}": timed(http, "GET", f"{API}/machines/{mid}", n, headers=headers),
        "GET /dashboard/summary": timed(
            http, "GET", f"{API}/dashboard/summary", n, headers=headers
        ),
        "GET /events (page of 20)": timed(http, "GET", f"{API}/events", n, headers=headers),
        "GET /predictions/failure (page of 20)": timed(
            http, "GET", f"{API}/predictions/failure", n, headers=headers
        ),
        "POST failure prediction (model + SHAP factors, stored)": timed(
            http,
            "POST",
            f"{API}/machines/{mid}/predictions/failure",
            n,
            headers=headers,
            json=SNAPSHOT,
        ),
        "POST anomaly detection (stored)": timed(
            http,
            "POST",
            f"{API}/machines/{mid}/predictions/anomaly",
            n,
            headers=headers,
            json=SNAPSHOT,
        ),
        "POST health assessment (failure + anomaly + risk, stored)": timed(
            http,
            "POST",
            f"{API}/machines/{mid}/health-assessments",
            max(10, n // 5),
            headers=headers,
            json={"snapshot": SNAPSHOT},
        ),
    }
    return {"machine_id": mid, "endpoints": results}


def ingestion(prefix: str, machines: int, steps: int) -> dict[str, Any]:
    started = time.perf_counter()
    run = compose(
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
        str(machines),
        "--engines",
        "0",
        "--scenario",
        "normal",
        "--interval",
        "0",
        "--steps",
        str(steps),
        "--prefix",
        prefix,
        "--quiet",
    )
    elapsed = time.perf_counter() - started
    lines = [
        line.strip() for line in run.stdout.splitlines() if "sent" in line and "stored" in line
    ]
    stored = 0
    for line in lines:
        part = line.split("stored", 1)[1].split(",", 1)[0]
        stored += int(part.strip())
    return {
        "machines": machines,
        "readings_per_machine": steps,
        "stored": stored,
        "wall_seconds_including_container_start": round(elapsed, 1),
        "readings_per_second_including_container_start": round(stored / elapsed, 1),
        "simulator_summary": lines,
        "note": "One WebSocket connection per machine; each reading is validated, stored, "
        "monitored (limits, change detection) and every Nth reading triggers model inference.",
        "exit_code": run.returncode,
    }


def explain(sql: str) -> dict[str, Any]:
    user, db = env("POSTGRES_USER"), env("POSTGRES_DB")
    result = compose(
        "exec",
        "-T",
        "postgres",
        "psql",
        "-U",
        user,
        "-d",
        db,
        "-At",
        "-c",
        f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql}",
    )
    plan = json.loads(result.stdout)[0]
    node = plan["Plan"]
    nodes, stack = [], [node]
    while stack:
        current = stack.pop()
        nodes.append(
            current.get("Node Type")
            + (f" on {current['Relation Name']}" if "Relation Name" in current else "")
            + (f" using {current['Index Name']}" if "Index Name" in current else "")
        )
        stack.extend(current.get("Plans", []))
    return {
        "execution_ms": plan["Execution Time"],
        "planning_ms": plan["Planning Time"],
        "plan": nodes,
    }


def database() -> dict[str, Any]:
    user, db = env("POSTGRES_USER"), env("POSTGRES_DB")
    counts = compose(
        "exec",
        "-T",
        "postgres",
        "psql",
        "-U",
        user,
        "-d",
        db,
        "-At",
        "-c",
        "SELECT (SELECT count(*) FROM sensor_readings), "
        "(SELECT count(*) FROM failure_predictions), "
        "(SELECT count(*) FROM machine_events), (SELECT count(*) FROM machines)",
    )
    readings, predictions, events, machines = counts.stdout.strip().split("|")
    machine = (
        compose(
            "exec",
            "-T",
            "postgres",
            "psql",
            "-U",
            user,
            "-d",
            db,
            "-At",
            "-c",
            "SELECT machine_id FROM sensor_readings GROUP BY machine_id "
            "ORDER BY count(*) DESC LIMIT 1",
        ).stdout.strip()
        or "1"
    )
    return {
        "rows": {
            "sensor_readings": int(readings),
            "failure_predictions": int(predictions),
            "machine_events": int(events),
            "machines": int(machines),
        },
        "queries": {
            "latest 200 readings of the busiest machine (chart series)": explain(
                f"SELECT * FROM sensor_readings WHERE machine_id = {machine} "  # noqa: S608
                "ORDER BY recorded_at DESC LIMIT 200"
            ),
            "events page, newest first": explain(
                "SELECT * FROM machine_events ORDER BY created_at DESC LIMIT 20"
            ),
            "failure predictions of one machine, newest first": explain(
                f"SELECT * FROM failure_predictions WHERE machine_id = {machine} "  # noqa: S608
                "ORDER BY created_at DESC LIMIT 20"
            ),
            "open tickets of one machine": explain(
                f"SELECT * FROM maintenance_tickets WHERE machine_id = {machine} "  # noqa: S608
                "AND status IN ('open','in_progress','on_hold')"
            ),
        },
    }


def containers() -> list[dict[str, str]]:
    out = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.MemUsage}}|{{.CPUPerc}}"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    rows = []
    for line in out.splitlines():
        name, memory, cpu = line.split("|")
        if name.startswith("predictive-maintenance-"):
            rows.append(
                {
                    "container": name.removeprefix("predictive-maintenance-"),
                    "memory": memory,
                    "cpu": cpu,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "benchmark.json")
    args = parser.parse_args()
    with httpx.Client(timeout=120) as http:
        login = http.post(
            f"{API}/auth/login",
            data={"username": env("PDM_SIM_EMAIL"), "password": env("PDM_SIM_PASSWORD")},
        )
        login.raise_for_status()
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        report: dict[str, Any] = {
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "conditions": {
                "host": f"{platform.system()} {platform.release()}, {os.cpu_count()} logical CPUs",
                "runtime": "Docker Desktop (WSL 2); backend limited to 4 GB, single process",
                "client": "this script on the same host, sequential requests over loopback",
            },
            "api_latency": api_latency(http, headers, args.requests),
        }
    report["ingestion"] = ingestion(f"BENCH-{uuid.uuid4().hex[:4].upper()}", 3, 300)
    report["database"] = database()
    report["containers"] = containers()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
