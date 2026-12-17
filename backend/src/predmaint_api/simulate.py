"""Streams simulated machines to the API over WebSockets.

This is a *client* of the API: it logs in, registers the simulated machines if
they do not exist yet, and then sends each machine's readings over its own
WebSocket connection at a configurable interval. Everything it sends is
labelled ``simulated`` (or ``dataset_replay`` for engines).

Delivery is at-least-once with resend detection: a reading is sent again after
a reconnect until it is acknowledged, and the server recognises a resend by the
stream id and sequence number, so nothing is stored twice.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import uuid4

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from predmaint.simulation import EngineReplay, ScenarioRunner

logger = logging.getLogger(__name__)

API_PREFIX = "/api/v1"
CNC_TYPE = "cnc_milling_machine"


class StreamSource(Protocol):
    """Anything that yields ingestion messages for one machine."""

    machine_id: str

    def next_message(self) -> dict[str, Any] | None:
        """The next message, or ``None`` when the source is exhausted."""


class SimulatedMachineSource:
    """A simulated CNC machine following a scenario."""

    type_code = CNC_TYPE

    def __init__(self, runner: ScenarioRunner, steps: int | None = None) -> None:
        self.runner = runner
        self.machine_id = runner.config.machine_id
        self.steps = runner.scenario.total_steps if steps is None else steps
        self.label = f"scenario {runner.scenario.name}"

    def next_message(self) -> dict[str, Any] | None:
        if self.runner.step_count >= self.steps:
            return None
        return self.runner.stream_message(self.runner.next())


class EngineReplaySource:
    """A C-MAPSS engine replayed cycle by cycle."""

    def __init__(self, replay: EngineReplay, steps: int | None = None) -> None:
        self.replay = replay
        self.machine_id = replay.machine_id
        self.type_code = f"turbofan_{replay.subset.lower()}"
        self.steps = replay.total_cycles if steps is None else min(steps, replay.total_cycles)
        self.label = f"replay {replay.subset} engine {replay.unit}"

    def next_message(self) -> dict[str, Any] | None:
        if self.replay.step_count >= self.steps:
            return None
        return self.replay.next()


@dataclass
class MachineReport:
    """What happened while streaming one machine."""

    machine_id: str
    label: str
    sent: int = 0
    acknowledged: int = 0
    duplicates: int = 0
    rejected: int = 0
    inference_runs: int = 0
    inference_errors: int = 0
    reconnects: int = 0
    events: Counter[str] = field(default_factory=Counter)
    tickets: Counter[str] = field(default_factory=Counter)
    last_risk_level: str | None = None
    errors: list[str] = field(default_factory=list)


def websocket_url(base_url: str, path: str) -> str:
    scheme, _, rest = base_url.rstrip("/").partition("://")
    return f"{'wss' if scheme == 'https' else 'ws'}://{rest}{API_PREFIX}{path}"


def login(client: httpx.Client, email: str, password: str) -> str:
    response = client.post(
        f"{API_PREFIX}/auth/login", data={"username": email, "password": password}
    )
    if response.status_code != 200:
        raise RuntimeError(f"Login failed ({response.status_code}): {_error_text(response)}")
    token: str = response.json()["access_token"]
    return token


def _error_text(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return response.text[:200]


def ensure_machines(client: httpx.Client, token: str, sources: list[Any]) -> dict[str, int]:
    """Register every simulated machine that does not exist yet; return ids by asset tag."""
    headers = {"Authorization": f"Bearer {token}"}
    types = client.get(f"{API_PREFIX}/machine-types", headers=headers)
    types.raise_for_status()
    type_ids = {item["code"]: item["id"] for item in types.json()}
    ids: dict[str, int] = {}
    for source in sources:
        tag = source.machine_id
        found = client.get(
            f"{API_PREFIX}/machines", params={"search": tag, "page_size": 100}, headers=headers
        )
        found.raise_for_status()
        existing = next((m for m in found.json()["items"] if m["asset_tag"] == tag), None)
        if existing is not None:
            ids[tag] = existing["id"]
            continue
        created = client.post(
            f"{API_PREFIX}/machines",
            json={
                "asset_tag": tag,
                "name": f"Simulated machine {tag}",
                "machine_type_id": type_ids[source.type_code],
                "location": "Simulation",
                "description": f"Not a real machine. Fed by the simulator ({source.label}).",
            },
            headers=headers,
        )
        if created.status_code != 201:
            raise RuntimeError(f"Could not register {tag}: {_error_text(created)}")
        ids[tag] = created.json()["id"]
    return ids


async def stream_source(
    source: Any,
    url: str,
    token: str,
    *,
    interval: float,
    on_reply: Callable[[MachineReport, dict[str, Any], dict[str, Any]], None] | None = None,
    max_reconnects: int = 10,
    reconnect_delay: float = 0.5,
) -> MachineReport:
    """Send every message of ``source`` over one WebSocket, reconnecting if it drops."""
    report = MachineReport(source.machine_id, source.label)
    stream_id = uuid4().hex
    pending: dict[str, Any] | None = None
    failures = 0
    while True:
        try:
            async with connect(url, additional_headers={"Authorization": f"Bearer {token}"}) as ws:
                ready = json.loads(await ws.recv())
                if ready.get("type") != "ready":
                    report.errors.append(f"server refused the connection: {ready.get('message')}")
                    return report
                failures = 0
                while True:
                    if pending is None:
                        pending = source.next_message()
                        if pending is None:
                            return report
                        pending["stream_id"] = stream_id
                    await ws.send(json.dumps(pending))
                    report.sent += 1
                    reply = json.loads(await ws.recv())
                    _record(report, reply)
                    if on_reply is not None:
                        on_reply(report, pending, reply)
                    pending = None  # acknowledged or rejected: either way, move on
                    if interval > 0:
                        await asyncio.sleep(interval)
        except (ConnectionClosed, OSError, InvalidStatus) as exc:
            failures += 1
            report.reconnects += 1
            if failures > max_reconnects:
                report.errors.append(f"gave up after {max_reconnects} reconnect attempts: {exc}")
                return report
            # `pending` is kept: it is sent again and the server ignores it if
            # it was already stored before the connection dropped.
            await asyncio.sleep(min(reconnect_delay * 2 ** (failures - 1), 10.0))


def _record(report: MachineReport, reply: dict[str, Any]) -> None:
    if reply.get("type") == "error":
        report.rejected += 1
        if len(report.errors) < 5:
            report.errors.append(
                f"seq {reply.get('seq')}: {reply.get('code')}: {reply.get('message')}"
            )
        return
    report.acknowledged += 1
    if reply.get("duplicate"):
        report.duplicates += 1
    inference = reply.get("inference")
    if inference:
        report.inference_runs += 1
        report.last_risk_level = inference.get("risk_level", report.last_risk_level)
    if reply.get("inference_error"):
        report.inference_errors += 1
    for event in reply.get("events") or []:
        report.events[event["event_type"]] += 1
    if reply.get("ticket"):
        report.tickets[reply["ticket"]["action"]] += 1


async def run_fleet(
    sources: list[Any],
    base_url: str,
    token: str,
    *,
    interval: float,
    on_reply: Callable[[MachineReport, dict[str, Any], dict[str, Any]], None] | None = None,
) -> list[MachineReport]:
    """Stream every source concurrently, one connection per machine."""
    url = websocket_url(base_url, "/ws/ingest")
    return list(
        await asyncio.gather(
            *(stream_source(s, url, token, interval=interval, on_reply=on_reply) for s in sources)
        )
    )


def describe_reply(
    report: MachineReport, message: dict[str, Any], reply: dict[str, Any]
) -> list[str]:
    """Human-readable lines for the notable things in one acknowledgement."""
    tag = report.machine_id
    seq = message.get("seq")
    state = (message.get("context") or {}).get("simulator", {}).get("state")
    where = f"{tag} #{seq}" + (f" [{state}]" if state else "")
    if reply.get("type") == "error":
        return [f"{where}  REJECTED {reply.get('code')}: {reply.get('message')}"]
    lines = []
    inference = reply.get("inference")
    if inference:
        parts = [f"risk={inference.get('risk_level')}"]
        if "failure_probability" in inference:
            parts.append(f"p(failure)={inference['failure_probability']:.3f}")
        if "anomaly_score" in inference:
            parts.append(f"anomaly={inference['anomaly_score']:.2f}")
        if "predicted_rul_cycles" in inference:
            parts.append(f"RUL={inference['predicted_rul_cycles']:.0f} cycles")
        lines.append(f"{where}  model run ({inference['reason']}): " + ", ".join(parts))
    for event in reply.get("events") or []:
        lines.append(
            f"{where}  EVENT {event['severity'].upper()} {event['event_type']}: {event['title']}"
        )
    if reply.get("ticket"):
        ticket = reply["ticket"]
        lines.append(
            f"{where}  TICKET #{ticket['ticket_id']} {ticket['action']} "
            f"(priority {ticket['priority']})"
        )
    if reply.get("inference_error"):
        lines.append(f"{where}  model run failed: {reply['inference_error']['message']}")
    return lines
