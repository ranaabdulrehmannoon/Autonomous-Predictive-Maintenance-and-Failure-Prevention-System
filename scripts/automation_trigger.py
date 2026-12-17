"""Send signed requests to the n8n automation webhooks.

    uv run python scripts/automation_trigger.py run reminders
    uv run python scripts/automation_trigger.py run daily-summary
    uv run python scripts/automation_trigger.py run weekly-report
    uv run python scripts/automation_trigger.py run maintenance-plan
    uv run python scripts/automation_trigger.py redeliver <outbox id>   # resend a stored event

Requests are signed with AUTOMATION_WEBHOOK_SECRET from the environment or the
repository ``.env``, exactly like the API signs event deliveries. The n8n base
URL defaults to http://127.0.0.1:5678 (override with N8N_BASE_URL).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import httpx
from sqlalchemy import select

from predmaint.config import find_project_root
from predmaint_api.config import load_database_settings
from predmaint_api.db.models import AutomationOutbox
from predmaint_api.db.session import build_engine, build_session_factory
from predmaint_api.services.automation import (
    DELIVERY_HEADER,
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    delivery_payload,
    sign_payload,
)

RUN_TARGETS = ("reminders", "daily-summary", "weekly-report", "maintenance-plan")


def read_env(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    env_file = find_project_root() / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name and value.strip():
                return value.strip()
    return None


def send(path: str, body: bytes, *, secret: str, delivery: str | None = None) -> httpx.Response:
    base = (os.environ.get("N8N_BASE_URL") or "http://127.0.0.1:5678").rstrip("/")
    timestamp = int(time.time())
    headers = {
        "Content-Type": "application/json",
        TIMESTAMP_HEADER: str(timestamp),
        SIGNATURE_HEADER: sign_payload(secret, timestamp, body),
    }
    if delivery:
        headers[DELIVERY_HEADER] = delivery
    return httpx.post(f"{base}/webhook/{path}", content=body, headers=headers, timeout=120)


def stored_event_body(outbox_id: int) -> bytes:
    settings = load_database_settings()
    engine = build_engine(settings)  # type: ignore[arg-type]
    try:
        with build_session_factory(engine)() as session:
            row = session.scalars(
                select(AutomationOutbox).where(AutomationOutbox.id == outbox_id)
            ).first()
            if row is None:
                raise SystemExit(f"No outbox entry {outbox_id}.")
            payload: dict[str, Any] = delivery_payload(row)
    finally:
        engine.dispose()
    return json.dumps(payload, separators=(",", ":"), sort_keys=True, default=str).encode()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a scheduled workflow now")
    run.add_argument("target", choices=RUN_TARGETS)
    redeliver = sub.add_parser("redeliver", help="resend a stored machine event")
    redeliver.add_argument("outbox_id", type=int)
    args = parser.parse_args()

    secret = read_env("AUTOMATION_WEBHOOK_SECRET")
    if not secret:
        print("AUTOMATION_WEBHOOK_SECRET is not set (environment or .env).", file=sys.stderr)
        return 2
    if args.command == "run":
        response = send(f"predmaint/run/{args.target}", b"{}", secret=secret)
    else:
        response = send(
            "predmaint/machine-event",
            stored_event_body(args.outbox_id),
            secret=secret,
            delivery=str(args.outbox_id),
        )
    print(f"HTTP {response.status_code}")
    print(response.text)
    return 0 if response.is_success else 1


if __name__ == "__main__":
    raise SystemExit(main())
