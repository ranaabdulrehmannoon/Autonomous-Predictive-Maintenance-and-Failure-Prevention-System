"""Create or complete `.env` for the Docker Compose stack.

    uv run python scripts/init_env.py            # or: python scripts/init_env.py

* Copies `.env.example` to `.env` if there is no `.env` yet.
* Fills every *empty* secret below with a new random value (Python's
  `secrets` module). Values that are already set are never changed: a changed
  database or n8n encryption key would lock you out of existing data.
* Prints which keys it set, never the values.

Standard library only; works the same in Windows PowerShell and POSIX shells.
"""

from __future__ import annotations

import re
import secrets
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env"
EXAMPLE = ROOT / ".env.example"

GENERATED: dict[str, Callable[[], str]] = {
    "PDM_API_JWT_SECRET": lambda: secrets.token_urlsafe(48),
    "AUTOMATION_API_KEY": lambda: secrets.token_urlsafe(48),
    "AUTOMATION_WEBHOOK_SECRET": lambda: secrets.token_urlsafe(48),
    "N8N_ENCRYPTION_KEY": lambda: secrets.token_urlsafe(32),
    "N8N_OWNER_PASSWORD": lambda: secrets.token_urlsafe(18),
    "GRAFANA_ADMIN_PASSWORD": lambda: secrets.token_urlsafe(18),
}
DEFAULTS = {
    "N8N_OWNER_EMAIL": "admin@example.com",
}


def main() -> int:
    if not ENV.exists():
        if not EXAMPLE.exists():
            print("error: .env.example is missing", file=sys.stderr)
            return 1
        shutil.copyfile(EXAMPLE, ENV)
        print("created .env from .env.example")
    text = ENV.read_text(encoding="utf-8")
    changed: list[str] = []
    values: dict[str, Callable[[], str]] = dict(GENERATED)
    for key, default in DEFAULTS.items():
        values[key] = lambda default=default: default  # type: ignore[misc]
    for key, make in values.items():
        pattern = re.compile(rf"^{key}=(.*)$", re.MULTILINE)
        match = pattern.search(text)
        if match and match.group(1).strip():
            continue  # already set: never overwrite
        line = f"{key}={make()}"
        text = pattern.sub(line, text, count=1) if match else text.rstrip("\n") + f"\n{line}\n"
        changed.append(key)
    if "change-me" in (re.search(r"^POSTGRES_PASSWORD=(.*)$", text, re.MULTILINE) or [""])[0]:
        print(
            "note: POSTGRES_PASSWORD still has the example value. Change it before the first "
            "start (it cannot simply be changed later: the database volume keeps the old one)."
        )
    ENV.write_text(text, encoding="utf-8")
    print("set: " + (", ".join(changed) if changed else "nothing (all secrets already set)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
