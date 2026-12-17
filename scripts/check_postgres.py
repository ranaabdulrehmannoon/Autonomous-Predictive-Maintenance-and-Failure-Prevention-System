"""Connect to the development PostgreSQL instance and run a test query.

Reads the connection settings from the environment and the root ``.env`` file
(real environment variables win). Usage, from the repository root:

    uv run python scripts/check_postgres.py

Exits 0 when the query succeeds, 1 otherwise.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import psycopg
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB")


def load_postgres_config(root: Path = ROOT) -> dict[str, str]:
    """Merge ``.env`` and the process environment into psycopg connection arguments.

    Raises:
        KeyError: A required variable is not set anywhere.
    """
    values = {k: v for k, v in dotenv_values(root / ".env").items() if v is not None}
    values.update({k: v for k, v in os.environ.items() if k.startswith("POSTGRES_")})
    missing = [name for name in REQUIRED if not values.get(name)]
    if missing:
        raise KeyError(", ".join(missing))
    return {
        "host": values.get("POSTGRES_HOST", "127.0.0.1"),
        "port": values.get("POSTGRES_PORT", "5432"),
        "user": values["POSTGRES_USER"],
        "password": values["POSTGRES_PASSWORD"],
        "dbname": values["POSTGRES_DB"],
    }


def main() -> int:
    try:
        config = load_postgres_config()
    except KeyError as exc:
        print(f"Missing settings: {exc}. Copy .env.example to .env first.", file=sys.stderr)
        return 1

    target = f"{config['user']}@{config['host']}:{config['port']}/{config['dbname']}"
    try:
        with (
            psycopg.connect(**config, connect_timeout=5) as connection,  # type: ignore[arg-type]
            connection.cursor() as cursor,
        ):
            cursor.execute("SELECT current_database(), current_user, version()")
            row = cursor.fetchone()
    except psycopg.Error as exc:
        print(f"Could not query PostgreSQL at {target}: {exc}", file=sys.stderr)
        print("Is the container running?  docker compose up -d --wait", file=sys.stderr)
        return 1

    assert row is not None
    database, user, version = row
    print(f"Connected to {target}")
    print(f"  database: {database}")
    print(f"  user:     {user}")
    print(f"  server:   {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
