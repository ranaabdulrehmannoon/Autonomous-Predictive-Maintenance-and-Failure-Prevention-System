"""Start the MLflow server with PostgreSQL as its backend store.

1. Wait for PostgreSQL and create the MLflow database if it does not exist
   (it lives in the same server as the application database, but is a
   separate database, so MLflow's own schema migrations never touch the
   application's tables).
2. Hand over to ``mlflow server``. The backend URI, which contains the
   password, is passed through the environment rather than the command line.
"""

from __future__ import annotations

import os
import sys
import time
from urllib.parse import quote

import psycopg2
from psycopg2 import sql


def require(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        sys.exit(f"{name} must be set")
    return value


def main() -> None:
    host = os.environ.get("MLFLOW_DB_HOST", "postgres")
    port = os.environ.get("MLFLOW_DB_PORT", "5432")
    user = require("MLFLOW_DB_USER")
    password = require("MLFLOW_DB_PASSWORD")
    admin_db = require("MLFLOW_DB_ADMIN_DATABASE")
    database = os.environ.get("MLFLOW_DB_NAME", "mlflow")

    deadline = time.monotonic() + 120
    while True:
        try:
            connection = psycopg2.connect(
                host=host, port=port, user=user, password=password, dbname=admin_db
            )
            break
        except psycopg2.OperationalError as exc:
            if time.monotonic() > deadline:
                sys.exit(f"PostgreSQL is not reachable at {host}:{port}: {exc}")
            time.sleep(2)
    connection.autocommit = True
    with connection.cursor() as cursor:
        cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (database,))
        if cursor.fetchone() is None:
            cursor.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
            print(f"created database {database!r}", flush=True)
    connection.close()

    os.environ["MLFLOW_BACKEND_STORE_URI"] = (
        f"postgresql+psycopg2://{quote(user, safe='')}:{quote(password, safe='')}"
        f"@{host}:{port}/{quote(database, safe='')}"
    )
    for name in ("MLFLOW_DB_PASSWORD", "MLFLOW_DB_USER"):
        os.environ.pop(name, None)

    arguments = [
        "mlflow",
        "server",
        "--host",
        "0.0.0.0",  # noqa: S104 - inside the container; published on loopback by compose
        "--port",
        "5000",
        "--serve-artifacts",
        "--artifacts-destination",
        os.environ.get("MLFLOW_ARTIFACTS_DESTINATION", "/mlflow/artifacts"),
        "--workers",
        os.environ.get("MLFLOW_WORKERS", "2"),
    ]
    os.execvp("mlflow", arguments)  # noqa: S606, S607


if __name__ == "__main__":
    main()
