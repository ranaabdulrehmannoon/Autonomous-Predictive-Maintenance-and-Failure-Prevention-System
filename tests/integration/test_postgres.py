"""The docker compose PostgreSQL service: health, connectivity, persistence.

Skipped when the database is not reachable (start it with
``docker compose up -d --wait``), or failed under ``--strict-integration``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from scripts.check_postgres import load_postgres_config

from tests.conftest import require

pytestmark = pytest.mark.postgres


@pytest.fixture(scope="module")
def connection(repo_root: Path, pytestconfig: pytest.Config) -> Iterator[psycopg.Connection]:
    try:
        config = load_postgres_config(repo_root)
    except KeyError as exc:
        require(False, f"PostgreSQL settings missing from .env: {exc}", pytestconfig)
        raise
    try:
        conn = psycopg.connect(**config, connect_timeout=5)  # type: ignore[arg-type]
    except psycopg.OperationalError as exc:
        require(False, f"PostgreSQL is not reachable: {exc}".strip(), pytestconfig)
        raise
    with conn:
        yield conn


def test_test_query_returns_expected_result(connection: psycopg.Connection) -> None:
    row = connection.execute("SELECT 1 + 1, current_database(), current_user").fetchone()

    config = load_postgres_config()
    assert row == (2, config["dbname"], config["user"])


def test_server_is_a_supported_major_version(connection: psycopg.Connection) -> None:
    assert connection.info.server_version // 10_000 >= 16


def test_database_supports_writes_and_transactions(connection: psycopg.Connection) -> None:
    with connection.transaction(force_rollback=True):
        connection.execute(
            "CREATE TABLE phase1_smoke (id int PRIMARY KEY, reading double precision)"
        )
        connection.execute("INSERT INTO phase1_smoke VALUES (1, 298.1), (2, 308.6)")
        total = connection.execute("SELECT count(*), sum(reading) FROM phase1_smoke").fetchone()
        assert total is not None
        assert total[0] == 2
        assert total[1] == pytest.approx(606.7)

    remaining = connection.execute("SELECT to_regclass('public.phase1_smoke')").fetchone()
    assert remaining == (None,)  # rolled back: the smoke test leaves nothing behind


def test_wrong_password_is_rejected(repo_root: Path, connection: psycopg.Connection) -> None:
    config = load_postgres_config(repo_root) | {"password": "definitely-not-the-password"}

    with pytest.raises(psycopg.OperationalError):
        psycopg.connect(**config, connect_timeout=5)  # type: ignore[arg-type]


def test_compose_service_reports_healthy(
    repo_root: Path, connection: psycopg.Connection, pytestconfig: pytest.Config
) -> None:
    docker = shutil.which("docker")
    require(docker is not None, "docker CLI is not available", pytestconfig)
    assert docker is not None
    completed = subprocess.run(
        [docker, "compose", "ps", "--format", "json", "postgres"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    services = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]

    assert len(services) == 1
    assert services[0]["State"] == "running"
    assert services[0]["Health"] == "healthy"
    # Published on loopback only.
    assert all(
        publisher["URL"] in ("127.0.0.1", "::1")
        for publisher in services[0]["Publishers"]
        if publisher["PublishedPort"]
    )
