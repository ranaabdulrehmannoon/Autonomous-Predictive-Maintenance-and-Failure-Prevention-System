"""Fixtures for the API tests.

The tests run against a real PostgreSQL database (``<POSTGRES_DB>_test``)
whose schema is created by the actual Alembic migrations, and against the
real trained models in the model registry. Nothing is mocked by default:
requests go through the full application stack, and services commit for real.

Isolation: every test starts from empty tables (reference data such as the
default machine types and the model registry mirror is created once per
session and kept).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from alembic import command
from argon2 import PasswordHasher
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from predmaint.config import Settings as MlSettings
from predmaint.config import load_settings as load_ml_settings
from predmaint_api import security
from predmaint_api.cli import alembic_config
from predmaint_api.config import ApiSettings, load_database_settings
from predmaint_api.db.enums import UserRole
from predmaint_api.db.models import Base, User
from predmaint_api.main import bootstrap, create_app
from predmaint_api.ml.gateway import InferenceGateway
from predmaint_api.security import create_access_token
from predmaint_api.services.machines import DEFAULT_MACHINE_TYPES
from tests.conftest import require

API = "/api/v1"
PASSWORD = "correct-horse-battery-9"
JWT_SECRET = "test-secret-" + "x" * 40
KEPT_TABLES = {"machine_types", "model_versions"}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if "tests/backend" in item.path.as_posix():
            item.add_marker(pytest.mark.postgres)


@pytest.fixture(scope="session", autouse=True)
def _fast_password_hashing() -> Iterator[None]:
    """Argon2 is deliberately slow; use minimal cost so the suite stays fast.

    The algorithm and code path are unchanged, only the work factor.
    """
    original = security._hasher
    security._hasher = PasswordHasher(time_cost=1, memory_cost=64, parallelism=1)
    security._DUMMY_HASH = security._hasher.hash("placeholder")
    yield
    security._hasher = original


@pytest.fixture(scope="session")
def database_url(repo_root: Path, pytestconfig: pytest.Config) -> Iterator[URL]:
    """A fresh test database, migrated to head with the real migrations."""
    settings = load_database_settings(repo_root)
    try:
        base_url = settings.sqlalchemy_url
        assert isinstance(base_url, URL)
        admin = psycopg.connect(
            base_url.set(drivername="postgresql").render_as_string(hide_password=False),
            autocommit=True,
            connect_timeout=5,
        )
    except (ValueError, psycopg.OperationalError) as exc:
        require(False, f"PostgreSQL is not reachable: {exc}".strip(), pytestconfig)
        raise
    name = f"{base_url.database}_test"
    with admin:
        admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.execute(f'CREATE DATABASE "{name}"')
    url = base_url.set(database=name)
    config = alembic_config(url.render_as_string(hide_password=False))
    config.attributes["configure_logging"] = False
    command.upgrade(config, "head")
    yield url
    with psycopg.connect(
        base_url.set(drivername="postgresql").render_as_string(hide_password=False), autocommit=True
    ) as admin:
        admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture(scope="session")
def engine(database_url: URL) -> Iterator[Engine]:
    engine = create_engine(
        database_url, pool_pre_ping=True, connect_args={"options": "-c timezone=utc"}
    )
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)


@pytest.fixture(scope="session")
def ml_settings(repo_root: Path) -> MlSettings:
    return load_ml_settings(repo_root)


@pytest.fixture(scope="session")
def models_available(ml_settings: MlSettings) -> bool:
    return all(InferenceGateway(ml_settings).availability().values())


@pytest.fixture
def needs_models(models_available: bool, pytestconfig: pytest.Config) -> None:
    require(models_available, "trained models are not in ml/artifacts/registry", pytestconfig)


def make_settings(database_url: URL, **overrides: Any) -> ApiSettings:
    options: dict[str, Any] = {
        "environment": "test",
        "database_url": database_url.render_as_string(hide_password=False),
        "jwt_secret": JWT_SECRET,
        "log_level": "WARNING",
        "log_json": False,
        "auth_rate_limit_per_minute": 1000,
        "prediction_rate_limit_per_minute": 1000,
    }
    options.update(overrides)
    return ApiSettings(**options)


@pytest.fixture(scope="session")
def settings(database_url: URL) -> ApiSettings:
    return make_settings(database_url)


@pytest.fixture(scope="session")
def gateway(ml_settings: MlSettings) -> InferenceGateway:
    return InferenceGateway(ml_settings)


@pytest.fixture(scope="session")
def app(
    settings: ApiSettings,
    engine: Engine,
    gateway: InferenceGateway,
    session_factory: sessionmaker[Session],
) -> FastAPI:
    application = create_app(settings, engine=engine, gateway=gateway, run_bootstrap=False)
    bootstrap(session_factory, gateway)  # reference data, once
    return application


@pytest.fixture(autouse=True)
def _clean_database(request: pytest.FixtureRequest) -> Iterator[None]:
    """Empty every table before each test that uses the database."""
    if "app" not in request.fixturenames and "db" not in request.fixturenames:
        yield
        return
    engine: Engine = request.getfixturevalue("engine")
    application: FastAPI = request.getfixturevalue("app")
    tables = ", ".join(
        f'"{table.name}"' for table in Base.metadata.sorted_tables if table.name not in KEPT_TABLES
    )
    defaults = ", ".join(f"'{d['code']}'" for d in DEFAULT_MACHINE_TYPES)
    with engine.begin() as connection:
        connection.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
        # Built from constants in this repository, not from user input.
        connection.execute(
            text(f"DELETE FROM machine_types WHERE code NOT IN ({defaults})")  # noqa: S608
        )
    application.state.rate_limiter.reset()
    application.state.event_hub.reset()
    application.state.stream_stats.reset()
    yield


@pytest.fixture
def db(session_factory: sessionmaker[Session], app: FastAPI) -> Iterator[Session]:
    """A session for arranging and inspecting database state directly."""
    with session_factory() as session:
        yield session


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


UserFactory = Callable[..., User]


@pytest.fixture
def make_user(session_factory: sessionmaker[Session], app: FastAPI) -> UserFactory:
    counter = 0

    def factory(
        role: UserRole = UserRole.VIEWER,
        *,
        email: str | None = None,
        full_name: str | None = None,
        is_active: bool = True,
    ) -> User:
        nonlocal counter
        counter += 1
        with session_factory() as session:
            user = User(
                email=email or f"{role.value}{counter}@example.com",
                full_name=full_name or f"{role.value.capitalize()} {counter}",
                hashed_password=security.hash_password(PASSWORD),
                role=role,
                is_active=is_active,
            )
            session.add(user)
            session.commit()
            return user

    return factory


def auth_header(user: User, settings: ApiSettings) -> dict[str, str]:
    token, _ = create_access_token(user.id, settings)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def admin(make_user: UserFactory) -> User:
    return make_user(UserRole.ADMIN, email="admin@example.com", full_name="Ada Admin")


@pytest.fixture
def engineer(make_user: UserFactory) -> User:
    return make_user(UserRole.ENGINEER, email="engineer@example.com", full_name="Eve Engineer")


@pytest.fixture
def viewer(make_user: UserFactory) -> User:
    return make_user(UserRole.VIEWER, email="viewer@example.com", full_name="Vic Viewer")


@pytest.fixture
def as_admin(admin: User, settings: ApiSettings) -> dict[str, str]:
    return auth_header(admin, settings)


@pytest.fixture
def as_engineer(engineer: User, settings: ApiSettings) -> dict[str, str]:
    return auth_header(engineer, settings)


@pytest.fixture
def as_viewer(viewer: User, settings: ApiSettings) -> dict[str, str]:
    return auth_header(viewer, settings)


def machine_type_id(client: TestClient, headers: dict[str, str], code: str) -> int:
    response = client.get(f"{API}/machine-types", headers=headers)
    assert response.status_code == 200, response.text
    return next(int(item["id"]) for item in response.json() if item["code"] == code)


MachineFactory = Callable[..., dict[str, Any]]


@pytest.fixture
def make_machine(client: TestClient, as_engineer: dict[str, str]) -> MachineFactory:
    counter = 0

    def factory(type_code: str = "cnc_milling_machine", **fields: Any) -> dict[str, Any]:
        nonlocal counter
        counter += 1
        body = {
            "asset_tag": f"M-{counter:03d}",
            "name": f"Machine {counter}",
            "machine_type_id": machine_type_id(client, as_engineer, type_code),
            **fields,
        }
        response = client.post(f"{API}/machines", json=body, headers=as_engineer)
        assert response.status_code == 201, response.text
        created: dict[str, Any] = response.json()
        return created

    return factory


# --- sensor data -------------------------------------------------------------------

NORMAL_SNAPSHOT: dict[str, Any] = {
    "type": "M",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}
"""First row of the AI4I dataset: ordinary operation, no failure."""

RISKY_SNAPSHOT: dict[str, Any] = {
    "type": "L",
    "air_temperature_k": 302.4,
    "process_temperature_k": 310.2,
    "rotational_speed_rpm": 1290,
    "torque_nm": 66.5,
    "tool_wear_min": 222,
}
"""Slow, hot, high torque on a worn tool: every failure mechanism at once."""


@pytest.fixture(scope="session")
def engine_cycles(
    ml_settings: MlSettings, pytestconfig: pytest.Config
) -> Callable[[int, int], list[dict[str, Any]]]:
    """Real C-MAPSS FD001 cycles of training engine 1 (which fails at cycle 192)."""
    from predmaint.data import schemas
    from predmaint.data.loaders import DataLoadError, load_cmapss

    try:
        frame = load_cmapss(ml_settings.raw_dir, "FD001", "train")
    except DataLoadError as exc:
        require(False, f"C-MAPSS data is not downloaded: {exc}", pytestconfig)
        raise
    engine_one = frame[frame[schemas.CMAPSS_UNIT] == 1]

    def cycles(first: int, last: int) -> list[dict[str, Any]]:
        rows = engine_one[engine_one[schemas.CMAPSS_CYCLE].between(first, last)]
        return [
            {
                "cycle": int(row[schemas.CMAPSS_CYCLE]),
                "op_setting_1": float(row["op_setting_1"]),
                "op_setting_2": float(row["op_setting_2"]),
                "op_setting_3": float(row["op_setting_3"]),
                "sensors": {name: float(row[name]) for name in schemas.CMAPSS_SENSOR_COLUMNS},
                "source": "dataset_replay",
            }
            for _, row in rows.iterrows()
        ]

    return cycles
