"""Cross-cutting API behaviour: errors, request ids, CORS, OpenAPI, logging, limits, CLI."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

from predmaint_api import cli
from predmaint_api.config import ApiSettings, DatabaseSettings
from predmaint_api.db.enums import UserRole
from predmaint_api.db.models import MachineType, ModelVersion, User
from predmaint_api.errors import RateLimitedError
from predmaint_api.main import bootstrap, create_app
from predmaint_api.ml.gateway import InferenceGateway, training_range_warnings
from predmaint_api.observability import JsonFormatter, RateLimiter, request_id_var
from predmaint_api.services.machines import DEFAULT_MACHINE_TYPES

from .conftest import API, NORMAL_SNAPSHOT, PASSWORD, make_settings

Headers = dict[str, str]


# --- error envelope ----------------------------------------------------------------


def assert_envelope(response: Any, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    error: dict[str, Any] = body["error"]
    assert set(error) == {"code", "message", "details", "request_id"}
    assert error["code"] == code
    assert error["message"]
    assert error["request_id"] == response.headers["X-Request-ID"]
    return error


def test_every_kind_of_error_uses_the_same_envelope(
    client: TestClient, as_engineer: Headers, as_viewer: Headers
) -> None:
    assert_envelope(client.get(f"{API}/machines"), 401, "not_authenticated")
    assert_envelope(client.get(f"{API}/audit-logs", headers=as_viewer), 403, "permission_denied")
    assert_envelope(client.get(f"{API}/machines/12345", headers=as_viewer), 404, "not_found")
    assert_envelope(client.get(f"{API}/no/such/route"), 404, "not_found")
    assert_envelope(
        client.delete(f"{API}/machines", headers=as_engineer), 405, "method_not_allowed"
    )
    invalid = assert_envelope(
        client.post(f"{API}/machines", json={"name": 5}, headers=as_engineer),
        422,
        "validation_error",
    )
    assert {d["field"] for d in invalid["details"]} >= {"asset_tag", "machine_type_id"}
    assert all(set(d) == {"field", "message", "type"} for d in invalid["details"])
    wrong_type = client.get(f"{API}/machines/not-a-number", headers=as_viewer)
    assert_envelope(wrong_type, 422, "validation_error")


def test_unexpected_errors_return_a_generic_500_and_are_logged(
    client: TestClient,
    as_viewer: Headers,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from predmaint_api.services.machines import MachineService

    def explode(self: object, *args: object, **kwargs: object) -> None:
        raise RuntimeError("database password is hunter2")

    monkeypatch.setattr(MachineService, "search", explode)
    with caplog.at_level(logging.ERROR):
        response = client.get(f"{API}/machines", headers=as_viewer)

    error = assert_envelope(response, 500, "internal_error")
    assert error["message"] == "An unexpected error occurred."
    assert "hunter2" not in response.text
    assert any("hunter2" in record.getMessage() or record.exc_info for record in caplog.records)


def test_database_outage_is_reported_as_503(database_url: URL, app: FastAPI) -> None:
    unreachable = make_settings(database_url.set(port=1))
    broken = create_app(unreachable, gateway=app.state.gateway, run_bootstrap=False)
    client = TestClient(broken, raise_server_exceptions=False)

    ready = client.get(f"{API}/health/ready")
    assert ready.status_code == 503
    assert ready.json()["status"] == "degraded" and ready.json()["database"] is False
    assert client.get(f"{API}/health").status_code == 200  # liveness needs no database
    login = client.post(f"{API}/auth/login", data={"username": "a@example.com", "password": "x"})
    assert_envelope(login, 503, "service_unavailable")


# --- request ids, CORS, health -----------------------------------------------------


def test_request_ids_are_generated_or_propagated(client: TestClient) -> None:
    generated = client.get(f"{API}/health").headers["X-Request-ID"]
    assert len(generated) == 32
    assert client.get(f"{API}/health").headers["X-Request-ID"] != generated

    supplied = client.get(f"{API}/health", headers={"X-Request-ID": "trace-abc-123"})
    assert supplied.headers["X-Request-ID"] == "trace-abc-123"
    oversized = client.get(f"{API}/health", headers={"X-Request-ID": "x" * 200})
    assert len(oversized.headers["X-Request-ID"]) == 32  # replaced, not echoed


def test_cors_allows_configured_origins_only(client: TestClient) -> None:
    preflight = {
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type",
    }
    allowed = client.options(
        f"{API}/machines", headers={"Origin": "http://localhost:5173", **preflight}
    )
    denied = client.options(
        f"{API}/machines", headers={"Origin": "https://evil.example", **preflight}
    )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "POST" in allowed.headers["access-control-allow-methods"]
    assert "access-control-allow-credentials" not in allowed.headers
    assert "access-control-allow-origin" not in denied.headers
    simple = client.get(f"{API}/health", headers={"Origin": "http://localhost:3000"})
    assert simple.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "X-Request-ID" in simple.headers["access-control-expose-headers"]


def test_health_endpoints(client: TestClient, models_available: bool) -> None:
    live = client.get(f"{API}/health")
    assert live.status_code == 200 and live.json()["status"] == "ok"

    ready = client.get(f"{API}/health/ready")
    body = ready.json()
    assert body["database"] is True
    assert set(body["models"]) == {
        "ai4i",
        "cmapss_fd001",
        "cmapss_fd002",
        "cmapss_fd003",
        "cmapss_fd004",
    }
    assert (ready.status_code, body["status"]) == (
        (200, "ok") if models_available else (503, "degraded")
    )


# --- OpenAPI -----------------------------------------------------------------------


def test_openapi_documents_every_endpoint(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200
    spec = client.get("/openapi.json").json()

    assert spec["info"]["title"] == "Predictive Maintenance API"
    operations = [
        (path, method, operation)
        for path, methods in spec["paths"].items()
        for method, operation in methods.items()
    ]
    assert len(operations) == len(EXPECTED_ROUTES)
    for path, method, operation in operations:
        assert path.startswith(API), path
        assert operation.get("summary"), f"{method} {path} has no summary"
        assert operation.get("tags"), f"{method} {path} has no tag"
        assert "422" in operation["responses"] or method == "get"
    assert "OAuth2PasswordBearer" in spec["components"]["securitySchemes"]
    protected = spec["paths"][f"{API}/machines"]["get"]
    assert protected["security"] == [{"OAuth2PasswordBearer": []}]
    assert "security" not in spec["paths"][f"{API}/health"]["get"]
    assert "ErrorResponse" in spec["components"]["schemas"]
    snapshot = spec["components"]["schemas"]["SnapshotReading"]
    assert set(snapshot["required"]) == set(NORMAL_SNAPSHOT)
    assert snapshot["properties"]["torque_nm"]["minimum"] == 0


EXPECTED_ROUTES = {
    ("POST", "/auth/register"), ("POST", "/auth/login"), ("GET", "/auth/me"),
    ("GET", "/users"), ("POST", "/users"), ("GET", "/users/assignable"),
    ("GET", "/users/{user_id}"), ("PATCH", "/users/{user_id}"),
    ("GET", "/machine-types"), ("POST", "/machine-types"), ("GET", "/machine-types/{type_id}"),
    ("POST", "/machines"), ("GET", "/machines"), ("GET", "/machines/{machine_id}"),
    ("PATCH", "/machines/{machine_id}"), ("POST", "/machines/{machine_id}/deactivate"),
    ("POST", "/machines/{machine_id}/activate"), ("GET", "/machines/{machine_id}/health-history"),
    ("POST", "/machines/{machine_id}/sensor-readings"),
    ("GET", "/machines/{machine_id}/sensor-readings"),
    ("POST", "/machines/{machine_id}/predictions/failure"),
    ("POST", "/machines/{machine_id}/predictions/anomaly"),
    ("POST", "/machines/{machine_id}/predictions/rul"),
    ("POST", "/machines/{machine_id}/health-assessments"),
    ("GET", "/predictions/failure"), ("GET", "/predictions/anomaly"), ("GET", "/predictions/rul"),
    ("GET", "/health-assessments/{assessment_id}"),
    ("GET", "/models"), ("POST", "/models/sync"), ("GET", "/models/{model_id}"),
    ("POST", "/maintenance/tickets"), ("GET", "/maintenance/tickets"),
    ("GET", "/maintenance/tickets/{ticket_id}"), ("PATCH", "/maintenance/tickets/{ticket_id}"),
    ("POST", "/maintenance/tickets/{ticket_id}/status"),
    ("POST", "/maintenance/tickets/{ticket_id}/assign"),
    ("POST", "/maintenance/tickets/{ticket_id}/activities"),
    ("GET", "/maintenance/tickets/{ticket_id}/activities"),
    ("GET", "/maintenance/tickets/{ticket_id}/audit-trail"),
    ("POST", "/maintenance/schedules"), ("GET", "/maintenance/schedules"),
    ("GET", "/maintenance/schedules/{schedule_id}"),
    ("PATCH", "/maintenance/schedules/{schedule_id}"),
    ("POST", "/maintenance/schedules/{schedule_id}/complete"),
    ("GET", "/notifications"), ("GET", "/notifications/unread-count"),
    ("POST", "/notifications/read-all"), ("POST", "/notifications/{notification_id}/read"),
    ("GET", "/audit-logs"), ("GET", "/health"), ("GET", "/health/ready"),
    ("GET", "/events"), ("GET", "/stream/status"),
    ("PATCH", "/auth/me"), ("POST", "/auth/me/password"),
    ("GET", "/dashboard/summary"), ("GET", "/analytics/overview"),
    ("GET", "/predictions/rul/accuracy"), ("GET", "/machines/{machine_id}/sensor-readings/series"),
    ("GET", "/automation/policy"), ("GET", "/automation/machines/{machine_id}/context"),
    ("POST", "/automation/tickets"), ("POST", "/automation/inspections"),
    ("POST", "/automation/runs"), ("POST", "/automation/reminders/claim"),
    ("POST", "/automation/reminders/confirm"), ("GET", "/automation/reports/maintenance"),
    ("POST", "/automation/maintenance-plan"), ("GET", "/automation/status"),
    ("GET", "/automation/runs"), ("GET", "/automation/outbox"),
    ("POST", "/automation/outbox/{outbox_id}/retry"),
    ("POST", "/automation/maintenance-plan/preview"),
    ("GET", "/mlops/overview"), ("GET", "/mlops/mlflow"), ("GET", "/mlops/experiments"),
    ("GET", "/mlops/tasks/{task}/lifecycle"),
    ("GET", "/mlops/tasks/{task}/evaluations/{evaluation_id}"),
    ("POST", "/mlops/tasks/{task}/evaluate"), ("POST", "/mlops/tasks/{task}/promote"),
    ("POST", "/mlops/tasks/{task}/rollback"),
    ("GET", "/mlops/drift"), ("GET", "/mlops/drift/latest"),
    ("GET", "/mlops/drift/{report_id}"), ("POST", "/mlops/drift/check"),
    ("POST", "/mlops/drift/baseline"), ("GET", "/mlops/performance"),
    ("GET", "/mlops/outcomes"), ("POST", "/mlops/outcomes"),
    ("GET", "/mlops/retraining"), ("GET", "/mlops/retraining/{run_id}"),
    ("POST", "/mlops/retraining"), ("POST", "/mlops/retraining/{run_id}/run"),
}  # fmt: skip


def test_the_published_endpoint_list_is_exactly_what_the_tests_cover(client: TestClient) -> None:
    """A new or removed endpoint must be reflected here (and so in the tests and docs)."""
    spec = client.get("/openapi.json").json()
    actual = {
        (method.upper(), path.removeprefix(API))
        for path, methods in spec["paths"].items()
        for method in methods
    }

    assert actual == EXPECTED_ROUTES


# --- unit: logging, rate limiter, gateway helpers ----------------------------------


def test_json_log_lines_carry_request_id_and_extra_fields() -> None:
    record = logging.LogRecord(
        "predmaint_api.test", logging.INFO, __file__, 1, "hello %s", ("world",), None
    )
    record.status_code = 201
    token = request_id_var.set("req-1")
    try:
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)

    assert line["message"] == "hello world"
    assert (line["level"], line["logger"], line["request_id"], line["status_code"]) == (
        "INFO", "predmaint_api.test", "req-1", 201,
    )  # fmt: skip
    assert line["timestamp"].endswith("+00:00")


def test_every_request_is_logged_with_method_path_status_and_duration(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="predmaint_api.access"):
        client.get(f"{API}/machines")

    (record,) = [r for r in caplog.records if r.name == "predmaint_api.access"]
    assert (record.method, record.path, record.status_code) == ("GET", f"{API}/machines", 401)  # type: ignore[attr-defined]
    assert record.duration_ms >= 0  # type: ignore[attr-defined]


def test_rate_limiter_window_and_keys() -> None:
    limiter = RateLimiter()
    for _ in range(3):
        limiter.check("a", limit=3, window_seconds=60)
    with pytest.raises(RateLimitedError) as excinfo:
        limiter.check("a", limit=3, window_seconds=60)
    assert 1 <= excinfo.value.retry_after_seconds <= 61
    limiter.check("b", limit=3, window_seconds=60)  # separate key, separate budget

    limiter.reset()
    limiter.check("a", limit=1, window_seconds=0.0)  # an expired window frees the slot
    limiter.check("a", limit=1, window_seconds=0.0)
    disabled = RateLimiter(enabled=False)
    for _ in range(100):
        disabled.check("a", limit=1)


def test_training_range_warnings() -> None:
    assert training_range_warnings(NORMAL_SNAPSHOT) == []
    edge = {**NORMAL_SNAPSHOT, "torque_nm": 76.6, "tool_wear_min": 0}
    assert training_range_warnings(edge) == []  # the limits themselves are in range
    (warning,) = training_range_warnings({**NORMAL_SNAPSHOT, "torque_nm": 90})
    assert warning.startswith("torque_nm = 90 is outside the range seen in training (3.8 to 76.6)")


def test_missing_models_are_reported_as_unavailable(
    database_url: URL,
    engine: Engine,
    tmp_path: Any,
    client: TestClient,
    as_engineer: Headers,
    make_machine: Any,
) -> None:
    from predmaint.config import Settings as MlSettings

    empty_registry = InferenceGateway(MlSettings(project_root=tmp_path))
    app = create_app(
        make_settings(database_url), engine=engine, gateway=empty_registry, run_bootstrap=False
    )
    machine = make_machine()
    no_models = TestClient(app, raise_server_exceptions=False)

    response = no_models.post(
        f"{API}/machines/{machine['id']}/predictions/failure",
        json=NORMAL_SNAPSHOT,
        headers=as_engineer,
    )

    error = assert_envelope(response, 503, "service_unavailable")
    assert "predmaint-train" in error["message"]
    assert no_models.get(f"{API}/health/ready").status_code == 503
    assert empty_registry.registered_models() == []


# --- configuration, bootstrap, CLI -------------------------------------------------


def test_database_url_is_built_from_postgres_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in (
        ("POSTGRES_USER", "u"), ("POSTGRES_PASSWORD", "p@ss/word"), ("POSTGRES_DB", "d"),
        ("POSTGRES_HOST", "db.internal"), ("POSTGRES_PORT", "6543"),
    ):  # fmt: skip
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("PDM_API_DATABASE_URL", raising=False)

    url = DatabaseSettings().sqlalchemy_url

    assert isinstance(url, URL)
    assert (url.drivername, url.username, url.password) == ("postgresql+psycopg", "u", "p@ss/word")
    assert (url.host, url.port, url.database) == ("db.internal", 6543, "d")
    assert "p@ss/word" not in str(url)  # the password is masked when printed

    monkeypatch.delenv("POSTGRES_PASSWORD")
    with pytest.raises(ValueError, match="POSTGRES_PASSWORD"):
        _ = DatabaseSettings().sqlalchemy_url
    monkeypatch.setenv("PDM_API_DATABASE_URL", "postgresql+psycopg://x/y")
    assert DatabaseSettings().sqlalchemy_url == "postgresql+psycopg://x/y"


def test_secrets_are_not_exposed_by_settings_repr(settings: ApiSettings) -> None:
    assert settings.jwt_secret.get_secret_value() not in repr(settings)


def test_bootstrap_is_idempotent(app: FastAPI, db: Session, gateway: InferenceGateway) -> None:
    before = (
        db.scalars(select(MachineType.code).order_by(MachineType.code)).all(),
        db.scalars(select(ModelVersion.version).order_by(ModelVersion.task)).all(),
    )

    bootstrap(app.state.session_factory, gateway)
    bootstrap(app.state.session_factory, gateway)

    db.expire_all()
    after = (
        db.scalars(select(MachineType.code).order_by(MachineType.code)).all(),
        db.scalars(select(ModelVersion.version).order_by(ModelVersion.task)).all(),
    )
    assert after == before
    assert list(before[0]) == sorted(d["code"] for d in DEFAULT_MACHINE_TYPES)


def test_cli_creates_an_administrator_who_can_log_in(
    client: TestClient,
    db: Session,
    settings: ApiSettings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "load_api_settings", lambda: settings)
    monkeypatch.setenv("PDM_API_ADMIN_PASSWORD", PASSWORD)

    assert cli.main(["create-admin", "--email", "Root@Example.com", "--name", "Root"]) == 0
    assert "Administrator created: root@example.com" in capsys.readouterr().out
    created = db.scalar(select(User).where(User.email == "root@example.com"))
    assert created is not None and created.role is UserRole.ADMIN
    login = client.post(
        f"{API}/auth/login", data={"username": "root@example.com", "password": PASSWORD}
    )
    assert login.status_code == 200
    token = {"Authorization": f"Bearer {login.json()['access_token']}"}
    assert client.get(f"{API}/audit-logs", headers=token).status_code == 200

    # Same email again, and a weak password, are refused with a non-zero exit code.
    assert cli.main(["create-admin", "--email", "root@example.com", "--name", "Root"]) == 1
    monkeypatch.setenv("PDM_API_ADMIN_PASSWORD", "weak")
    assert cli.main(["create-admin", "--email", "other@example.com", "--name", "Other"]) == 1
    assert "password" in capsys.readouterr().err


def test_cli_rejects_unknown_commands() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["frobnicate"])
    assert excinfo.value.code == 2


def test_env_example_documents_every_api_setting(repo_root: Any) -> None:
    example = (repo_root / ".env.example").read_text(encoding="utf-8")
    internal = {"project_root"}
    database = {
        "postgres_user",
        "postgres_password",
        "postgres_db",
        "postgres_host",
        "postgres_port",
    }
    for field, info in ApiSettings.model_fields.items():
        if field in internal:
            continue
        name = field.upper() if field in database else f"PDM_API_{field.upper()}"
        # Settings shared with other services may be documented under an alias.
        aliases = getattr(info.validation_alias, "choices", [])
        names = [name, *(alias for alias in aliases if isinstance(alias, str))]
        assert any(f"{n}=" in example for n in names), f"{name} is not documented in .env.example"
    # The template must not ship a usable signing key.
    assert "\nPDM_API_JWT_SECRET=\n" in example


def test_oversized_request_bodies_are_refused_before_processing(
    client: TestClient, as_engineer: Headers, db: Session
) -> None:
    huge = {"asset_tag": "BIG-1", "name": "x" * (3 * 1024 * 1024), "machine_type_id": 1}

    response = client.post(f"{API}/machines", json=huge, headers=as_engineer)

    error = assert_envelope(response, 413, "payload_too_large")
    assert "2097152" in error["message"]
    # A large but permitted request (1,000 engine cycles) is well under the limit.
    assert len(json.dumps({"cycles": [{"cycle": 1, "sensors": {}}] * 1000})) < 2 * 1024 * 1024
