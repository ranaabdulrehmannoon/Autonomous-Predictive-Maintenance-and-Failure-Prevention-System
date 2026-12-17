"""Registration, login, tokens, role-based authorisation and user administration."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

from predmaint_api import security
from predmaint_api.config import ApiSettings
from predmaint_api.db.enums import UserRole
from predmaint_api.db.models import AuditLog, User
from predmaint_api.main import create_app
from predmaint_api.security import create_access_token, decode_access_token

from .conftest import API, JWT_SECRET, PASSWORD, UserFactory, auth_header, make_settings

REGISTRATION = {"email": "New.User@Example.com", "full_name": "New User", "password": PASSWORD}


def login(client: TestClient, email: str, password: str = PASSWORD) -> Any:
    return client.post(f"{API}/auth/login", data={"username": email, "password": password})


# --- registration ------------------------------------------------------------------


def test_register_creates_a_viewer_and_never_returns_the_password(
    client: TestClient, db: Session
) -> None:
    response = client.post(f"{API}/auth/register", json=REGISTRATION)

    assert response.status_code == 201
    body = response.json()
    assert body["email"] == "new.user@example.com"  # normalised to lower case
    assert body["role"] == "viewer"
    assert body["is_active"] is True
    assert "password" not in body and "hashed_password" not in body
    stored = db.scalar(select(User).where(User.email == "new.user@example.com"))
    assert stored is not None
    assert stored.hashed_password.startswith("$argon2id$")
    assert PASSWORD not in stored.hashed_password
    assert stored.created_at.tzinfo is not None


def test_registration_cannot_grant_a_role(client: TestClient) -> None:
    response = client.post(f"{API}/auth/register", json={**REGISTRATION, "role": "admin"})

    assert response.status_code == 422  # unknown field rejected, not silently ignored


def test_duplicate_email_is_a_conflict_regardless_of_case(client: TestClient) -> None:
    assert client.post(f"{API}/auth/register", json=REGISTRATION).status_code == 201

    again = client.post(
        f"{API}/auth/register", json={**REGISTRATION, "email": "NEW.USER@example.com"}
    )

    assert again.status_code == 409
    assert again.json()["error"]["code"] == "conflict"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("password", "short1!"),
        ("password", "aaaaaaaaaaaa"),
        ("password", "123456789012"),
        ("email", "not-an-email"),
        ("full_name", ""),
    ],
)
def test_invalid_registration_is_rejected(client: TestClient, field: str, value: str) -> None:
    response = client.post(f"{API}/auth/register", json={**REGISTRATION, field: value})

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert any(detail["field"] == field for detail in error["details"])


def test_registration_can_be_disabled(database_url: URL, engine: Any, app: FastAPI) -> None:
    closed = create_app(
        make_settings(database_url, allow_registration=False),
        engine=engine,
        gateway=app.state.gateway,
        run_bootstrap=False,
    )

    response = TestClient(closed).post(f"{API}/auth/register", json=REGISTRATION)

    assert response.status_code == 403
    assert "disabled" in response.json()["error"]["message"]


# --- login -------------------------------------------------------------------------


def test_login_returns_a_working_bearer_token(
    client: TestClient, engineer: User, db: Session
) -> None:
    response = login(client, "Engineer@Example.com")  # email is case-insensitive

    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 30 * 60
    assert body["user"]["email"] == engineer.email
    me = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.status_code == 200
    assert me.json()["role"] == "engineer"
    db.expire_all()
    assert db.get(User, engineer.id).last_login_at is not None  # type: ignore[union-attr]
    assert db.scalar(select(AuditLog).where(AuditLog.action == "user.login")) is not None


def test_wrong_password_and_unknown_email_are_indistinguishable(
    client: TestClient, engineer: User
) -> None:
    wrong = login(client, engineer.email, "not-the-password-1")
    unknown = login(client, "nobody@example.com")

    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["error"]["message"] == unknown.json()["error"]["message"]
    assert wrong.headers["WWW-Authenticate"] == "Bearer"


def test_deactivated_account_cannot_log_in(client: TestClient, make_user: UserFactory) -> None:
    user = make_user(UserRole.ENGINEER, is_active=False)

    assert login(client, user.email).status_code == 401


def test_login_attempts_are_rate_limited(database_url: URL, engine: Any, app: FastAPI) -> None:
    limited = create_app(
        make_settings(database_url, auth_rate_limit_per_minute=3),
        engine=engine,
        gateway=app.state.gateway,
        run_bootstrap=False,
    )
    client = TestClient(limited)

    statuses = [login(client, "nobody@example.com").status_code for _ in range(4)]
    blocked = login(client, "nobody@example.com")

    assert statuses == [401, 401, 401, 429]
    assert blocked.json()["error"]["code"] == "rate_limited"
    assert int(blocked.headers["Retry-After"]) >= 1


# --- tokens ------------------------------------------------------------------------


def test_requests_without_a_token_are_rejected(client: TestClient) -> None:
    for path in ("/auth/me", "/machines", "/maintenance/tickets", "/models", "/notifications"):
        response = client.get(f"{API}{path}")
        assert response.status_code == 401, path
        assert response.json()["error"]["code"] == "not_authenticated"


def forged(claims: dict[str, Any], secret: str = JWT_SECRET, algorithm: str = "HS256") -> str:
    now = datetime.now(UTC)
    payload = {"type": "access", "iat": now, "exp": now + timedelta(minutes=5), **claims}
    return jwt.encode(payload, secret, algorithm=algorithm)


def test_invalid_tokens_are_rejected(client: TestClient, engineer: User) -> None:
    sub = str(engineer.id)
    expired = forged({"sub": sub, "exp": datetime.now(UTC) - timedelta(seconds=1)})
    tokens = {
        "garbage": "not.a.jwt",
        "wrong secret": forged({"sub": sub}, secret="another-secret-" + "y" * 32),
        "expired": expired,
        "wrong type": forged({"sub": sub, "type": "refresh"}),
        "no subject": forged({}),
        "unsigned": jwt.encode({"sub": sub, "type": "access"}, "", algorithm="none"),
        "unknown user": forged({"sub": "999999"}),
    }
    for label, token in tokens.items():
        response = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 401, label


def test_token_round_trip_and_expiry(settings: ApiSettings) -> None:
    token, lifetime = create_access_token(42, settings)
    payload = decode_access_token(token, settings)

    assert payload.user_id == 42
    assert lifetime == settings.access_token_expire_minutes * 60
    assert payload.expires_at > datetime.now(UTC)
    assert len(payload.token_id) == 32


def test_password_hashing() -> None:
    hashed = security.hash_password(PASSWORD)

    assert hashed != security.hash_password(PASSWORD)  # salted
    assert security.verify_password(PASSWORD, hashed)
    assert not security.verify_password("wrong-password-1", hashed)
    assert not security.verify_password(PASSWORD, None)
    assert not security.verify_password(PASSWORD, "not-a-hash")


def test_a_short_jwt_secret_is_refused(database_url: URL) -> None:
    with pytest.raises(ValueError, match="at least 32 characters"):
        make_settings(database_url, jwt_secret="too-short")


# --- authorisation -----------------------------------------------------------------


def test_deactivating_a_user_revokes_existing_tokens(
    client: TestClient, engineer: User, as_engineer: dict[str, str], as_admin: dict[str, str]
) -> None:
    assert client.get(f"{API}/auth/me", headers=as_engineer).status_code == 200

    client.patch(f"{API}/users/{engineer.id}", json={"is_active": False}, headers=as_admin)

    assert client.get(f"{API}/auth/me", headers=as_engineer).status_code == 401


def test_role_changes_apply_to_existing_tokens(
    client: TestClient, viewer: User, as_viewer: dict[str, str], as_admin: dict[str, str]
) -> None:
    assert client.get(f"{API}/users/assignable", headers=as_viewer).status_code == 403

    client.patch(f"{API}/users/{viewer.id}", json={"role": "engineer"}, headers=as_admin)

    assert client.get(f"{API}/users/assignable", headers=as_viewer).status_code == 200


VIEWER_FORBIDDEN: list[tuple[str, str, Any]] = [
    ("post", "/machines", {"asset_tag": "X-1", "name": "x", "machine_type_id": 1}),
    ("patch", "/machines/1", {"name": "x"}),
    ("post", "/machines/1/deactivate", None),
    ("post", "/machines/1/sensor-readings", {"snapshots": []}),
    ("post", "/machines/1/predictions/failure", {}),
    ("post", "/machines/1/predictions/anomaly", {}),
    ("post", "/machines/1/predictions/rul", {}),
    ("post", "/machines/1/health-assessments", {}),
    ("post", "/maintenance/tickets", {"machine_id": 1, "title": "abc"}),
    ("patch", "/maintenance/tickets/1", {"title": "abc"}),
    ("post", "/maintenance/tickets/1/status", {"status": "resolved"}),
    ("post", "/maintenance/tickets/1/assign", {"assigned_to_id": 1}),
    ("post", "/maintenance/tickets/1/activities", {"description": "x"}),
    ("get", "/maintenance/tickets/1/audit-trail", None),
    ("post", "/maintenance/schedules", {}),
    ("post", "/maintenance/schedules/1/complete", {}),
    ("post", "/machine-types", {}),
    ("post", "/models/sync", None),
    ("get", "/users", None),
    ("get", "/users/1", None),
    ("post", "/users", {}),
    ("patch", "/users/1", {}),
    ("get", "/audit-logs", None),
]

ENGINEER_FORBIDDEN: list[tuple[str, str, Any]] = [
    ("post", "/machines/1/deactivate", None),
    ("post", "/machines/1/activate", None),
    ("post", "/machine-types", {}),
    ("post", "/models/sync", None),
    ("get", "/users", None),
    ("post", "/users", {}),
    ("patch", "/users/1", {}),
    ("get", "/audit-logs", None),
]


@pytest.mark.parametrize(("method", "path", "body"), VIEWER_FORBIDDEN)
def test_viewers_cannot_change_anything(
    client: TestClient, as_viewer: dict[str, str], method: str, path: str, body: Any
) -> None:
    response = client.request(method, f"{API}{path}", json=body, headers=as_viewer)

    assert response.status_code == 403, response.text
    assert response.json()["error"]["code"] == "permission_denied"


@pytest.mark.parametrize(("method", "path", "body"), ENGINEER_FORBIDDEN)
def test_engineers_cannot_use_admin_endpoints(
    client: TestClient, as_engineer: dict[str, str], method: str, path: str, body: Any
) -> None:
    response = client.request(method, f"{API}{path}", json=body, headers=as_engineer)

    assert response.status_code == 403, response.text


def test_viewers_can_read(client: TestClient, as_viewer: dict[str, str]) -> None:
    for path in (
        "/machines",
        "/machine-types",
        "/maintenance/tickets",
        "/maintenance/schedules",
        "/models",
        "/predictions/failure",
        "/predictions/anomaly",
        "/predictions/rul",
        "/notifications",
    ):
        assert client.get(f"{API}{path}", headers=as_viewer).status_code == 200, path


# --- user administration -----------------------------------------------------------


def test_admin_creates_lists_and_updates_users(
    client: TestClient, as_admin: dict[str, str], engineer: User, viewer: User
) -> None:
    created = client.post(
        f"{API}/users",
        json={
            "email": "tech@example.com",
            "full_name": "Tess Tech",
            "password": PASSWORD,
            "role": "engineer",
        },
        headers=as_admin,
    )
    assert created.status_code == 201
    assert created.json()["role"] == "engineer"

    engineers = client.get(f"{API}/users?role=engineer&sort=email", headers=as_admin).json()
    assert [u["email"] for u in engineers["items"]] == ["engineer@example.com", "tech@example.com"]
    found = client.get(f"{API}/users?search=TESS", headers=as_admin).json()
    assert found["total"] == 1
    everyone = client.get(f"{API}/users?page_size=2&sort=-email", headers=as_admin).json()
    assert (everyone["total"], everyone["pages"], len(everyone["items"])) == (4, 2, 2)
    assert everyone["items"][0]["email"] == "viewer@example.com"

    updated = client.patch(
        f"{API}/users/{viewer.id}",
        json={"full_name": "Victor V", "role": "engineer"},
        headers=as_admin,
    )
    assert updated.status_code == 200
    assert (updated.json()["full_name"], updated.json()["role"]) == ("Victor V", "engineer")
    assert client.get(f"{API}/users/{viewer.id}", headers=as_admin).json()["role"] == "engineer"
    assert client.get(f"{API}/users/9999", headers=as_admin).status_code == 404

    audit = client.get(f"{API}/audit-logs?entity_type=user&action=user.updated", headers=as_admin)
    (entry,) = audit.json()["items"]
    assert entry["changes"]["role"] == {"from": "viewer", "to": "engineer"}
    assert entry["actor"]["email"] == "admin@example.com"


def test_the_last_admin_cannot_be_removed(
    client: TestClient,
    admin: User,
    as_admin: dict[str, str],
    make_user: UserFactory,
    settings: ApiSettings,
) -> None:
    own = client.patch(f"{API}/users/{admin.id}", json={"role": "viewer"}, headers=as_admin)
    assert own.status_code == 409
    assert "your own" in own.json()["error"]["message"]

    second = make_user(UserRole.ADMIN)
    demote = client.patch(f"{API}/users/{second.id}", json={"role": "engineer"}, headers=as_admin)
    assert demote.status_code == 200  # another admin remains

    # Now `admin` is the only one left: nobody else can deactivate them either.
    third = make_user(UserRole.ADMIN)
    client.patch(f"{API}/users/{third.id}", json={"is_active": False}, headers=as_admin)
    blocked = client.patch(
        f"{API}/users/{admin.id}", json={"is_active": False}, headers=auth_header(admin, settings)
    )
    assert blocked.status_code == 409


def test_assignable_users_are_active_engineers_and_admins(
    client: TestClient,
    as_engineer: dict[str, str],
    admin: User,
    viewer: User,
    make_user: UserFactory,
) -> None:
    make_user(UserRole.ENGINEER, is_active=False)

    users = client.get(f"{API}/users/assignable", headers=as_engineer).json()

    assert sorted(u["email"] for u in users) == ["admin@example.com", "engineer@example.com"]
    assert set(users[0]) == {"id", "full_name", "email", "role"}
