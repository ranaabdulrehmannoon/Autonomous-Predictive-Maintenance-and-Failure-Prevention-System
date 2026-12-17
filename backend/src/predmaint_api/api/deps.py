"""FastAPI dependencies: database session, current user, authorisation, services.

Route handlers receive ready-made services through these dependencies and
contain no business logic of their own.
"""

from __future__ import annotations

import hmac
from collections.abc import Callable, Iterator
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from predmaint_api.config import ApiSettings
from predmaint_api.db.enums import UserRole
from predmaint_api.db.models import User
from predmaint_api.errors import AuthenticationError, ServiceUnavailableError
from predmaint_api.ml.gateway import InferenceGateway
from predmaint_api.observability import RateLimiter
from predmaint_api.repositories.core import UserRepository
from predmaint_api.schemas.common import PageParams
from predmaint_api.security import decode_access_token
from predmaint_api.services.accounts import AccountService
from predmaint_api.services.automation import AutomationService
from predmaint_api.services.base import (
    AuditService,
    NotificationService,
    RequestContext,
    require_role,
)
from predmaint_api.services.machines import MachineService
from predmaint_api.services.maintenance import MaintenanceService
from predmaint_api.services.mlops import MlopsRunner, MlopsService
from predmaint_api.services.predictions import ModelRegistryService, PredictionService

API_PREFIX = "/api/v1"
AUTOMATION_KEY_HEADER = "X-Automation-Key"

# auto_error=False: a missing token is reported through our own error envelope.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl=f"{API_PREFIX}/auth/login", auto_error=False)


def get_settings(request: Request) -> ApiSettings:
    settings: ApiSettings = request.app.state.settings
    return settings


def get_gateway(request: Request) -> InferenceGateway:
    gateway: InferenceGateway = request.app.state.gateway
    return gateway


def get_rate_limiter(request: Request) -> RateLimiter:
    limiter: RateLimiter = request.app.state.rate_limiter
    return limiter


def get_db(request: Request) -> Iterator[Session]:
    """One session per request.

    Services commit their own use cases. Anything left uncommitted when the
    request ends, in particular after an error, is rolled back here.
    """
    session: Session = request.app.state.session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_context(request: Request) -> RequestContext:
    return RequestContext(
        request_id=getattr(request.state, "request_id", None),
        ip_address=request.client.host if request.client else None,
    )


DbSession = Annotated[Session, Depends(get_db)]
Settings = Annotated[ApiSettings, Depends(get_settings)]
Context = Annotated[RequestContext, Depends(get_context)]
Gateway = Annotated[InferenceGateway, Depends(get_gateway)]
Limiter = Annotated[RateLimiter, Depends(get_rate_limiter)]
Paging = Annotated[PageParams, Depends()]


# --- authentication and authorisation ----------------------------------------------


def get_current_user(
    token: Annotated[str | None, Depends(oauth2_scheme)], db: DbSession, settings: Settings
) -> User:
    """Resolve the bearer token to an active user.

    The user is loaded on every request, so a deactivated account or a changed
    role takes effect immediately.
    """
    if not token:
        raise AuthenticationError("Authentication is required.")
    payload = decode_access_token(token, settings)
    user = UserRepository(db).get(payload.user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("The account is inactive or no longer exists.")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def role_required(minimum: UserRole) -> Callable[[User], User]:
    def dependency(user: CurrentUser) -> User:
        require_role(user, minimum)
        return user

    return dependency


Engineer = Annotated[User, Depends(role_required(UserRole.ENGINEER))]
Admin = Annotated[User, Depends(role_required(UserRole.ADMIN))]


def require_automation_key(request: Request, settings: Settings, limiter: Limiter) -> None:
    """Admit the workflow engine: the shared key in ``X-Automation-Key``.

    Compared in constant time. Failed attempts count against the same per-address
    limit as logins, so the key cannot be guessed by brute force.
    """
    configured = settings.automation_api_key
    if configured is None:
        raise ServiceUnavailableError(
            "The automation API is not configured. Set AUTOMATION_API_KEY to enable it."
        )
    provided = request.headers.get(AUTOMATION_KEY_HEADER, "")
    if not hmac.compare_digest(provided.encode(), configured.get_secret_value().encode()):
        client = request.client.host if request.client else "unknown"
        limiter.check(f"automation-auth:{client}", limit=settings.auth_rate_limit_per_minute)
        raise AuthenticationError(f"A valid {AUTOMATION_KEY_HEADER} header is required.")


AutomationClient = Depends(require_automation_key)


# --- rate limits -------------------------------------------------------------------


def limit_auth(request: Request, limiter: Limiter, settings: Settings) -> None:
    """Throttle login and registration per client address (slows password guessing)."""
    client = request.client.host if request.client else "unknown"
    limiter.check(f"auth:{client}", limit=settings.auth_rate_limit_per_minute)


def limit_predictions(user: CurrentUser, limiter: Limiter, settings: Settings) -> None:
    """Throttle model inference per user (it is the expensive part of the API)."""
    limiter.check(f"predict:{user.id}", limit=settings.prediction_rate_limit_per_minute)


# --- services ----------------------------------------------------------------------


def account_service(db: DbSession, settings: Settings, context: Context) -> AccountService:
    return AccountService(db, settings, context)


def machine_service(db: DbSession, context: Context) -> MachineService:
    return MachineService(db, context)


def maintenance_service(db: DbSession, settings: Settings, context: Context) -> MaintenanceService:
    return MaintenanceService(db, settings, context)


def prediction_service(
    db: DbSession, settings: Settings, gateway: Gateway, context: Context
) -> PredictionService:
    return PredictionService(db, settings, gateway, context)


def registry_service(db: DbSession, gateway: Gateway) -> ModelRegistryService:
    return ModelRegistryService(db, gateway)


def notification_service(db: DbSession) -> NotificationService:
    return NotificationService(db)


def automation_service(db: DbSession, settings: Settings, context: Context) -> AutomationService:
    return AutomationService(db, settings, context)


def audit_service(db: DbSession, context: Context) -> AuditService:
    return AuditService(db, context)


def mlops_service(
    db: DbSession, settings: Settings, gateway: Gateway, context: Context
) -> MlopsService:
    return MlopsService(db, settings, gateway, context)


def get_mlops_runner(request: Request) -> MlopsRunner:
    runner: MlopsRunner = request.app.state.mlops_runner
    return runner


Accounts = Annotated[AccountService, Depends(account_service)]
Machines = Annotated[MachineService, Depends(machine_service)]
Maintenance = Annotated[MaintenanceService, Depends(maintenance_service)]
Predictions = Annotated[PredictionService, Depends(prediction_service)]
Registry = Annotated[ModelRegistryService, Depends(registry_service)]
Notifications = Annotated[NotificationService, Depends(notification_service)]
Audit = Annotated[AuditService, Depends(audit_service)]
Automation = Annotated[AutomationService, Depends(automation_service)]
Mlops = Annotated[MlopsService, Depends(mlops_service)]
MlopsRunnerDep = Annotated[MlopsRunner, Depends(get_mlops_runner)]
