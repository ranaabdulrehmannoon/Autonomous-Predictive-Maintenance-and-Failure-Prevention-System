"""Health checks, notifications and the audit log."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Query, Response, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from predmaint_api import __version__
from predmaint_api.api.deps import (
    Admin,
    Audit,
    CurrentUser,
    DbSession,
    Gateway,
    Notifications,
    Paging,
)
from predmaint_api.schemas.common import ApiModel, Page, UtcDatetime
from predmaint_api.schemas.resources import AuditLogOut, HealthOut, NotificationOut

logger = logging.getLogger(__name__)

health_router = APIRouter(prefix="/health", tags=["Health"])
notifications_router = APIRouter(prefix="/notifications", tags=["Notifications"])
audit_router = APIRouter(prefix="/audit-logs", tags=["Audit log"])


class LivenessOut(ApiModel):
    status: str
    version: str


class UnreadCountOut(ApiModel):
    unread: int


class MarkedReadOut(ApiModel):
    marked_read: int


@health_router.get("", response_model=LivenessOut, summary="Liveness: the process is running")
def liveness() -> object:
    return LivenessOut(status="ok", version=__version__)


@health_router.get(
    "/ready",
    response_model=HealthOut,
    summary="Readiness: database reachable and models present",
    responses={503: {"model": HealthOut, "description": "A dependency is unavailable"}},
)
def readiness(db: DbSession, gateway: Gateway, response: Response) -> object:
    try:
        db.execute(text("SELECT 1"))
        database = True
    except SQLAlchemyError as exc:
        logger.error("Readiness check: database unreachable: %s", exc)
        database = False
    models = gateway.availability()
    healthy = database and all(models.values())
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthOut(
        status="ok" if healthy else "degraded",
        database=database,
        models=models,
        version=__version__,
    )


@notifications_router.get("", response_model=Page[NotificationOut], summary="My notifications")
def list_notifications(
    user: CurrentUser, notifications: Notifications, paging: Paging, unread_only: bool = False
) -> object:
    items, total = notifications.list_for(user, paging, unread_only=unread_only)
    return Page[NotificationOut].build(list(items), total, paging)


@notifications_router.get(
    "/unread-count",
    response_model=UnreadCountOut,
    summary="How many of my notifications are unread",
)
def unread_count(user: CurrentUser, notifications: Notifications) -> object:
    return UnreadCountOut(unread=notifications.unread_count(user))


@notifications_router.post(
    "/read-all", response_model=MarkedReadOut, summary="Mark all my notifications as read"
)
def mark_all_read(user: CurrentUser, notifications: Notifications) -> object:
    return MarkedReadOut(marked_read=notifications.mark_all_read(user))


@notifications_router.post(
    "/{notification_id}/read", response_model=NotificationOut, summary="Mark one as read"
)
def mark_read(notification_id: int, user: CurrentUser, notifications: Notifications) -> object:
    return notifications.mark_read(user, notification_id)


@audit_router.get("", response_model=Page[AuditLogOut], summary="Audit log (admin)")
def list_audit_logs(
    _: Admin,
    audit: Audit,
    paging: Paging,
    entity_type: Annotated[str | None, Query(description="For example machine, user")] = None,
    entity_id: int | None = None,
    actor_id: int | None = None,
    action: Annotated[str | None, Query(description="For example ticket.status_changed")] = None,
    created_from: UtcDatetime | None = None,
    created_to: UtcDatetime | None = None,
) -> object:
    items, total = audit.search(
        paging,
        entity_type=entity_type,
        entity_id=entity_id,
        actor_id=actor_id,
        action=action,
        created_from=created_from,
        created_to=created_to,
    )
    return Page[AuditLogOut].build(list(items), total, paging)
