"""Shared service plumbing: request context, audit trail, notifications.

Transaction rule
----------------
A *use case* is one public method of a feature service (for example
``MaintenanceService.change_status``). It does all its work in the request's
session and commits exactly once, at the end. The helpers in this module
(``AuditService.record``, ``NotificationService.notify``) and any method
documented as "does not commit" only add to the open transaction, so that the
business change, its audit entry and its notifications succeed or fail together.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from sqlalchemy.orm import Session

from predmaint_api.db.enums import NotificationSeverity, NotificationType, UserRole
from predmaint_api.db.models import AuditLog, Notification, User
from predmaint_api.errors import NotFoundError, PermissionDeniedError
from predmaint_api.repositories.core import UserRepository
from predmaint_api.repositories.operations import AuditRepository, NotificationRepository
from predmaint_api.schemas.common import PageParams


def utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class RequestContext:
    """Facts about the HTTP request that services record but do not depend on."""

    request_id: str | None = None
    ip_address: str | None = None


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set):
        return [_jsonable(item) for item in value]
    return value


def diff(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Fields whose value changed, as ``{field: {"from": old, "to": new}}``."""
    return {
        key: {"from": _jsonable(before.get(key)), "to": _jsonable(value)}
        for key, value in after.items()
        if before.get(key) != value
    }


class AuditService:
    """Appends audit entries to the current transaction. Does not commit."""

    def __init__(self, session: Session, context: RequestContext) -> None:
        self._entries = AuditRepository(session)
        self._context = context

    def record(
        self,
        *,
        actor: User | None,
        action: str,
        entity_type: str,
        entity_id: int | None,
        changes: Mapping[str, Any] | None = None,
    ) -> None:
        self._entries.add(
            AuditLog(
                actor_id=actor.id if actor else None,
                action=action,
                entity_type=entity_type,
                entity_id=entity_id,
                changes=_jsonable(changes or {}),
                request_id=self._context.request_id,
                ip_address=self._context.ip_address,
            )
        )

    def search(self, params: PageParams, **filters: Any) -> tuple[Sequence[AuditLog], int]:
        return self._entries.search(params, **filters)


class NotificationService:
    def __init__(self, session: Session) -> None:
        self.session = session
        self._notifications = NotificationRepository(session)
        self._users = UserRepository(session)

    def notify(
        self,
        recipients: Iterable[User],
        *,
        type: NotificationType,
        title: str,
        message: str,
        severity: NotificationSeverity = NotificationSeverity.INFO,
        machine_id: int | None = None,
        ticket_id: int | None = None,
        exclude: User | None = None,
    ) -> int:
        """Queue one notification per distinct active recipient. Does not commit."""
        seen: set[int] = set()
        rows = []
        for user in recipients:
            if user.id in seen or not user.is_active or (exclude and user.id == exclude.id):
                continue
            seen.add(user.id)
            rows.append(
                Notification(
                    user_id=user.id,
                    type=type,
                    severity=severity,
                    title=title[:200],
                    message=message,
                    machine_id=machine_id,
                    ticket_id=ticket_id,
                )
            )
        if rows:
            self._notifications.add_all(rows)
        return len(rows)

    def maintenance_staff(self) -> Sequence[User]:
        """Everyone who should hear about maintenance events: engineers and admins."""
        return self._users.active_with_roles([UserRole.ENGINEER, UserRole.ADMIN])

    # --- use cases ---

    def list_for(
        self, user: User, params: PageParams, *, unread_only: bool
    ) -> tuple[Sequence[Notification], int]:
        return self._notifications.search(params, user_id=user.id, unread_only=unread_only)

    def unread_count(self, user: User) -> int:
        return self._notifications.unread_count(user.id)

    def mark_read(self, user: User, notification_id: int) -> Notification:
        # Looked up by owner as well as id: other users' notifications are
        # indistinguishable from missing ones.
        notification = self._notifications.get_for_user(notification_id, user.id)
        if notification is None:
            raise NotFoundError("Notification not found.")
        if not notification.is_read:
            notification.is_read = True
            notification.read_at = utcnow()
            self.session.commit()
        return notification

    def mark_all_read(self, user: User) -> int:
        count = self._notifications.mark_all_read(user.id)
        self.session.commit()
        return count


def require_role(user: User, minimum: UserRole) -> None:
    """Raise unless ``user`` holds at least the ``minimum`` role."""
    if user.role.rank < minimum.rank:
        raise PermissionDeniedError(f"This action requires the '{minimum.value}' role or higher.")
