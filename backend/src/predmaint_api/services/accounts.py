"""Registration, login and user administration."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from predmaint_api.config import ApiSettings
from predmaint_api.db.enums import UserRole
from predmaint_api.db.models import User
from predmaint_api.errors import (
    AuthenticationError,
    ConflictError,
    InvalidInputError,
    NotFoundError,
    PermissionDeniedError,
)
from predmaint_api.repositories.core import UserRepository
from predmaint_api.schemas.common import PageParams
from predmaint_api.schemas.resources import (
    PasswordChange,
    ProfileUpdate,
    UserCreate,
    UserRegister,
    UserUpdate,
)
from predmaint_api.security import (
    create_access_token,
    hash_password,
    needs_rehash,
    verify_password,
)
from predmaint_api.services.base import AuditService, RequestContext, diff, utcnow

logger = logging.getLogger(__name__)


class AccountService:
    def __init__(self, session: Session, settings: ApiSettings, context: RequestContext) -> None:
        self.session = session
        self.settings = settings
        self.users = UserRepository(session)
        self.audit = AuditService(session, context)

    # --- registration and login ---

    def _create(self, data: UserRegister, role: UserRole, actor: User | None, action: str) -> User:
        email = data.email.lower()
        if self.users.get_by_email(email) is not None:
            raise ConflictError("An account with this email already exists.")
        user = User(
            email=email,
            full_name=data.full_name,
            hashed_password=hash_password(data.password),
            role=role,
        )
        try:
            self.users.add(user)
        except IntegrityError as exc:  # lost a race with a concurrent registration
            self.session.rollback()
            raise ConflictError("An account with this email already exists.") from exc
        self.audit.record(
            actor=actor or user,
            action=action,
            entity_type="user",
            entity_id=user.id,
            changes={"email": email, "role": role},
        )
        self.session.commit()
        return user

    def register(self, data: UserRegister) -> User:
        """Self-registration. Always creates a viewer; roles are granted by admins."""
        if not self.settings.allow_registration:
            raise PermissionDeniedError("Self-registration is disabled. Ask an administrator.")
        return self._create(data, UserRole.VIEWER, None, "user.registered")

    def create_user(self, data: UserCreate, actor: User) -> User:
        return self._create(data, data.role, actor, "user.created")

    def bootstrap_admin(self, data: UserRegister) -> User:
        """Create an administrator outside the API (used by the CLI)."""
        return self._create(data, UserRole.ADMIN, None, "user.bootstrap_admin")

    def authenticate(self, email: str, password: str) -> tuple[User, str, int]:
        """Return ``(user, access_token, lifetime_seconds)``.

        The same error is raised for an unknown email, a wrong password and a
        deactivated account, and a hash is verified in every case, so the
        response reveals nothing about which accounts exist.
        """
        user = self.users.get_by_email(email.strip().lower())
        valid = verify_password(password, user.hashed_password if user else None)
        if user is None or not valid or not user.is_active:
            logger.warning("Failed login attempt", extra={"email_known": user is not None})
            raise AuthenticationError("Incorrect email or password.")
        if needs_rehash(user.hashed_password):
            user.hashed_password = hash_password(password)
        user.last_login_at = utcnow()
        self.audit.record(actor=user, action="user.login", entity_type="user", entity_id=user.id)
        self.session.commit()
        token, lifetime = create_access_token(user.id, self.settings)
        return user, token, lifetime

    # --- administration ---

    def get(self, user_id: int) -> User:
        user = self.users.get(user_id)
        if user is None:
            raise NotFoundError("User not found.")
        return user

    def search(self, params: PageParams, **filters: Any) -> tuple[Sequence[User], int]:
        return self.users.search(params, **filters)

    def assignable(self) -> Sequence[User]:
        """Users a ticket can be assigned to."""
        return self.users.active_with_roles([UserRole.ENGINEER, UserRole.ADMIN])

    def update_profile(self, user: User, data: ProfileUpdate) -> User:
        if data.full_name != user.full_name:
            self.audit.record(
                actor=user,
                action="user.profile_updated",
                entity_type="user",
                entity_id=user.id,
                changes={"full_name": {"from": user.full_name, "to": data.full_name}},
            )
            user.full_name = data.full_name
            self.session.commit()
        return user

    def change_password(self, user: User, data: PasswordChange) -> None:
        """Replace the user's password after confirming the current one."""
        if not verify_password(data.current_password, user.hashed_password):
            raise InvalidInputError(
                "The current password is incorrect.",
                details=[{"field": "current_password", "message": "incorrect password"}],
            )
        if data.new_password == data.current_password:
            raise InvalidInputError("The new password must differ from the current one.")
        user.hashed_password = hash_password(data.new_password)
        self.audit.record(
            actor=user, action="user.password_changed", entity_type="user", entity_id=user.id
        )
        self.session.commit()

    def update(self, user_id: int, data: UserUpdate, actor: User) -> User:
        user = self.get(user_id)
        changes = data.model_dump(exclude_unset=True)
        before = {key: getattr(user, key) for key in changes}

        removes_admin = (
            user.role is UserRole.ADMIN
            and user.is_active
            and (
                changes.get("is_active") is False
                or ("role" in changes and changes["role"] is not UserRole.ADMIN)
            )
        )
        if removes_admin:
            if user.id == actor.id:
                raise ConflictError("You cannot remove your own administrator access.")
            if self.users.count_active_admins() <= 1:
                raise ConflictError(
                    "The last active administrator cannot be demoted or deactivated."
                )

        for key, value in changes.items():
            setattr(user, key, value)
        changed = diff(before, changes)
        if changed:
            self.audit.record(
                actor=actor,
                action="user.updated",
                entity_type="user",
                entity_id=user.id,
                changes=changed,
            )
            self.session.commit()
        return user
