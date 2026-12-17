"""Request and response schemas of users, machines, models, notifications and audit logs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import EmailStr, Field, field_validator

from predmaint_api.db.enums import (
    MachineCriticality,
    ModelStage,
    MonitoringProfile,
    NotificationSeverity,
    NotificationType,
    RiskLevel,
    UserRole,
)
from predmaint_api.schemas.common import ApiModel, InputModel, UtcDatetime

Password = Field(min_length=10, max_length=128)

# --- Auth and users ----------------------------------------------------------------


class UserRegister(InputModel):
    email: EmailStr
    full_name: str = Field(min_length=1, max_length=200)
    password: str = Password

    @field_validator("password")
    @classmethod
    def _not_trivial(cls, value: str) -> str:
        if value.isdigit() or value.isalpha() or len(set(value)) < 5:
            raise ValueError("password must mix letters with digits or symbols")
        return value


class UserCreate(UserRegister):
    """Admin-created account, with an explicit role."""

    role: UserRole = UserRole.VIEWER


class ProfileUpdate(InputModel):
    full_name: str = Field(min_length=1, max_length=200)


class PasswordChange(InputModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Password

    @field_validator("new_password")
    @classmethod
    def _not_trivial(cls, value: str) -> str:
        if value.isdigit() or value.isalpha() or len(set(value)) < 5:
            raise ValueError("password must mix letters with digits or symbols")
        return value


class UserUpdate(InputModel):
    full_name: str | None = Field(default=None, min_length=1, max_length=200)
    role: UserRole | None = None
    is_active: bool | None = None


class UserOut(ApiModel):
    id: int
    email: str
    full_name: str
    role: UserRole
    is_active: bool
    created_at: datetime
    last_login_at: datetime | None


class UserBrief(ApiModel):
    id: int
    full_name: str
    email: str
    role: UserRole


class TokenOut(ApiModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 - OAuth2 token type
    expires_in: int = Field(description="Lifetime of the token in seconds")
    user: UserOut


# --- Machine types and machines ----------------------------------------------------


class MachineTypeCreate(InputModel):
    code: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9_]+$")
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    monitoring_profile: MonitoringProfile
    cmapss_subset: Literal["FD001", "FD002", "FD003", "FD004"] | None = None


class MachineTypeOut(ApiModel):
    id: int
    code: str
    name: str
    description: str | None
    monitoring_profile: MonitoringProfile
    cmapss_subset: str | None


class MachineCreate(InputModel):
    asset_tag: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._\-]+$")
    name: str = Field(min_length=1, max_length=200)
    machine_type_id: int
    location: str | None = Field(default=None, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    installed_at: UtcDatetime | None = None
    criticality: MachineCriticality = Field(
        default=MachineCriticality.MEDIUM,
        description="Business importance; important machines get maintenance planned sooner",
    )


class MachineUpdate(InputModel):
    """Fields left out are not changed. The asset tag and type are permanent."""

    name: str | None = Field(default=None, min_length=1, max_length=200)
    location: str | None = Field(default=None, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    installed_at: UtcDatetime | None = None
    criticality: MachineCriticality | None = None


class MachineOut(ApiModel):
    id: int
    asset_tag: str
    name: str
    machine_type: MachineTypeOut
    location: str | None
    description: str | None
    installed_at: datetime | None
    is_active: bool
    deactivated_at: datetime | None
    criticality: MachineCriticality
    current_risk_level: RiskLevel | None
    last_assessed_at: datetime | None
    created_at: datetime
    updated_at: datetime


class MachineBrief(ApiModel):
    id: int
    asset_tag: str
    name: str


class MachineDetail(MachineOut):
    open_tickets: int
    sensor_readings: int
    latest_reading_at: datetime | None


# --- Model versions ----------------------------------------------------------------


class ModelVersionBrief(ApiModel):
    id: int
    task: str
    version: str


class ModelVersionOut(ModelVersionBrief):
    selected_model: str | None
    dataset_name: str | None
    dataset_version: str | None
    trained_at: datetime | None
    is_active: bool
    stage: ModelStage = ModelStage.CANDIDATE
    artifacts_ok: bool
    metrics: dict[str, Any]
    registered_at: datetime


class ModelVersionDetail(ModelVersionOut):
    details: dict[str, Any]


class ModelSyncOut(ApiModel):
    registered: int
    updated: int
    active: dict[str, str]
    problems: list[str]


# --- Notifications and audit -------------------------------------------------------


class NotificationOut(ApiModel):
    id: int
    type: NotificationType
    severity: NotificationSeverity
    title: str
    message: str
    machine_id: int | None
    ticket_id: int | None
    is_read: bool
    read_at: datetime | None
    created_at: datetime


class AuditLogOut(ApiModel):
    id: int
    actor: UserBrief | None
    action: str
    entity_type: str
    entity_id: int | None
    changes: dict[str, Any]
    request_id: str | None
    ip_address: str | None
    created_at: datetime


class HealthOut(ApiModel):
    status: Literal["ok", "degraded"]
    database: bool
    models: dict[str, bool]
    version: str
