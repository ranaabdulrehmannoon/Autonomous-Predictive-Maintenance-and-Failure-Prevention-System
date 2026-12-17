"""Request and response bodies of the automation endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from predmaint_api.db.enums import (
    AutomationRunStatus,
    EventType,
    OutboxStatus,
    RiskLevel,
    TicketPriority,
)
from predmaint_api.schemas.common import ApiModel, InputModel

KEY_PATTERN = r"^[A-Za-z0-9:._\-]+$"


class AutomationRef(InputModel):
    """Identifies one automation step. Repeating a key repeats nothing."""

    idempotency_key: str = Field(
        min_length=8,
        max_length=200,
        pattern=KEY_PATTERN,
        description="Unique per logical action, for example 'risk-event:42:ticket'",
    )
    workflow: str = Field(min_length=1, max_length=100, description="Workflow name")
    execution_id: str | None = Field(
        default=None, max_length=64, description="Workflow engine execution id"
    )
    event_id: int | None = Field(default=None, description="Machine event that triggered this")


class TicketActionIn(AutomationRef):
    machine_id: int
    risk_level: RiskLevel
    priority: TicketPriority
    condition: str = Field(min_length=3, max_length=150, description="For example 'critical risk'")
    recommended_action: str = Field(min_length=1, max_length=2000)
    evidence: str = Field(min_length=1, max_length=2000, description="The numbers behind it")
    due_hours: int = Field(ge=1, le=24 * 90)
    assign: bool = Field(default=True, description="Assign to the least-loaded engineer")
    assessment_id: int | None = None


class InspectionIn(AutomationRef):
    machine_id: int
    risk_level: RiskLevel
    reason: str = Field(min_length=1, max_length=2000)
    due_in_days: int = Field(ge=1, le=90)


class RunIn(AutomationRef):
    machine_id: int | None = None
    status: AutomationRunStatus
    action: str | None = Field(default=None, max_length=64)
    detail: dict[str, Any] = Field(default_factory=dict, description="Merged into the result")
    notified: bool | None = None
    error: str | None = Field(default=None, max_length=2000)


class ReminderClaimIn(InputModel):
    workflow: str = Field(min_length=1, max_length=100)
    execution_id: str | None = Field(default=None, max_length=64)
    window_hours: int | None = Field(
        default=None, ge=1, le=24 * 30, description="Defaults to the policy's reminder window"
    )
    limit: int = Field(default=100, ge=1, le=200)


class ReminderConfirmIn(InputModel):
    keys: list[str] = Field(min_length=1, max_length=400)
    delivered: bool
    error: str | None = Field(default=None, max_length=2000)


class PlanIn(InputModel):
    dry_run: bool = Field(default=True, description="Compute the plan without saving it")
    machine_id: int | None = None
    workflow: str = Field(default="manual", min_length=1, max_length=100)
    execution_id: str | None = Field(default=None, max_length=64)
    idempotency_key: str | None = Field(
        default=None, min_length=8, max_length=200, pattern=KEY_PATTERN
    )


class AutomationRunOut(ApiModel):
    id: int
    idempotency_key: str
    workflow: str
    execution_id: str | None
    event_id: int | None
    machine_id: int | None
    action: str | None
    status: AutomationRunStatus
    attempts: int
    notified: bool
    result: dict[str, Any]
    error: str | None
    created_at: datetime
    updated_at: datetime


class OutboxOut(ApiModel):
    id: int
    event_id: int
    event_type: EventType
    machine_id: int
    status: OutboxStatus
    attempts: int
    next_attempt_at: datetime
    last_status_code: int | None
    last_error: str | None
    delivered_at: datetime | None
    created_at: datetime


class ConfirmOut(ApiModel):
    confirmed: int


class AutomationStatusOut(ApiModel):
    enabled: bool
    ticket_mode: str
    delivery_configured: bool
    api_key_configured: bool
    event_types: list[EventType]
    outbox: dict[str, int]
    last_delivered_at: datetime | None
