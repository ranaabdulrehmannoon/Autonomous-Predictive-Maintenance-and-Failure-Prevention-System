"""Maintenance ticket, activity and schedule schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from predmaint_api.db.enums import (
    ActivityType,
    ScheduleOrigin,
    ScheduleType,
    TicketPriority,
    TicketSource,
    TicketStatus,
)
from predmaint_api.schemas.common import ApiModel, InputModel, UtcDatetime
from predmaint_api.schemas.resources import MachineBrief, UserBrief

ManualActivityType = Literal["note", "inspection", "repair", "replacement"]


class TicketCreate(InputModel):
    machine_id: int
    title: str = Field(min_length=3, max_length=200)
    description: str | None = Field(default=None, max_length=5000)
    priority: TicketPriority = TicketPriority.MEDIUM
    due_at: UtcDatetime | None = None
    assigned_to_id: int | None = None


class TicketUpdate(InputModel):
    """Fields left out are not changed. Send ``due_at: null`` to clear the due date."""

    title: str | None = Field(default=None, min_length=3, max_length=200)
    description: str | None = Field(default=None, max_length=5000)
    priority: TicketPriority | None = None
    due_at: UtcDatetime | None = None


class TicketStatusChange(InputModel):
    status: TicketStatus
    note: str | None = Field(
        default=None, max_length=5000, description="Recorded on the ticket with the change"
    )


class TicketAssign(InputModel):
    assigned_to_id: int | None = Field(description="User id of the engineer, or null to unassign")


class ActivityCreate(InputModel):
    activity_type: ManualActivityType = "note"
    description: str = Field(min_length=1, max_length=5000)
    performed_at: UtcDatetime | None = None


class ActivityOut(ApiModel):
    id: int
    ticket_id: int
    activity_type: ActivityType
    description: str
    performed_by_id: int | None
    performed_at: datetime


class TicketOut(ApiModel):
    id: int
    machine: MachineBrief
    title: str
    description: str | None
    status: TicketStatus
    priority: TicketPriority
    source: TicketSource
    health_assessment_id: int | None
    schedule_id: int | None
    assigned_to: UserBrief | None
    created_by_id: int | None
    due_at: datetime | None
    resolved_at: datetime | None
    closed_at: datetime | None
    created_at: datetime
    updated_at: datetime
    is_overdue: bool


class TicketDetail(TicketOut):
    activities: list[ActivityOut]


class ScheduleCreate(InputModel):
    machine_id: int
    title: str = Field(min_length=3, max_length=200)
    description: str | None = Field(default=None, max_length=5000)
    schedule_type: ScheduleType = ScheduleType.PREVENTIVE
    interval_days: int | None = Field(
        default=None, ge=1, le=3650, description="Repeat interval; omit for a one-off"
    )
    next_due_at: UtcDatetime


class ScheduleUpdate(InputModel):
    title: str | None = Field(default=None, min_length=3, max_length=200)
    description: str | None = Field(default=None, max_length=5000)
    schedule_type: ScheduleType | None = None
    interval_days: int | None = Field(default=None, ge=1, le=3650)
    next_due_at: UtcDatetime | None = None
    is_active: bool | None = None


class ScheduleOut(ApiModel):
    id: int
    machine: MachineBrief
    title: str
    description: str | None
    schedule_type: ScheduleType
    interval_days: int | None
    next_due_at: datetime
    last_completed_at: datetime | None
    is_active: bool
    origin: ScheduleOrigin
    assigned_to: UserBrief | None
    created_at: datetime


class ScheduleComplete(InputModel):
    completed_at: UtcDatetime | None = None
    note: str | None = Field(default=None, max_length=5000)
