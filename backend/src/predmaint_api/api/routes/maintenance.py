"""Maintenance ticket and schedule endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, status

from predmaint_api.api.deps import CurrentUser, Engineer, Maintenance, Paging
from predmaint_api.db.enums import TicketPriority, TicketSource, TicketStatus
from predmaint_api.schemas.common import Page, UtcDatetime
from predmaint_api.schemas.maintenance import (
    ActivityCreate,
    ActivityOut,
    ScheduleComplete,
    ScheduleCreate,
    ScheduleOut,
    ScheduleUpdate,
    TicketAssign,
    TicketCreate,
    TicketDetail,
    TicketOut,
    TicketStatusChange,
    TicketUpdate,
)
from predmaint_api.schemas.resources import AuditLogOut

tickets_router = APIRouter(prefix="/maintenance/tickets", tags=["Maintenance tickets"])
schedules_router = APIRouter(prefix="/maintenance/schedules", tags=["Maintenance schedules"])


@tickets_router.post(
    "", response_model=TicketOut, status_code=status.HTTP_201_CREATED, summary="Create a ticket"
)
def create_ticket(data: TicketCreate, engineer: Engineer, maintenance: Maintenance) -> object:
    return maintenance.create(data, engineer)


@tickets_router.get("", response_model=Page[TicketOut], summary="List tickets")
def list_tickets(
    _: CurrentUser,
    maintenance: Maintenance,
    paging: Paging,
    machine_id: int | None = None,
    status_filter: Annotated[TicketStatus | None, Query(alias="status")] = None,
    priority: TicketPriority | None = None,
    source: TicketSource | None = None,
    assigned_to_id: int | None = None,
    unassigned: Annotated[bool | None, Query(description="true = only unassigned")] = None,
    overdue: Annotated[bool | None, Query(description="Live tickets past their due date")] = None,
    active: Annotated[bool | None, Query(description="open, in_progress or on_hold")] = None,
    sort: Annotated[
        str | None,
        Query(
            description="created_at, updated_at, due_at, priority, status, title; '-' = descending"
        ),
    ] = None,
) -> object:
    items, total = maintenance.search(
        paging,
        machine_id=machine_id,
        status=status_filter,
        priority=priority,
        source=source,
        assigned_to_id=assigned_to_id,
        unassigned=unassigned,
        overdue=overdue,
        active=active,
        sort=sort,
    )
    return Page[TicketOut].build(list(items), total, paging)


@tickets_router.get("/{ticket_id}", response_model=TicketDetail, summary="Ticket with activities")
def get_ticket(ticket_id: int, _: CurrentUser, maintenance: Maintenance) -> object:
    return maintenance.get(ticket_id)


@tickets_router.patch(
    "/{ticket_id}", response_model=TicketOut, summary="Edit title, description, priority, due date"
)
def update_ticket(
    ticket_id: int, data: TicketUpdate, engineer: Engineer, maintenance: Maintenance
) -> object:
    return maintenance.update(ticket_id, data, engineer)


@tickets_router.post(
    "/{ticket_id}/status", response_model=TicketOut, summary="Move a ticket to another status"
)
def change_ticket_status(
    ticket_id: int, data: TicketStatusChange, engineer: Engineer, maintenance: Maintenance
) -> object:
    return maintenance.change_status(ticket_id, data, engineer)


@tickets_router.post(
    "/{ticket_id}/assign", response_model=TicketOut, summary="Assign or unassign an engineer"
)
def assign_ticket(
    ticket_id: int, data: TicketAssign, engineer: Engineer, maintenance: Maintenance
) -> object:
    return maintenance.assign(ticket_id, data, engineer)


@tickets_router.post(
    "/{ticket_id}/activities",
    response_model=ActivityOut,
    status_code=status.HTTP_201_CREATED,
    summary="Record work done or a note",
)
def add_activity(
    ticket_id: int, data: ActivityCreate, engineer: Engineer, maintenance: Maintenance
) -> object:
    return maintenance.add_activity(ticket_id, data, engineer)


@tickets_router.get(
    "/{ticket_id}/activities", response_model=list[ActivityOut], summary="Activities of a ticket"
)
def list_activities(ticket_id: int, _: CurrentUser, maintenance: Maintenance) -> object:
    return maintenance.activities(ticket_id)


@tickets_router.get(
    "/{ticket_id}/audit-trail",
    response_model=Page[AuditLogOut],
    summary="Every recorded change to a ticket, oldest first",
)
def ticket_audit_trail(
    ticket_id: int, _: Engineer, maintenance: Maintenance, paging: Paging
) -> object:
    items, total = maintenance.audit_trail(ticket_id, paging)
    return Page[AuditLogOut].build(list(items), total, paging)


# --- schedules ---------------------------------------------------------------------


@schedules_router.post(
    "", response_model=ScheduleOut, status_code=status.HTTP_201_CREATED, summary="Plan maintenance"
)
def create_schedule(data: ScheduleCreate, engineer: Engineer, maintenance: Maintenance) -> object:
    return maintenance.create_schedule(data, engineer)


@schedules_router.get("", response_model=Page[ScheduleOut], summary="List maintenance schedules")
def list_schedules(
    _: CurrentUser,
    maintenance: Maintenance,
    paging: Paging,
    machine_id: int | None = None,
    is_active: bool | None = None,
    due_before: UtcDatetime | None = None,
    sort: Annotated[str | None, Query(description="next_due_at, created_at, title")] = None,
) -> object:
    items, total = maintenance.search_schedules(
        paging, machine_id=machine_id, is_active=is_active, due_before=due_before, sort=sort
    )
    return Page[ScheduleOut].build(list(items), total, paging)


@schedules_router.get("/{schedule_id}", response_model=ScheduleOut, summary="Get a schedule")
def get_schedule(schedule_id: int, _: CurrentUser, maintenance: Maintenance) -> object:
    return maintenance.get_schedule(schedule_id)


@schedules_router.patch("/{schedule_id}", response_model=ScheduleOut, summary="Edit a schedule")
def update_schedule(
    schedule_id: int, data: ScheduleUpdate, engineer: Engineer, maintenance: Maintenance
) -> object:
    return maintenance.update_schedule(schedule_id, data, engineer)


@schedules_router.post(
    "/{schedule_id}/complete",
    response_model=ScheduleOut,
    summary="Record that the scheduled work was done",
)
def complete_schedule(
    schedule_id: int, data: ScheduleComplete, engineer: Engineer, maintenance: Maintenance
) -> object:
    return maintenance.complete_schedule(schedule_id, data, engineer)
