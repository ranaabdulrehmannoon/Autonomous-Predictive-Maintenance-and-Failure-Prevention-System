"""Automation endpoints.

Two audiences:

* **The workflow engine (n8n)** authenticates with the shared key in
  ``X-Automation-Key``. It can read machine context and reports, and perform a
  small set of idempotent maintenance actions. It cannot do anything else: it
  holds no user token.
* **People** use their normal bearer token to watch the automation (status,
  runs, outbox) and to retry undeliverable events.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Query
from sqlalchemy import func, select

from predmaint_api.api.deps import (
    Admin,
    AutomationClient,
    DbSession,
    Engineer,
    Paging,
    Settings,
)
from predmaint_api.api.deps import Automation as AutomationDep
from predmaint_api.db.enums import AutomationRunStatus, OutboxStatus
from predmaint_api.db.models import AutomationOutbox
from predmaint_api.schemas.automation import (
    AutomationRunOut,
    AutomationStatusOut,
    ConfirmOut,
    InspectionIn,
    OutboxOut,
    PlanIn,
    ReminderClaimIn,
    ReminderConfirmIn,
    RunIn,
    TicketActionIn,
)
from predmaint_api.schemas.common import Page
from predmaint_api.services.automation import RunRef

router = APIRouter(prefix="/automation", tags=["Automation"])
engine_router = APIRouter(
    prefix="/automation", tags=["Automation"], dependencies=[AutomationClient]
)

KEY_ONLY = "Called by the workflow engine with `X-Automation-Key`."


# --- workflow engine ------------------------------------------------------------------


@engine_router.get("/policy", summary="The automation policy", description=KEY_ONLY)
def policy(service: AutomationDep) -> dict[str, Any]:
    return service.policy_view()


@engine_router.get(
    "/machines/{machine_id}/context",
    summary="A machine with its stored assessment, open tickets and schedules",
    description=KEY_ONLY
    + " Pass `assessment_id` to read the assessment an event refers to (otherwise the latest),"
    " and `event_id` to also get the runs already recorded for that event.",
)
def machine_context(
    machine_id: int,
    service: AutomationDep,
    assessment_id: Annotated[int | None, Query()] = None,
    event_id: Annotated[int | None, Query()] = None,
) -> dict[str, Any]:
    return service.machine_context(machine_id, assessment_id, event_id)


@engine_router.post(
    "/tickets",
    summary="Open, escalate or confirm the machine's automatic ticket (idempotent)",
    description=KEY_ONLY,
)
def ticket(body: TicketActionIn, service: AutomationDep) -> dict[str, Any]:
    return service.ticket(
        RunRef(
            body.idempotency_key, body.workflow, body.execution_id, body.event_id, body.machine_id
        ),
        machine_id=body.machine_id,
        priority=body.priority,
        risk_level=body.risk_level,
        condition=body.condition,
        recommended_action=body.recommended_action,
        evidence=body.evidence,
        due_hours=body.due_hours,
        assign=body.assign,
        assessment_id=body.assessment_id,
    )


@engine_router.post(
    "/inspections",
    summary="Recommend an inspection unless one is already scheduled (idempotent)",
    description=KEY_ONLY,
)
def inspection(body: InspectionIn, service: AutomationDep) -> dict[str, Any]:
    return service.inspection(
        RunRef(
            body.idempotency_key, body.workflow, body.execution_id, body.event_id, body.machine_id
        ),
        machine_id=body.machine_id,
        risk_level=body.risk_level,
        reason=body.reason,
        due_in_days=body.due_in_days,
    )


@engine_router.post(
    "/runs",
    response_model=AutomationRunOut,
    summary="Record a workflow step, or update the one with this key",
    description=KEY_ONLY,
)
def record_run(body: RunIn, service: AutomationDep) -> object:
    return service.record_run(
        RunRef(
            body.idempotency_key, body.workflow, body.execution_id, body.event_id, body.machine_id
        ),
        status=body.status,
        action=body.action,
        detail=body.detail,
        notified=body.notified,
        error=body.error,
    )


@engine_router.post(
    "/reminders/claim",
    summary="Tickets and schedules due soon that have not been reminded about yet",
    description=KEY_ONLY,
)
def claim_reminders(body: ReminderClaimIn, service: AutomationDep) -> dict[str, Any]:
    ref = RunRef("reminders", body.workflow, body.execution_id)
    return service.claim_reminders(ref, body.window_hours, body.limit)


@engine_router.post(
    "/reminders/confirm",
    response_model=ConfirmOut,
    summary="Mark claimed reminders as sent (or failed)",
    description=KEY_ONLY,
)
def confirm_reminders(body: ReminderConfirmIn, service: AutomationDep) -> object:
    return {
        "confirmed": service.confirm_reminders(
            body.keys, delivered=body.delivered, error=body.error
        )
    }


@engine_router.get(
    "/reports/maintenance",
    summary="Maintenance report figures for a recent period",
    description=KEY_ONLY,
)
def maintenance_report(
    service: AutomationDep,
    hours: Annotated[int, Query(ge=1, le=24 * 31, description="Period length")] = 24,
) -> dict[str, Any]:
    return service.maintenance_report(hours)


@engine_router.post(
    "/maintenance-plan",
    summary="Risk-based maintenance scheduling",
    description=KEY_ONLY + " `dry_run: true` (the default) computes the plan without saving it.",
)
def maintenance_plan(body: PlanIn, service: AutomationDep) -> dict[str, Any]:
    ref = (
        RunRef(body.idempotency_key, body.workflow, body.execution_id)
        if body.idempotency_key
        else None
    )
    return service.plan_maintenance(ref, dry_run=body.dry_run, machine_id=body.machine_id)


# --- people ---------------------------------------------------------------------------


@router.get(
    "/status",
    response_model=AutomationStatusOut,
    summary="Whether automation is on, and its backlog",
)
def status(_: Engineer, settings: Settings, service: AutomationDep, db: DbSession) -> object:
    return {
        "enabled": settings.automation_enabled,
        "ticket_mode": settings.automation_ticket_mode,
        "delivery_configured": settings.automation_delivery_configured,
        "api_key_configured": settings.automation_api_key is not None,
        "event_types": settings.automation_event_types,
        "outbox": service.outbox_counts(),
        "last_delivered_at": db.scalar(select(func.max(AutomationOutbox.delivered_at))),
    }


@router.get("/runs", response_model=Page[AutomationRunOut], summary="Recorded automation runs")
def list_runs(
    _: Engineer,
    service: AutomationDep,
    paging: Paging,
    workflow: str | None = None,
    status: AutomationRunStatus | None = None,
    machine_id: int | None = None,
    action: str | None = None,
) -> object:
    rows, total = service.list_runs(
        paging, workflow=workflow, status=status, machine_id=machine_id, action=action
    )
    return Page[AutomationRunOut].build(list(rows), total, paging)


def _outbox_view(row: AutomationOutbox) -> dict[str, Any]:
    return {
        "id": row.id,
        "event_id": row.event_id,
        "event_type": row.event.event_type,
        "machine_id": row.event.machine_id,
        "status": row.status,
        "attempts": row.attempts,
        "next_attempt_at": row.next_attempt_at,
        "last_status_code": row.last_status_code,
        "last_error": row.last_error,
        "delivered_at": row.delivered_at,
        "created_at": row.created_at,
    }


@router.get("/outbox", response_model=Page[OutboxOut], summary="Event deliveries to n8n")
def list_outbox(
    _: Admin, service: AutomationDep, paging: Paging, status: OutboxStatus | None = None
) -> object:
    rows, total = service.list_outbox(paging, status)
    return Page[OutboxOut].build([_outbox_view(row) for row in rows], total, paging)


@router.post(
    "/outbox/{outbox_id}/retry",
    response_model=OutboxOut,
    summary="Queue an undelivered event for another attempt",
)
def retry_outbox(outbox_id: int, user: Admin, service: AutomationDep) -> object:
    return _outbox_view(service.retry_outbox(outbox_id, user))


@router.post(
    "/maintenance-plan/preview",
    summary="Preview the risk-based maintenance plan (never saves)",
)
def preview_plan(
    _: Engineer,
    service: AutomationDep,
    machine_id: Annotated[int | None, Query()] = None,
) -> dict[str, Any]:
    return service.plan_maintenance(None, dry_run=True, machine_id=machine_id)
