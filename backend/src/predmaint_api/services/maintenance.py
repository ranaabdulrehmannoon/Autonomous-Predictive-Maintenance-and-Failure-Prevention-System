"""Maintenance tickets, their activities, automatic tickets, and schedules."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy.orm import Session

from predmaint_api.config import ApiSettings
from predmaint_api.db.enums import (
    ACTIVE_TICKET_STATUSES,
    TICKET_TRANSITIONS,
    ActivityType,
    NotificationSeverity,
    NotificationType,
    RiskLevel,
    TicketPriority,
    TicketSource,
    TicketStatus,
    UserRole,
)
from predmaint_api.db.models import (
    AuditLog,
    Machine,
    MachineHealthAssessment,
    MaintenanceActivity,
    MaintenanceSchedule,
    MaintenanceTicket,
    User,
)
from predmaint_api.errors import ConflictError, InvalidInputError, NotFoundError
from predmaint_api.repositories.core import MachineRepository, UserRepository
from predmaint_api.repositories.operations import ScheduleRepository, TicketRepository
from predmaint_api.schemas.common import PageParams
from predmaint_api.schemas.maintenance import (
    ActivityCreate,
    ScheduleComplete,
    ScheduleCreate,
    ScheduleUpdate,
    TicketAssign,
    TicketCreate,
    TicketStatusChange,
    TicketUpdate,
)
from predmaint_api.schemas.predictions import AutoTicketOut
from predmaint_api.services.base import (
    AuditService,
    NotificationService,
    RequestContext,
    diff,
    utcnow,
)

RISK_TO_PRIORITY = {
    RiskLevel.CRITICAL: TicketPriority.CRITICAL,
    RiskLevel.HIGH: TicketPriority.HIGH,
    RiskLevel.WARNING: TicketPriority.MEDIUM,
}


class MaintenanceService:
    def __init__(self, session: Session, settings: ApiSettings, context: RequestContext) -> None:
        self.session = session
        self.settings = settings
        self.tickets = TicketRepository(session)
        self.schedules = ScheduleRepository(session)
        self.machines = MachineRepository(session)
        self.users = UserRepository(session)
        self.audit = AuditService(session, context)
        self.notifications = NotificationService(session)

    # --- lookups ---

    def get(self, ticket_id: int, *, for_update: bool = False) -> MaintenanceTicket:
        ticket = self.tickets.get(ticket_id, for_update=for_update)
        if ticket is None:
            raise NotFoundError("Maintenance ticket not found.")
        return ticket

    def search(self, params: PageParams, **filters: Any) -> tuple[Sequence[MaintenanceTicket], int]:
        return self.tickets.search(params, **filters)

    def activities(self, ticket_id: int) -> Sequence[MaintenanceActivity]:
        self.get(ticket_id)
        return self.tickets.activities(ticket_id)

    def audit_trail(self, ticket_id: int, params: PageParams) -> tuple[Sequence[AuditLog], int]:
        """Every recorded change to a ticket, oldest first."""
        self.get(ticket_id)
        return self.audit.search(
            params, entity_type="maintenance_ticket", entity_id=ticket_id, ascending=True
        )

    def _machine(self, machine_id: int) -> Machine:
        machine = self.machines.get(machine_id)
        if machine is None:
            raise InvalidInputError(f"Machine {machine_id} does not exist.")
        return machine

    def _assignee(self, user_id: int) -> User:
        user = self.users.get(user_id)
        if user is None or not user.is_active:
            raise InvalidInputError(f"User {user_id} does not exist or is inactive.")
        if user.role.rank < UserRole.ENGINEER.rank:
            raise InvalidInputError("Tickets can only be assigned to engineers or administrators.")
        return user

    def _log(
        self,
        ticket: MaintenanceTicket,
        kind: ActivityType,
        text: str,
        actor: User | None,
        performed_at: datetime | None = None,
    ) -> MaintenanceActivity:
        return self.tickets.add_activity(
            MaintenanceActivity(
                ticket_id=ticket.id,
                activity_type=kind,
                description=text,
                performed_by_id=actor.id if actor else None,
                performed_at=performed_at or utcnow(),
            )
        )

    # --- manual ticket use cases ---

    def create(self, data: TicketCreate, actor: User) -> MaintenanceTicket:
        machine = self._machine(data.machine_id)
        assignee = self._assignee(data.assigned_to_id) if data.assigned_to_id else None
        ticket = self.tickets.add(
            MaintenanceTicket(
                machine_id=machine.id,
                title=data.title,
                description=data.description,
                priority=data.priority,
                due_at=data.due_at,
                assigned_to_id=assignee.id if assignee else None,
                created_by_id=actor.id,
                source=TicketSource.MANUAL,
            )
        )
        self.audit.record(
            actor=actor,
            action="ticket.created",
            entity_type="maintenance_ticket",
            entity_id=ticket.id,
            changes={
                "machine_id": machine.id,
                "priority": ticket.priority,
                "source": ticket.source,
                "assigned_to_id": ticket.assigned_to_id,
                "due_at": ticket.due_at,
            },
        )
        if assignee:
            self._notify_assignment(ticket, machine, assignee, actor)
        self.session.commit()
        self.session.refresh(ticket)
        return ticket

    def update(self, ticket_id: int, data: TicketUpdate, actor: User) -> MaintenanceTicket:
        ticket = self.get(ticket_id, for_update=True)
        self._require_open(ticket)
        changes = data.model_dump(exclude_unset=True)
        for required in ("title", "priority"):
            if required in changes and changes[required] is None:
                raise InvalidInputError(f"{required} cannot be null.")
        before = {key: getattr(ticket, key) for key in changes}
        for key, value in changes.items():
            setattr(ticket, key, value)
        changed = diff(before, changes)
        if changed:
            self.audit.record(
                actor=actor,
                action="ticket.updated",
                entity_type="maintenance_ticket",
                entity_id=ticket.id,
                changes=changed,
            )
            self.session.commit()
        return ticket

    def change_status(
        self, ticket_id: int, data: TicketStatusChange, actor: User
    ) -> MaintenanceTicket:
        # Row lock: two people changing the same ticket are applied one after
        # the other, each validated against the state the other left.
        ticket = self.get(ticket_id, for_update=True)
        current, target = ticket.status, data.status
        if target is current:
            raise ConflictError(f"The ticket is already '{current.value}'.")
        allowed = TICKET_TRANSITIONS[current]
        if target not in allowed:
            raise ConflictError(
                f"A ticket cannot go from '{current.value}' to '{target.value}'.",
                details={"allowed": sorted(status.value for status in allowed)},
            )
        now = utcnow()
        ticket.status = target
        if target is TicketStatus.RESOLVED:
            ticket.resolved_at = now
        elif target is TicketStatus.CLOSED:
            ticket.closed_at = now
        elif target in ACTIVE_TICKET_STATUSES:  # reopened
            ticket.resolved_at = None
            ticket.closed_at = None

        text = f"Status changed from {current.value} to {target.value}."
        if data.note:
            text += f" {data.note}"
        self._log(ticket, ActivityType.STATUS_CHANGE, text, actor)
        self.audit.record(
            actor=actor,
            action="ticket.status_changed",
            entity_type="maintenance_ticket",
            entity_id=ticket.id,
            changes={"status": {"from": current.value, "to": target.value}, "note": data.note},
        )
        if ticket.assigned_to is not None:
            self.notifications.notify(
                [ticket.assigned_to],
                type=NotificationType.TICKET_STATUS,
                title=f"Ticket #{ticket.id} is now {target.value.replace('_', ' ')}",
                message=f"{ticket.title} ({ticket.machine.asset_tag}): {text}",
                machine_id=ticket.machine_id,
                ticket_id=ticket.id,
                exclude=actor,
            )
        self.session.commit()
        return ticket

    def assign(self, ticket_id: int, data: TicketAssign, actor: User) -> MaintenanceTicket:
        ticket = self.get(ticket_id, for_update=True)
        self._require_open(ticket)
        previous = ticket.assigned_to_id
        if data.assigned_to_id == previous:
            raise ConflictError("The ticket already has this assignment.")
        assignee = self._assignee(data.assigned_to_id) if data.assigned_to_id else None
        ticket.assigned_to_id = assignee.id if assignee else None
        ticket.assigned_to = assignee
        self._log(
            ticket,
            ActivityType.ASSIGNMENT,
            f"Assigned to {assignee.full_name}." if assignee else "Unassigned.",
            actor,
        )
        self.audit.record(
            actor=actor,
            action="ticket.assigned",
            entity_type="maintenance_ticket",
            entity_id=ticket.id,
            changes={"assigned_to_id": {"from": previous, "to": ticket.assigned_to_id}},
        )
        if assignee:
            self._notify_assignment(ticket, ticket.machine, assignee, actor)
        self.session.commit()
        return ticket

    def add_activity(
        self, ticket_id: int, data: ActivityCreate, actor: User
    ) -> MaintenanceActivity:
        ticket = self.get(ticket_id)
        if ticket.status in (TicketStatus.CLOSED, TicketStatus.CANCELLED):
            raise ConflictError(f"A {ticket.status.value} ticket cannot receive new activities.")
        if data.performed_at and data.performed_at > utcnow() + timedelta(minutes=5):
            raise InvalidInputError("performed_at cannot be in the future.")
        activity = self._log(
            ticket, ActivityType(data.activity_type), data.description, actor, data.performed_at
        )
        self.audit.record(
            actor=actor,
            action="ticket.activity_recorded",
            entity_type="maintenance_ticket",
            entity_id=ticket.id,
            changes={"activity_id": activity.id, "activity_type": activity.activity_type},
        )
        self.session.commit()
        return activity

    def _require_open(self, ticket: MaintenanceTicket) -> None:
        if ticket.status not in ACTIVE_TICKET_STATUSES:
            raise ConflictError(
                f"A {ticket.status.value} ticket cannot be modified. Reopen it first."
            )

    def _notify_assignment(
        self, ticket: MaintenanceTicket, machine: Machine, assignee: User, actor: User | None
    ) -> None:
        self.notifications.notify(
            [assignee],
            type=NotificationType.TICKET_ASSIGNED,
            title=f"Ticket #{ticket.id} assigned to you",
            message=f"{ticket.title} on {machine.asset_tag} (priority {ticket.priority.value}).",
            severity=NotificationSeverity.CRITICAL
            if ticket.priority is TicketPriority.CRITICAL
            else NotificationSeverity.INFO,
            machine_id=machine.id,
            ticket_id=ticket.id,
            exclude=actor,
        )

    def assign_automatically(self, ticket: MaintenanceTicket, assignee: User, reason: str) -> None:
        """Assign a ticket on behalf of the system. **Does not commit.**"""
        previous = ticket.assigned_to_id
        ticket.assigned_to_id = assignee.id
        ticket.assigned_to = assignee
        self._log(
            ticket, ActivityType.ASSIGNMENT, f"Assigned to {assignee.full_name} ({reason}).", None
        )
        self.audit.record(
            actor=None,
            action="ticket.assigned",
            entity_type="maintenance_ticket",
            entity_id=ticket.id,
            changes={"assigned_to_id": {"from": previous, "to": assignee.id}, "reason": reason},
        )
        self._notify_assignment(ticket, ticket.machine, assignee, None)

    # --- automatic tickets ---

    def handle_assessment(
        self, machine: Machine, assessment: MachineHealthAssessment, evidence: str
    ) -> AutoTicketOut | None:
        """Open or escalate the machine's automatic ticket for a risky assessment.

        Part of the health-assessment use case: **does not commit**, and expects
        the caller to hold the machine row lock so concurrent assessments of
        one machine cannot both open a ticket (a partial unique index backs
        this up at the database level).

        * Ticket mode ``n8n``: nothing happens here; the workflow engine acts
          on the machine events through the automation API.
        * Risk below the configured threshold: nothing happens.
        * No live automatic ticket: one is opened, staff are notified.
        * A live one exists: it is kept; its priority is raised if the new
          risk is worse, and the assessment is recorded on it.
        """
        risk = assessment.overall_risk_level
        if self.settings.automation_ticket_mode == "n8n":
            return None  # the workflow engine decides, from the events this raises
        if risk.rank < RiskLevel(self.settings.auto_ticket_min_risk).rank:
            return None
        return self.automatic_ticket(
            machine,
            priority=RISK_TO_PRIORITY[risk],
            condition=f"{risk.value} risk",
            action=assessment.recommended_action,
            evidence=evidence,
            origin=f"health assessment #{assessment.id}",
            due_hours=self.settings.due_hours_for(risk.value),
            severity=_severity(risk),
            assessment_id=assessment.id,
        )

    def automatic_ticket(
        self,
        machine: Machine,
        *,
        priority: TicketPriority,
        condition: str,
        action: str,
        evidence: str,
        origin: str,
        due_hours: int,
        severity: NotificationSeverity,
        assessment_id: int | None = None,
    ) -> AutoTicketOut:
        """Open the machine's automatic ticket, or update the one already live.

        Shared by every automatic source (model assessments and sensor limit
        alarms), so a machine has one live automatic ticket whatever raised it.
        **Does not commit**; the caller holds the machine row lock.

        Args:
            condition: What was found, for example "critical risk".
            action: What should be done about it.
            evidence: The numbers behind the finding.
            origin: What raised it, for example "health assessment #12".
        """
        existing = self.tickets.active_automatic(machine.id)
        if existing is not None:
            outcome = "already_open"
            note = f"{origin.capitalize()} confirmed {condition}. {evidence}"
            if priority.rank > existing.priority.rank:
                previous = existing.priority
                existing.priority = priority
                due = utcnow() + timedelta(hours=due_hours)
                if existing.due_at is None or due < existing.due_at:
                    existing.due_at = due
                outcome = "escalated"
                note = f"Priority raised from {previous.value} to {priority.value}. {note}"
                self.audit.record(
                    actor=None,
                    action="ticket.escalated",
                    entity_type="maintenance_ticket",
                    entity_id=existing.id,
                    changes={
                        "priority": {"from": previous.value, "to": priority.value},
                        "health_assessment_id": assessment_id,
                        "origin": origin,
                    },
                )
                self.notifications.notify(
                    self.notifications.maintenance_staff(),
                    type=NotificationType.RISK_ALERT,
                    title=f"{machine.asset_tag}: escalated to {condition}",
                    message=(
                        f"Ticket #{existing.id} raised to {priority.value} priority. {evidence}"
                    ),
                    severity=severity,
                    machine_id=machine.id,
                    ticket_id=existing.id,
                )
            self._log(existing, ActivityType.SYSTEM, note, None)
            return AutoTicketOut(
                action=outcome,  # type: ignore[arg-type]
                ticket_id=existing.id,
                priority=existing.priority.value,
                status=existing.status.value,
            )

        ticket = self.tickets.add(
            MaintenanceTicket(
                machine_id=machine.id,
                title=f"{condition.capitalize()} detected on {machine.asset_tag}"[:200],
                description=f"{action}\n\nEvidence: {evidence}\n\n"
                f"Opened automatically from {origin}.",
                priority=priority,
                source=TicketSource.AUTOMATIC,
                health_assessment_id=assessment_id,
                due_at=utcnow() + timedelta(hours=due_hours),
            )
        )
        self._log(ticket, ActivityType.SYSTEM, f"Opened automatically. {evidence}", None)
        self.audit.record(
            actor=None,
            action="ticket.created",
            entity_type="maintenance_ticket",
            entity_id=ticket.id,
            changes={
                "machine_id": machine.id,
                "priority": priority,
                "source": TicketSource.AUTOMATIC,
                "health_assessment_id": assessment_id,
                "condition": condition,
                "origin": origin,
            },
        )
        self.notifications.notify(
            self.notifications.maintenance_staff(),
            type=NotificationType.TICKET_CREATED,
            title=f"{machine.asset_tag}: {condition}, ticket #{ticket.id} opened",
            message=f"{action} {evidence}",
            severity=severity,
            machine_id=machine.id,
            ticket_id=ticket.id,
        )
        return AutoTicketOut(
            action="created",
            ticket_id=ticket.id,
            priority=ticket.priority.value,
            status=TicketStatus.OPEN.value,
        )

    # --- schedules ---

    def get_schedule(self, schedule_id: int) -> MaintenanceSchedule:
        schedule = self.schedules.get(schedule_id)
        if schedule is None:
            raise NotFoundError("Maintenance schedule not found.")
        return schedule

    def search_schedules(
        self, params: PageParams, **filters: Any
    ) -> tuple[Sequence[MaintenanceSchedule], int]:
        return self.schedules.search(params, **filters)

    def create_schedule(self, data: ScheduleCreate, actor: User) -> MaintenanceSchedule:
        machine = self._machine(data.machine_id)
        schedule = self.schedules.add(
            MaintenanceSchedule(**data.model_dump(), created_by_id=actor.id)
        )
        self.audit.record(
            actor=actor,
            action="schedule.created",
            entity_type="maintenance_schedule",
            entity_id=schedule.id,
            changes={
                "machine_id": machine.id,
                "next_due_at": schedule.next_due_at,
                "interval_days": schedule.interval_days,
            },
        )
        self.session.commit()
        self.session.refresh(schedule)
        return schedule

    def update_schedule(
        self, schedule_id: int, data: ScheduleUpdate, actor: User
    ) -> MaintenanceSchedule:
        schedule = self.get_schedule(schedule_id)
        changes = data.model_dump(exclude_unset=True)
        for required in ("title", "schedule_type", "next_due_at", "is_active"):
            if required in changes and changes[required] is None:
                raise InvalidInputError(f"{required} cannot be null.")
        before = {key: getattr(schedule, key) for key in changes}
        for key, value in changes.items():
            setattr(schedule, key, value)
        changed = diff(before, changes)
        if changed:
            self.audit.record(
                actor=actor,
                action="schedule.updated",
                entity_type="maintenance_schedule",
                entity_id=schedule.id,
                changes=changed,
            )
            self.session.commit()
        return schedule

    def complete_schedule(
        self, schedule_id: int, data: ScheduleComplete, actor: User
    ) -> MaintenanceSchedule:
        """Record that scheduled work was done.

        A recurring schedule moves to its next due date; a one-off is retired.
        """
        schedule = self.get_schedule(schedule_id)
        if not schedule.is_active:
            raise ConflictError("This schedule is no longer active.")
        completed_at = data.completed_at or utcnow()
        if completed_at > utcnow() + timedelta(minutes=5):
            raise InvalidInputError("completed_at cannot be in the future.")
        previous_due = schedule.next_due_at
        schedule.last_completed_at = completed_at
        if schedule.interval_days:
            schedule.next_due_at = completed_at + timedelta(days=schedule.interval_days)
        else:
            schedule.is_active = False
        self.audit.record(
            actor=actor,
            action="schedule.completed",
            entity_type="maintenance_schedule",
            entity_id=schedule.id,
            changes={
                "completed_at": completed_at,
                "note": data.note,
                "next_due_at": {"from": previous_due, "to": schedule.next_due_at},
                "is_active": schedule.is_active,
            },
        )
        self.session.commit()
        return schedule


def _severity(risk: RiskLevel) -> NotificationSeverity:
    return (
        NotificationSeverity.CRITICAL
        if risk is RiskLevel.CRITICAL
        else NotificationSeverity.WARNING
    )
