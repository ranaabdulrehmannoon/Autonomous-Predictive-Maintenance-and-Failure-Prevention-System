"""Repositories for predictions, health assessments, maintenance, notifications, audit."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, ClassVar, TypeVar

from sqlalchemy import Select, case, func, select, update
from sqlalchemy.orm import selectinload

from predmaint_api.db.enums import (
    ACTIVE_TICKET_STATUSES,
    RiskLevel,
    TicketPriority,
    TicketSource,
    TicketStatus,
)
from predmaint_api.db.models import (
    AnomalyEvent,
    AuditLog,
    FailurePrediction,
    MachineHealthAssessment,
    MaintenanceActivity,
    MaintenanceSchedule,
    MaintenanceTicket,
    Notification,
    RulPrediction,
)
from predmaint_api.repositories.base import Repository, SortColumns, apply_sort, paginate
from predmaint_api.schemas.common import PageParams

P = TypeVar("P", FailurePrediction, AnomalyEvent, RulPrediction)


class PredictionRepository(Repository):
    """History of the three model outputs and of health assessments."""

    def add(self, row: Any) -> Any:
        self.session.add(row)
        self.session.flush()
        return row

    def _history(
        self,
        model: type[P],
        params: PageParams,
        sortable: dict[str, Any],
        *,
        machine_id: int | None,
        created_from: datetime | None,
        created_to: datetime | None,
        extra: Sequence[Any],
        sort: str | None,
    ) -> tuple[Sequence[P], int]:
        statement: Select[P] = select(model)
        if machine_id is not None:
            statement = statement.where(model.machine_id == machine_id)
        if created_from is not None:
            statement = statement.where(model.created_at >= created_from)
        if created_to is not None:
            statement = statement.where(model.created_at <= created_to)
        for condition in extra:
            statement = statement.where(condition)
        statement = apply_sort(
            statement,
            sort,
            {"created_at": model.created_at, **sortable},
            default="-created_at",
            tiebreak=model.id,
        )
        return paginate(self.session, statement, params)

    def failure_history(
        self,
        params: PageParams,
        *,
        machine_id: int | None = None,
        risk_level: RiskLevel | None = None,
        is_failure_predicted: bool | None = None,
        created_from: datetime | None = None,
        created_to: datetime | None = None,
        sort: str | None = None,
    ) -> tuple[Sequence[FailurePrediction], int]:
        extra = []
        if risk_level is not None:
            extra.append(FailurePrediction.risk_level == risk_level)
        if is_failure_predicted is not None:
            extra.append(FailurePrediction.is_failure_predicted == is_failure_predicted)
        return self._history(
            FailurePrediction,
            params,
            {"failure_probability": FailurePrediction.failure_probability},
            machine_id=machine_id,
            created_from=created_from,
            created_to=created_to,
            extra=extra,
            sort=sort,
        )

    def anomaly_history(
        self,
        params: PageParams,
        *,
        machine_id: int | None = None,
        is_anomaly: bool | None = None,
        created_from: datetime | None = None,
        created_to: datetime | None = None,
        sort: str | None = None,
    ) -> tuple[Sequence[AnomalyEvent], int]:
        extra = [AnomalyEvent.is_anomaly == is_anomaly] if is_anomaly is not None else []
        return self._history(
            AnomalyEvent,
            params,
            {"anomaly_score": AnomalyEvent.anomaly_score},
            machine_id=machine_id,
            created_from=created_from,
            created_to=created_to,
            extra=extra,
            sort=sort,
        )

    def rul_history(
        self,
        params: PageParams,
        *,
        machine_id: int | None = None,
        risk_level: RiskLevel | None = None,
        created_from: datetime | None = None,
        created_to: datetime | None = None,
        sort: str | None = None,
    ) -> tuple[Sequence[RulPrediction], int]:
        extra = [RulPrediction.risk_level == risk_level] if risk_level is not None else []
        return self._history(
            RulPrediction,
            params,
            {"predicted_rul_cycles": RulPrediction.predicted_rul_cycles},
            machine_id=machine_id,
            created_from=created_from,
            created_to=created_to,
            extra=extra,
            sort=sort,
        )

    def get_assessment(self, assessment_id: int) -> MachineHealthAssessment | None:
        statement = (
            select(MachineHealthAssessment)
            .where(MachineHealthAssessment.id == assessment_id)
            .options(*_ASSESSMENT_CHILDREN)
        )
        return self.session.scalar(statement)

    def health_history(
        self,
        params: PageParams,
        *,
        machine_id: int,
        risk_level: RiskLevel | None = None,
        assessed_from: datetime | None = None,
        assessed_to: datetime | None = None,
        sort: str | None = None,
    ) -> tuple[Sequence[MachineHealthAssessment], int]:
        # selectinload: three extra queries for the whole page instead of
        # three per assessment.
        statement = (
            select(MachineHealthAssessment)
            .where(MachineHealthAssessment.machine_id == machine_id)
            .options(*_ASSESSMENT_CHILDREN)
        )
        if risk_level is not None:
            statement = statement.where(MachineHealthAssessment.overall_risk_level == risk_level)
        if assessed_from is not None:
            statement = statement.where(MachineHealthAssessment.assessed_at >= assessed_from)
        if assessed_to is not None:
            statement = statement.where(MachineHealthAssessment.assessed_at <= assessed_to)
        statement = apply_sort(
            statement,
            sort,
            {"assessed_at": MachineHealthAssessment.assessed_at},
            default="-assessed_at",
            tiebreak=MachineHealthAssessment.id,
        )
        return paginate(self.session, statement, params)


_ASSESSMENT_CHILDREN = (
    selectinload(MachineHealthAssessment.failure_prediction),
    selectinload(MachineHealthAssessment.anomaly_event),
    selectinload(MachineHealthAssessment.rul_prediction),
)


class TicketRepository(Repository):
    SORTABLE: ClassVar[SortColumns] = {
        "created_at": MaintenanceTicket.created_at,
        "updated_at": MaintenanceTicket.updated_at,
        "due_at": MaintenanceTicket.due_at,
        "title": MaintenanceTicket.title,
        # Sort by severity, not alphabetically.
        "priority": case(
            {"low": 0, "medium": 1, "high": 2, "critical": 3}, value=MaintenanceTicket.priority
        ),
        "status": MaintenanceTicket.status,
    }

    def get(self, ticket_id: int, *, for_update: bool = False) -> MaintenanceTicket | None:
        statement = select(MaintenanceTicket).where(MaintenanceTicket.id == ticket_id)
        if for_update:
            statement = statement.with_for_update(of=MaintenanceTicket)
        return self.session.scalar(statement)

    def add(self, ticket: MaintenanceTicket) -> MaintenanceTicket:
        self.session.add(ticket)
        self.session.flush()
        return ticket

    def active_automatic(self, machine_id: int) -> MaintenanceTicket | None:
        statement = select(MaintenanceTicket).where(
            MaintenanceTicket.machine_id == machine_id,
            MaintenanceTicket.source == TicketSource.AUTOMATIC,
            MaintenanceTicket.status.in_(ACTIVE_TICKET_STATUSES),
        )
        return self.session.scalar(statement)

    def search(
        self,
        params: PageParams,
        *,
        machine_id: int | None = None,
        status: TicketStatus | None = None,
        priority: TicketPriority | None = None,
        source: TicketSource | None = None,
        assigned_to_id: int | None = None,
        unassigned: bool | None = None,
        overdue: bool | None = None,
        active: bool | None = None,
        sort: str | None = None,
    ) -> tuple[Sequence[MaintenanceTicket], int]:
        statement = select(MaintenanceTicket)
        if machine_id is not None:
            statement = statement.where(MaintenanceTicket.machine_id == machine_id)
        if status is not None:
            statement = statement.where(MaintenanceTicket.status == status)
        if priority is not None:
            statement = statement.where(MaintenanceTicket.priority == priority)
        if source is not None:
            statement = statement.where(MaintenanceTicket.source == source)
        if assigned_to_id is not None:
            statement = statement.where(MaintenanceTicket.assigned_to_id == assigned_to_id)
        if unassigned:
            statement = statement.where(MaintenanceTicket.assigned_to_id.is_(None))
        is_active = MaintenanceTicket.status.in_(ACTIVE_TICKET_STATUSES)
        if active is not None:
            statement = statement.where(is_active if active else ~is_active)
        if overdue is not None:
            # coalesce: a ticket without a due date is never overdue.
            late = func.coalesce(is_active & (MaintenanceTicket.due_at < datetime.now(UTC)), False)
            statement = statement.where(late if overdue else ~late)
        statement = apply_sort(
            statement, sort, self.SORTABLE, default="-created_at", tiebreak=MaintenanceTicket.id
        )
        return paginate(self.session, statement, params)

    def add_activity(self, activity: MaintenanceActivity) -> MaintenanceActivity:
        self.session.add(activity)
        self.session.flush()
        return activity

    def activities(self, ticket_id: int) -> Sequence[MaintenanceActivity]:
        statement = (
            select(MaintenanceActivity)
            .where(MaintenanceActivity.ticket_id == ticket_id)
            .order_by(MaintenanceActivity.performed_at, MaintenanceActivity.id)
        )
        return self.session.scalars(statement).all()


class ScheduleRepository(Repository):
    SORTABLE: ClassVar[SortColumns] = {
        "next_due_at": MaintenanceSchedule.next_due_at,
        "created_at": MaintenanceSchedule.created_at,
        "title": MaintenanceSchedule.title,
    }

    def get(self, schedule_id: int) -> MaintenanceSchedule | None:
        return self.session.get(MaintenanceSchedule, schedule_id)

    def add(self, schedule: MaintenanceSchedule) -> MaintenanceSchedule:
        self.session.add(schedule)
        self.session.flush()
        return schedule

    def search(
        self,
        params: PageParams,
        *,
        machine_id: int | None = None,
        is_active: bool | None = None,
        due_before: datetime | None = None,
        sort: str | None = None,
    ) -> tuple[Sequence[MaintenanceSchedule], int]:
        statement = select(MaintenanceSchedule)
        if machine_id is not None:
            statement = statement.where(MaintenanceSchedule.machine_id == machine_id)
        if is_active is not None:
            statement = statement.where(MaintenanceSchedule.is_active == is_active)
        if due_before is not None:
            statement = statement.where(MaintenanceSchedule.next_due_at <= due_before)
        statement = apply_sort(
            statement, sort, self.SORTABLE, default="next_due_at", tiebreak=MaintenanceSchedule.id
        )
        return paginate(self.session, statement, params)


class NotificationRepository(Repository):
    def add_all(self, notifications: list[Notification]) -> None:
        self.session.add_all(notifications)
        self.session.flush()

    def get_for_user(self, notification_id: int, user_id: int) -> Notification | None:
        return self.session.scalar(
            select(Notification).where(
                Notification.id == notification_id, Notification.user_id == user_id
            )
        )

    def search(
        self, params: PageParams, *, user_id: int, unread_only: bool = False
    ) -> tuple[Sequence[Notification], int]:
        statement = select(Notification).where(Notification.user_id == user_id)
        if unread_only:
            statement = statement.where(~Notification.is_read)
        statement = statement.order_by(Notification.created_at.desc(), Notification.id.desc())
        return paginate(self.session, statement, params)

    def unread_count(self, user_id: int) -> int:
        statement = (
            select(func.count())
            .select_from(Notification)
            .where(Notification.user_id == user_id, ~Notification.is_read)
        )
        return int(self.session.scalar(statement) or 0)

    def mark_all_read(self, user_id: int) -> int:
        result = self.session.execute(
            update(Notification)
            .where(Notification.user_id == user_id, ~Notification.is_read)
            .values(is_read=True, read_at=func.now())
        )
        return int(result.rowcount or 0)  # type: ignore[attr-defined]


class AuditRepository(Repository):
    def add(self, entry: AuditLog) -> None:
        self.session.add(entry)

    def search(
        self,
        params: PageParams,
        *,
        entity_type: str | None = None,
        entity_id: int | None = None,
        actor_id: int | None = None,
        action: str | None = None,
        created_from: datetime | None = None,
        created_to: datetime | None = None,
        ascending: bool = False,
    ) -> tuple[Sequence[AuditLog], int]:
        statement = select(AuditLog)
        if entity_type is not None:
            statement = statement.where(AuditLog.entity_type == entity_type)
        if entity_id is not None:
            statement = statement.where(AuditLog.entity_id == entity_id)
        if actor_id is not None:
            statement = statement.where(AuditLog.actor_id == actor_id)
        if action is not None:
            statement = statement.where(AuditLog.action == action)
        if created_from is not None:
            statement = statement.where(AuditLog.created_at >= created_from)
        if created_to is not None:
            statement = statement.where(AuditLog.created_at <= created_to)
        order = (
            (AuditLog.created_at.asc(), AuditLog.id.asc())
            if ascending
            else (AuditLog.created_at.desc(), AuditLog.id.desc())
        )
        return paginate(self.session, statement.order_by(*order), params)
