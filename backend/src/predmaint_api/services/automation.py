"""Maintenance automation: event outbox, signed delivery, and workflow use cases.

How the pieces fit
------------------
1. **Outbox.** When a machine event of a configured type is stored, an
   ``automation_outbox`` row is added in the same transaction (a
   ``before_flush`` hook), so nothing is announced that was rolled back and
   nothing stored is forgotten if the process stops.
2. **Delivery.** :class:`OutboxDispatcher` posts pending rows to the workflow
   engine's webhook, signed with HMAC-SHA256, and retries failures with
   exponential backoff. Delivery is *at least once*.
3. **Use cases.** The workflow engine calls back through the automation
   endpoints (:class:`AutomationService`) to read machine context, open tickets,
   recommend inspections, plan maintenance, claim reminders and fetch reports.
   Every write is keyed by an idempotency key and recorded as an
   :class:`AutomationRun`, so a redelivered event or a retried request never
   acts twice.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import random
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, cast

import httpx
from psycopg.errors import UniqueViolation
from sqlalchemy import case, event, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from predmaint_api import __version__
from predmaint_api.config import ApiSettings
from predmaint_api.db.enums import (
    ACTIVE_TICKET_STATUSES,
    AutomationRunStatus,
    EventType,
    NotificationSeverity,
    NotificationType,
    OutboxStatus,
    RiskLevel,
    ScheduleOrigin,
    ScheduleType,
    TicketPriority,
    UserRole,
)
from predmaint_api.db.models import (
    AnomalyEvent,
    AutomationOutbox,
    AutomationRun,
    Machine,
    MachineEvent,
    MachineHealthAssessment,
    MachineMonitorState,
    MaintenanceActivity,
    MaintenanceSchedule,
    MaintenanceTicket,
    RulPrediction,
    User,
)
from predmaint_api.errors import ConflictError, NotFoundError
from predmaint_api.metrics import AUTOMATION_DELIVERIES
from predmaint_api.repositories.base import paginate
from predmaint_api.schemas.common import PageParams
from predmaint_api.services.base import (
    AuditService,
    NotificationService,
    RequestContext,
    _jsonable,
    utcnow,
)
from predmaint_api.services.maintenance import MaintenanceService

logger = logging.getLogger(__name__)

SIGNATURE_HEADER = "X-PredMaint-Signature"
TIMESTAMP_HEADER = "X-PredMaint-Timestamp"
DELIVERY_HEADER = "X-PredMaint-Delivery"
EVENT_HEADER = "X-PredMaint-Event"
PAYLOAD_SCHEMA = "predmaint.machine_event.v1"
SIGNATURE_TOLERANCE_SECONDS = 300
REMINDER_RECLAIM_AFTER = timedelta(minutes=15)
"""A claimed reminder that was never confirmed is offered again after this long."""
DATA_NOTE = (
    "Generated from the PredMaint database. Risk levels and anomalies are model outputs "
    "(models trained on synthetic AI4I and simulated C-MAPSS data), not measurements."
)
RUL_NOTE = (
    "Predicted remaining useful life is a model estimate in operating cycles, "
    "not a guaranteed failure date."
)


# --- signing --------------------------------------------------------------------------


def sign_payload(secret: str, timestamp: int, body: bytes) -> str:
    """Signature of a delivery: ``v1=<hex HMAC-SHA256 of "<timestamp>.<body>">``.

    Binding the timestamp into the signature lets receivers reject replays of
    old deliveries without trusting an unsigned header.
    """
    digest = hmac.new(
        secret.encode("utf-8"), f"{timestamp}.".encode() + body, hashlib.sha256
    ).hexdigest()
    return f"v1={digest}"


def verify_signature(
    secret: str,
    timestamp: str | None,
    body: bytes,
    signature: str | None,
    *,
    now: float | None = None,
    tolerance_seconds: int = SIGNATURE_TOLERANCE_SECONDS,
) -> bool:
    """Check a signature the way receivers should: constant time, fresh timestamp."""
    if not timestamp or not signature:
        return False
    try:
        sent_at = int(timestamp)
    except ValueError:
        return False
    if abs((now if now is not None else time.time()) - sent_at) > tolerance_seconds:
        return False
    return hmac.compare_digest(sign_payload(secret, sent_at, body), signature)


# --- outbox ---------------------------------------------------------------------------


QUEUED_KEY = "automation_outbox_queued"


def attach_automation_outbox(
    factory: sessionmaker[Session],
    settings: ApiSettings,
    on_committed: Callable[[], None] | None = None,
) -> None:
    """Queue configured machine events for delivery, in the transaction that creates them.

    ``on_committed`` is called after a transaction that queued something
    commits, so the dispatcher can deliver at once instead of at its next poll.
    """
    if not settings.automation_enabled:
        return
    wanted = frozenset(settings.automation_event_types)

    def queue_for_delivery(session: Session, _context: object, _instances: object) -> None:
        for obj in list(session.new):
            if isinstance(obj, MachineEvent) and obj.event_type in wanted:
                session.add(AutomationOutbox(event=obj, attempts=0))
                session.info[QUEUED_KEY] = True

    def committed(session: Session) -> None:
        if session.info.pop(QUEUED_KEY, False) and on_committed is not None:
            on_committed()

    def rolled_back(session: Session) -> None:
        session.info.pop(QUEUED_KEY, None)

    event.listen(factory, "before_flush", queue_for_delivery)
    event.listen(factory, "after_commit", committed)
    event.listen(factory, "after_soft_rollback", lambda session, _previous: rolled_back(session))


def delivery_payload(row: AutomationOutbox) -> dict[str, Any]:
    """The JSON body delivered for one outbox row."""
    machine_event = row.event
    machine = machine_event.machine
    return {
        "schema": PAYLOAD_SCHEMA,
        "delivery_id": row.id,
        "attempt": row.attempts,
        "event": {
            "id": machine_event.id,
            "type": machine_event.event_type.value,
            "severity": machine_event.severity.value,
            "title": machine_event.title,
            "message": machine_event.message,
            "payload": machine_event.payload,
            "health_assessment_id": machine_event.health_assessment_id,
            "sensor_reading_id": machine_event.sensor_reading_id,
            "created_at": machine_event.created_at.isoformat(),
        },
        "machine": {
            "id": machine.id,
            "asset_tag": machine.asset_tag,
            "name": machine.name,
            "criticality": machine.criticality.value,
            "current_risk_level": (
                machine.current_risk_level.value if machine.current_risk_level else None
            ),
            "is_active": machine.is_active,
        },
    }


@dataclass
class DeliveryReport:
    attempted: int = 0
    delivered: int = 0
    retrying: int = 0
    dead: int = 0


class OutboxDispatcher:
    """Delivers pending outbox rows to the workflow engine.

    Safe to run in several processes at once: each row is claimed with
    ``FOR UPDATE SKIP LOCKED`` and processed in its own transaction.
    """

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: ApiSettings,
        *,
        client: httpx.Client | None = None,
        clock: Callable[[], float] = time.time,
        rng: random.Random | None = None,
    ) -> None:
        self._factory = session_factory
        self._settings = settings
        self._client = client
        self._owns_client = client is None
        self._clock = clock
        self._rng = rng or random.Random()  # noqa: S311 - jitter, not security
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None

    def bind(self, loop: asyncio.AbstractEventLoop | None) -> asyncio.Event | None:
        """Attach to the event loop the delivery task runs on (None to detach)."""
        self._loop = loop
        self._wake = asyncio.Event() if loop is not None else None
        return self._wake

    def wake(self) -> None:
        """Ask for an immediate delivery pass. Safe to call from any thread."""
        loop, wake = self._loop, self._wake
        if loop is not None and wake is not None and not loop.is_closed():
            loop.call_soon_threadsafe(wake.set)

    def close(self) -> None:
        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None

    def backoff_seconds(self, attempts: int) -> float:
        """Delay before the next attempt: exponential, capped, with +/-20 % jitter."""
        settings = self._settings
        delay = settings.automation_retry_base_seconds * float(2 ** max(0, attempts - 1))
        delay = min(settings.automation_retry_max_seconds, delay)
        return min(settings.automation_retry_max_seconds, delay * self._rng.uniform(0.8, 1.2))

    def deliver_due(self, limit: int = 50) -> DeliveryReport:
        """Attempt up to ``limit`` due deliveries; return what happened."""
        report = DeliveryReport()
        if not self._settings.automation_delivery_configured:
            return report
        for _ in range(limit):
            with self._factory() as session:
                row = session.scalars(
                    select(AutomationOutbox)
                    .where(
                        AutomationOutbox.status == OutboxStatus.PENDING,
                        AutomationOutbox.next_attempt_at <= utcnow(),
                    )
                    .order_by(AutomationOutbox.next_attempt_at, AutomationOutbox.id)
                    .limit(1)
                    .with_for_update(skip_locked=True, of=AutomationOutbox)
                ).first()
                if row is None:
                    break
                self._attempt(row, report)
                session.commit()
        return report

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(follow_redirects=False)
        return self._client

    def _attempt(self, row: AutomationOutbox, report: DeliveryReport) -> None:
        settings = self._settings
        assert settings.automation_webhook_url and settings.automation_webhook_secret
        row.attempts += 1
        report.attempted += 1
        body = json.dumps(
            delivery_payload(row), separators=(",", ":"), sort_keys=True, default=str
        ).encode("utf-8")
        timestamp = int(self._clock())
        headers = {
            "Content-Type": "application/json",
            "User-Agent": f"predmaint-api/{__version__}",
            SIGNATURE_HEADER: sign_payload(
                settings.automation_webhook_secret.get_secret_value(), timestamp, body
            ),
            TIMESTAMP_HEADER: str(timestamp),
            DELIVERY_HEADER: str(row.id),
            EVENT_HEADER: row.event.event_type.value,
        }
        status_code: int | None = None
        error: str | None = None
        try:
            response = self._http().post(
                settings.automation_webhook_url,
                content=body,
                headers=headers,
                timeout=settings.automation_delivery_timeout_seconds,
            )
            status_code = response.status_code
            if 200 <= status_code < 300:
                row.status = OutboxStatus.DELIVERED
                row.delivered_at = utcnow()
                row.last_status_code = status_code
                row.last_error = None
                report.delivered += 1
                AUTOMATION_DELIVERIES.labels("delivered").inc()
                return
            error = f"HTTP {status_code}: {response.text[:500]}"
        except httpx.HTTPError as exc:
            error = f"{type(exc).__name__}: {exc}"[:1000]
        row.last_status_code = status_code
        row.last_error = error
        if row.attempts >= settings.automation_max_attempts:
            row.status = OutboxStatus.DEAD
            report.dead += 1
            AUTOMATION_DELIVERIES.labels("dead").inc()
            logger.error(
                "Automation delivery gave up",
                extra={"outbox_id": row.id, "event_id": row.event_id, "error": error},
            )
            return
        delay = self.backoff_seconds(row.attempts)
        row.next_attempt_at = utcnow() + timedelta(seconds=delay)
        report.retrying += 1
        AUTOMATION_DELIVERIES.labels("retry").inc()
        logger.warning(
            "Automation delivery failed; will retry",
            extra={
                "outbox_id": row.id,
                "event_id": row.event_id,
                "attempt": row.attempts,
                "retry_in_seconds": round(delay, 1),
                "error": error,
            },
        )


async def run_dispatcher(
    dispatcher: OutboxDispatcher, interval_seconds: float, stop: asyncio.Event
) -> None:
    """Deliver due events until ``stop`` is set. Runs on the API's event loop.

    Wakes immediately when a transaction queues events (see
    :func:`attach_automation_outbox`), and otherwise every ``interval_seconds``
    to pick up retries that have come due and rows queued by other processes.
    """
    wake = dispatcher.bind(asyncio.get_running_loop())
    assert wake is not None
    try:
        while not stop.is_set():
            wake.clear()
            busy = False
            try:
                report = await asyncio.to_thread(dispatcher.deliver_due)
                busy = report.attempted >= 50
            except Exception:
                logger.exception("Automation delivery loop error")
            if busy:
                continue
            waiters = {asyncio.ensure_future(stop.wait()), asyncio.ensure_future(wake.wait())}
            _, pending = await asyncio.wait(
                waiters, timeout=interval_seconds, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
    finally:
        dispatcher.bind(None)


# --- presentation helpers -------------------------------------------------------------


def _user_brief(user: User | None) -> dict[str, Any] | None:
    return None if user is None else {"id": user.id, "full_name": user.full_name}


def _machine_brief(machine: Machine) -> dict[str, Any]:
    return {
        "id": machine.id,
        "asset_tag": machine.asset_tag,
        "name": machine.name,
        "criticality": machine.criticality.value,
    }


def _ticket_brief(ticket: MaintenanceTicket) -> dict[str, Any]:
    return {
        "id": ticket.id,
        "title": ticket.title,
        "priority": ticket.priority.value,
        "status": ticket.status.value,
        "source": ticket.source.value,
        "due_at": ticket.due_at.isoformat() if ticket.due_at else None,
        "assigned_to": _user_brief(ticket.assigned_to),
    }


def _schedule_brief(schedule: MaintenanceSchedule) -> dict[str, Any]:
    return {
        "id": schedule.id,
        "title": schedule.title,
        "schedule_type": schedule.schedule_type.value,
        "origin": schedule.origin.value,
        "next_due_at": schedule.next_due_at.isoformat(),
        "assigned_to": _user_brief(schedule.assigned_to),
    }


def _severity_for_priority(priority: TicketPriority) -> NotificationSeverity:
    return (
        NotificationSeverity.CRITICAL
        if priority is TicketPriority.CRITICAL
        else NotificationSeverity.WARNING
    )


@dataclass(frozen=True)
class RunRef:
    """Who is asking: the idempotency key and the workflow execution behind a request."""

    key: str
    workflow: str
    execution_id: str | None = None
    event_id: int | None = None
    machine_id: int | None = None


@dataclass
class PlanDecision:
    machine: dict[str, Any]
    risk_level: str
    target_due_at: datetime | None
    basis: list[str]
    outcome: str
    rul_cycles: float | None = None
    schedule: dict[str, Any] | None = None
    ticket: dict[str, Any] | None = None
    previous_due_at: datetime | None = None

    def as_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))  # type: ignore[no-any-return]


# --- use cases --------------------------------------------------------------------------


class AutomationService:
    """What the workflow engine may do. Every write method commits once."""

    def __init__(self, session: Session, settings: ApiSettings, context: RequestContext) -> None:
        self.session = session
        self.settings = settings
        self.policy = settings.automation_policy
        self.maintenance = MaintenanceService(session, settings, context)
        self.audit = AuditService(session, context)
        self.notifications = NotificationService(session)

    # --- reading ---

    def policy_view(self) -> dict[str, Any]:
        return {
            "ticket_mode": self.settings.automation_ticket_mode,
            "event_types": [t.value for t in self.settings.automation_event_types],
            **self.policy.model_dump(mode="json"),
        }

    def machine_context(
        self, machine_id: int, assessment_id: int | None, event_id: int | None = None
    ) -> dict[str, Any]:
        """A machine with the stored model results the automation should act on.

        With ``event_id``, also the runs already recorded for that event, so a
        workflow can tell a redelivery (finish what it started, for example a
        notification that failed) from a new event about a known condition.
        """
        machine = self.session.get(Machine, machine_id)
        if machine is None:
            raise NotFoundError("Machine not found.")
        assessment = None
        if assessment_id is not None:
            assessment = self.session.get(MachineHealthAssessment, assessment_id)
            if assessment is None or assessment.machine_id != machine.id:
                raise NotFoundError("Health assessment not found for this machine.")
        else:
            assessment = self.session.scalars(
                select(MachineHealthAssessment)
                .where(MachineHealthAssessment.machine_id == machine.id)
                .order_by(MachineHealthAssessment.assessed_at.desc())
                .limit(1)
            ).first()
        tickets = self.session.scalars(
            select(MaintenanceTicket)
            .where(
                MaintenanceTicket.machine_id == machine.id,
                MaintenanceTicket.status.in_(ACTIVE_TICKET_STATUSES),
            )
            .order_by(MaintenanceTicket.created_at)
        ).all()
        schedules = self._active_schedules(machine.id)
        event_runs = (
            self.session.scalars(
                select(AutomationRun)
                .where(AutomationRun.event_id == event_id)
                .order_by(AutomationRun.id)
            ).all()
            if event_id is not None
            else []
        )
        return {
            "event_runs": [
                {
                    "idempotency_key": run.idempotency_key,
                    "status": run.status.value,
                    "action": run.action,
                    "notified": run.notified,
                }
                for run in event_runs
            ],
            "machine": {
                **_machine_brief(machine),
                "is_active": machine.is_active,
                "current_risk_level": (
                    machine.current_risk_level.value if machine.current_risk_level else None
                ),
                "last_assessed_at": machine.last_assessed_at,
                "monitoring_profile": machine.machine_type.monitoring_profile.value,
            },
            "assessment": _assessment_view(assessment) if assessment else None,
            "active_tickets": [_ticket_brief(t) for t in tickets],
            "active_schedules": [_schedule_brief(s) for s in schedules],
            "generated_at": utcnow(),
        }

    def _active_schedules(self, machine_id: int) -> Sequence[MaintenanceSchedule]:
        return self.session.scalars(
            select(MaintenanceSchedule)
            .where(MaintenanceSchedule.machine_id == machine_id, MaintenanceSchedule.is_active)
            .order_by(MaintenanceSchedule.next_due_at)
        ).all()

    # --- idempotency ---

    def _find_run(self, key: str, *, for_update: bool = False) -> AutomationRun | None:
        statement = select(AutomationRun).where(AutomationRun.idempotency_key == key)
        if for_update:
            statement = statement.with_for_update()
        return self.session.scalars(statement).first()

    @staticmethod
    def _replay(run: AutomationRun) -> dict[str, Any]:
        return {**run.result, "duplicate": True, "run_id": run.id, "notified": run.notified}

    def _run_once(self, ref: RunRef, work: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Do ``work`` once per idempotency key, recording the outcome.

        A key that already succeeded returns the stored result (``duplicate``)
        without acting. A key that failed before is attempted again.
        """
        existing = self._find_run(ref.key)
        if existing is not None and existing.status in (
            AutomationRunStatus.SUCCEEDED,
            AutomationRunStatus.SKIPPED,
        ):
            return self._replay(existing)
        if ref.machine_id is not None:
            # Lock the machine before inserting the run: the run's foreign key
            # takes a share lock on the machine row, and upgrading that to the
            # row lock later would deadlock concurrent requests for one machine.
            machine = self.session.scalars(
                select(Machine).where(Machine.id == ref.machine_id).with_for_update(of=Machine)
            ).first()
            if machine is None:
                self.session.rollback()
                raise NotFoundError("Machine not found.")
        try:
            if existing is None:
                run = AutomationRun(
                    idempotency_key=ref.key,
                    workflow=ref.workflow,
                    execution_id=ref.execution_id,
                    event_id=ref.event_id,
                    machine_id=ref.machine_id,
                    status=AutomationRunStatus.PENDING,
                    attempts=1,
                    result={},
                )
                self.session.add(run)
                # Blocks on, then fails against, a concurrent request with this key.
                self.session.flush()
            else:
                locked = self._find_run(ref.key, for_update=True)
                assert locked is not None
                run = locked
                run.attempts += 1
                run.execution_id = ref.execution_id or run.execution_id
                run.status = AutomationRunStatus.PENDING
            result = work()
            run.action = result["action"]
            run.status = (
                AutomationRunStatus.SKIPPED
                if result.get("changed") is False
                else AutomationRunStatus.SUCCEEDED
            )
            run.result = _jsonable(result)
            run.error = None
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            if not isinstance(exc.orig, UniqueViolation):
                self._record_failure(ref, exc)
                raise ConflictError("The change conflicts with the current data.") from None
            stored = self._find_run(ref.key)
            if stored is not None and stored.status in (
                AutomationRunStatus.SUCCEEDED,
                AutomationRunStatus.SKIPPED,
            ):
                return self._replay(stored)
            raise ConflictError(
                "A concurrent request is handling this automation step; retry later."
            ) from None
        except Exception as exc:
            self.session.rollback()
            self._record_failure(ref, exc)
            raise
        return {**run.result, "duplicate": False, "run_id": run.id, "notified": run.notified}

    def _record_failure(self, ref: RunRef, exc: Exception) -> None:
        """Keep a visible record of a failed attempt (its own transaction)."""
        message = f"{type(exc).__name__}: {exc}"[:2000]
        statement = (
            pg_insert(AutomationRun)
            .values(
                idempotency_key=ref.key,
                workflow=ref.workflow,
                execution_id=ref.execution_id,
                event_id=ref.event_id,
                machine_id=ref.machine_id,
                status=AutomationRunStatus.FAILED.value,
                attempts=1,
                result={},
                error=message,
            )
            .on_conflict_do_update(
                index_elements=[AutomationRun.idempotency_key],
                set_={
                    "status": AutomationRunStatus.FAILED.value,
                    "error": message,
                    "attempts": AutomationRun.attempts + 1,
                    "updated_at": func.now(),
                },
            )
        )
        try:
            self.session.execute(statement)
            self.session.commit()
        except Exception:  # pragma: no cover - the original error matters more
            self.session.rollback()
            logger.exception("Could not record failed automation run %s", ref.key)

    def _locked_machine(self, machine_id: int) -> Machine:
        machine = self.session.scalars(
            select(Machine).where(Machine.id == machine_id).with_for_update(of=Machine)
        ).first()
        if machine is None:
            raise NotFoundError("Machine not found.")
        if not machine.is_active:
            raise ConflictError(f"{machine.asset_tag} is deactivated; no automation applies.")
        return machine

    # --- engineer availability ---

    def least_loaded_engineer(self) -> tuple[User | None, int]:
        """The active engineer with the fewest open tickets and upcoming schedules.

        Availability is approximated by workload: there is no shift calendar.
        Falls back to administrators when no engineer exists.
        """
        horizon = utcnow() + timedelta(days=self.policy.planning.availability_horizon_days)
        for role in (UserRole.ENGINEER, UserRole.ADMIN):
            people = self.session.scalars(
                select(User).where(User.is_active, User.role == role).order_by(User.id)
            ).all()
            if not people:
                continue
            ids = [person.id for person in people]
            load: Counter[int] = Counter()
            for user_id, count in self.session.execute(
                select(MaintenanceTicket.assigned_to_id, func.count())
                .where(
                    MaintenanceTicket.assigned_to_id.in_(ids),
                    MaintenanceTicket.status.in_(ACTIVE_TICKET_STATUSES),
                )
                .group_by(MaintenanceTicket.assigned_to_id)
            ):
                if user_id is not None:
                    load[user_id] += count
            for user_id, count in self.session.execute(
                select(MaintenanceSchedule.assigned_to_id, func.count())
                .where(
                    MaintenanceSchedule.assigned_to_id.in_(ids),
                    MaintenanceSchedule.is_active,
                    MaintenanceSchedule.next_due_at <= horizon,
                )
                .group_by(MaintenanceSchedule.assigned_to_id)
            ):
                if user_id is not None:
                    load[user_id] += count
            chosen = min(people, key=lambda person: (load[person.id], person.id))
            return chosen, load[chosen.id]
        return None, 0

    # --- tickets ---

    def ticket(
        self,
        ref: RunRef,
        *,
        machine_id: int,
        priority: TicketPriority,
        risk_level: RiskLevel,
        condition: str,
        recommended_action: str,
        evidence: str,
        due_hours: int,
        assign: bool,
        assessment_id: int | None,
    ) -> dict[str, Any]:
        """Open, escalate or confirm the machine's automatic ticket (idempotent)."""

        def work() -> dict[str, Any]:
            machine = self._locked_machine(machine_id)
            origin = f"automation workflow '{ref.workflow}'"
            if ref.event_id is not None:
                origin += f" for event #{ref.event_id}"
            outcome = self.maintenance.automatic_ticket(
                machine,
                priority=priority,
                condition=condition,
                action=recommended_action,
                evidence=evidence,
                origin=origin,
                due_hours=due_hours,
                severity=_severity_for_priority(priority),
                assessment_id=assessment_id,
            )
            ticket = self.maintenance.get(outcome.ticket_id)
            assigned_now = False
            workload = None
            if assign and ticket.assigned_to_id is None:
                engineer, workload = self.least_loaded_engineer()
                if engineer is not None:
                    self.maintenance.assign_automatically(
                        ticket, engineer, f"automatic: lightest workload, {workload} open items"
                    )
                    assigned_now = True
            return {
                "action": outcome.action,
                "changed": outcome.action != "already_open" or assigned_now,
                "machine": _machine_brief(machine),
                "risk_level": risk_level.value,
                "ticket": _ticket_brief(ticket),
                "assigned_now": assigned_now,
                "assignee_workload": workload,
            }

        return self._run_once(ref, work)

    # --- inspections ---

    def inspection(
        self,
        ref: RunRef,
        *,
        machine_id: int,
        risk_level: RiskLevel,
        reason: str,
        due_in_days: int,
    ) -> dict[str, Any]:
        """Recommend an inspection unless one is already scheduled (idempotent)."""

        def work() -> dict[str, Any]:
            machine = self._locked_machine(machine_id)
            existing = self.session.scalars(
                select(MaintenanceSchedule).where(
                    MaintenanceSchedule.machine_id == machine.id,
                    MaintenanceSchedule.origin == ScheduleOrigin.RISK_INSPECTION,
                    MaintenanceSchedule.is_active,
                )
            ).first()
            if existing is not None:
                return {
                    "action": "already_scheduled",
                    "changed": False,
                    "machine": _machine_brief(machine),
                    "schedule": _schedule_brief(existing),
                }
            engineer, _ = self.least_loaded_engineer()
            schedule = MaintenanceSchedule(
                machine_id=machine.id,
                title=f"Inspection recommended: {risk_level.value} risk on {machine.asset_tag}"[
                    :200
                ],
                description=(
                    f"{reason}\n\nRecommended by the automation workflow '{ref.workflow}' "
                    "under the risk policy. A recommendation, not a confirmed fault."
                ),
                schedule_type=ScheduleType.INSPECTION,
                interval_days=None,
                next_due_at=utcnow() + timedelta(days=due_in_days),
                origin=ScheduleOrigin.RISK_INSPECTION,
                assigned_to_id=engineer.id if engineer else None,
                is_active=True,
            )
            self.session.add(schedule)
            self.session.flush()
            self.session.refresh(schedule)
            self.audit.record(
                actor=None,
                action="schedule.created",
                entity_type="maintenance_schedule",
                entity_id=schedule.id,
                changes={
                    "machine_id": machine.id,
                    "origin": schedule.origin,
                    "next_due_at": schedule.next_due_at,
                    "assigned_to_id": schedule.assigned_to_id,
                    "workflow": ref.workflow,
                    "event_id": ref.event_id,
                },
            )
            if engineer is not None:
                self.notifications.notify(
                    [engineer],
                    type=NotificationType.RISK_ALERT,
                    title=f"{machine.asset_tag}: inspection recommended",
                    message=f"{reason} Due {schedule.next_due_at:%Y-%m-%d}.",
                    severity=NotificationSeverity.WARNING,
                    machine_id=machine.id,
                )
            return {
                "action": "created",
                "machine": _machine_brief(machine),
                "schedule": _schedule_brief(schedule),
            }

        return self._run_once(ref, work)

    # --- free-form runs ---

    def record_run(
        self,
        ref: RunRef,
        *,
        status: AutomationRunStatus,
        action: str | None,
        detail: dict[str, Any],
        notified: bool | None,
        error: str | None,
    ) -> AutomationRun:
        """Create a run, or update the one with this key (details are merged).

        References to events or machines that do not exist (for example in a
        failure report about a bad request) are kept in the details instead.
        """
        missing: dict[str, int] = {}
        if ref.event_id is not None and self.session.get(MachineEvent, ref.event_id) is None:
            missing["event_id"] = ref.event_id
        if ref.machine_id is not None and self.session.get(Machine, ref.machine_id) is None:
            missing["machine_id"] = ref.machine_id
        if missing:
            ref = RunRef(
                ref.key,
                ref.workflow,
                ref.execution_id,
                None if "event_id" in missing else ref.event_id,
                None if "machine_id" in missing else ref.machine_id,
            )
            detail = {**detail, "unknown_references": missing}
        for _ in range(2):
            run = self._find_run(ref.key, for_update=True)
            if run is None:
                run = AutomationRun(
                    idempotency_key=ref.key,
                    workflow=ref.workflow,
                    execution_id=ref.execution_id,
                    event_id=ref.event_id,
                    machine_id=ref.machine_id,
                    status=status,
                    action=action,
                    attempts=1,
                    notified=bool(notified),
                    result=_jsonable(detail),
                    error=error,
                )
                self.session.add(run)
            else:
                run.status = status
                run.action = action or run.action
                run.execution_id = ref.execution_id or run.execution_id
                run.result = {**run.result, **_jsonable(detail)}
                if notified is not None:
                    run.notified = notified
                run.error = error
            try:
                self.session.commit()
            except IntegrityError:  # created concurrently: update it instead
                self.session.rollback()
                continue
            self.session.refresh(run)
            return run
        raise ConflictError("Could not record the automation run; retry.")

    def list_runs(self, params: PageParams, **filters: Any) -> tuple[Sequence[AutomationRun], int]:
        statement = select(AutomationRun)
        for name in ("workflow", "status", "machine_id", "action"):
            value = filters.get(name)
            if value is not None:
                statement = statement.where(getattr(AutomationRun, name) == value)
        statement = statement.order_by(AutomationRun.updated_at.desc(), AutomationRun.id.desc())
        return paginate(self.session, statement, params)

    # --- outbox administration ---

    def list_outbox(
        self, params: PageParams, status: OutboxStatus | None
    ) -> tuple[Sequence[AutomationOutbox], int]:
        statement = select(AutomationOutbox)
        if status is not None:
            statement = statement.where(AutomationOutbox.status == status)
        statement = statement.order_by(AutomationOutbox.id.desc())
        return paginate(self.session, statement, params)

    def outbox_counts(self) -> dict[str, int]:
        counts = {status.value: 0 for status in OutboxStatus}
        for status, count in self.session.execute(
            select(AutomationOutbox.status, func.count()).group_by(AutomationOutbox.status)
        ):
            counts[OutboxStatus(status).value] = count
        return counts

    def retry_outbox(self, outbox_id: int, actor: User) -> AutomationOutbox:
        row = self.session.scalars(
            select(AutomationOutbox)
            .where(AutomationOutbox.id == outbox_id)
            .with_for_update(of=AutomationOutbox)
        ).first()
        if row is None:
            raise NotFoundError("Outbox entry not found.")
        if row.status is OutboxStatus.DELIVERED:
            raise ConflictError("This event was already delivered.")
        row.status = OutboxStatus.PENDING
        row.next_attempt_at = utcnow()
        self.audit.record(
            actor=actor,
            action="automation.outbox_retried",
            entity_type="automation_outbox",
            entity_id=row.id,
            changes={"event_id": row.event_id, "attempts": row.attempts},
        )
        self.session.commit()
        return row

    # --- reminders ---

    def claim_reminders(
        self, ref: RunRef, window_hours: int | None, limit: int = 100
    ) -> dict[str, Any]:
        """Tickets and schedules due soon (or overdue) that have not been reminded yet.

        Each item is reminded once per due date: claiming records a pending run
        keyed by the item and its due time. Confirm with
        :meth:`confirm_reminders` after notifying; an unconfirmed claim is
        offered again after 15 minutes.
        """
        now = utcnow()
        window = window_hours or self.policy.reminder_window_hours
        horizon = now + timedelta(hours=window)
        candidates: list[tuple[str, int, dict[str, Any]]] = []
        for ticket in self.session.scalars(
            select(MaintenanceTicket)
            .where(
                MaintenanceTicket.status.in_(ACTIVE_TICKET_STATUSES),
                MaintenanceTicket.due_at.is_not(None),
                MaintenanceTicket.due_at <= horizon,
            )
            .order_by(MaintenanceTicket.due_at)
            .limit(limit)
        ):
            assert ticket.due_at is not None
            key = f"reminder:ticket:{ticket.id}:{ticket.due_at:%Y%m%dT%H%M}"
            candidates.append(
                (
                    key,
                    ticket.machine_id,
                    {
                        "kind": "ticket",
                        "id": ticket.id,
                        "title": ticket.title,
                        "priority": ticket.priority.value,
                        "status": ticket.status.value,
                        "machine": _machine_brief(ticket.machine),
                        "due_at": ticket.due_at,
                        "overdue": ticket.due_at < now,
                        "assigned_to": _user_brief(ticket.assigned_to),
                    },
                )
            )
        for schedule in self.session.scalars(
            select(MaintenanceSchedule)
            .where(MaintenanceSchedule.is_active, MaintenanceSchedule.next_due_at <= horizon)
            .order_by(MaintenanceSchedule.next_due_at)
            .limit(limit)
        ):
            key = f"reminder:schedule:{schedule.id}:{schedule.next_due_at:%Y%m%dT%H%M}"
            candidates.append(
                (
                    key,
                    schedule.machine_id,
                    {
                        "kind": "schedule",
                        "id": schedule.id,
                        "title": schedule.title,
                        "schedule_type": schedule.schedule_type.value,
                        "origin": schedule.origin.value,
                        "machine": _machine_brief(schedule.machine),
                        "due_at": schedule.next_due_at,
                        "overdue": schedule.next_due_at < now,
                        "assigned_to": _user_brief(schedule.assigned_to),
                    },
                )
            )
        claimed: list[dict[str, Any]] = []
        for key, machine_id, item in candidates:
            inserted = self.session.execute(
                pg_insert(AutomationRun)
                .values(
                    idempotency_key=key,
                    workflow=ref.workflow,
                    execution_id=ref.execution_id,
                    machine_id=machine_id,
                    action="reminder",
                    status=AutomationRunStatus.PENDING.value,
                    attempts=1,
                    result=_jsonable(item),
                )
                .on_conflict_do_nothing(index_elements=[AutomationRun.idempotency_key])
                .returning(AutomationRun.id)
            ).scalar()
            if inserted is None:
                run = self._find_run(key, for_update=True)
                assert run is not None
                stale = run.status is AutomationRunStatus.PENDING and (
                    run.updated_at < now - REMINDER_RECLAIM_AFTER
                )
                if not (stale or run.status is AutomationRunStatus.FAILED):
                    continue
                run.attempts += 1
                run.status = AutomationRunStatus.PENDING
                run.execution_id = ref.execution_id
                run.updated_at = now
            claimed.append({"key": key, **item})
        self.session.commit()
        return {
            "window_hours": window,
            "checked_at": now,
            "candidates": len(candidates),
            "claimed": _jsonable(claimed),
        }

    def confirm_reminders(self, keys: Sequence[str], *, delivered: bool, error: str | None) -> int:
        runs = self.session.scalars(
            select(AutomationRun)
            .where(AutomationRun.idempotency_key.in_(keys), AutomationRun.action == "reminder")
            .with_for_update()
        ).all()
        for run in runs:
            run.status = AutomationRunStatus.SUCCEEDED if delivered else AutomationRunStatus.FAILED
            run.notified = delivered
            run.error = error
        self.session.commit()
        return len(runs)

    # --- reporting ---

    def maintenance_report(self, hours: int) -> dict[str, Any]:
        """Figures for a maintenance report over the last ``hours``, all from the database."""
        now = utcnow()
        start = now - timedelta(hours=hours)
        session = self.session

        by_risk = {level.value: 0 for level in RiskLevel}
        unassessed = 0
        for risk, count in session.execute(
            select(Machine.current_risk_level, func.count())
            .where(Machine.is_active)
            .group_by(Machine.current_risk_level)
        ):
            if risk is None:
                unassessed += count
            else:
                by_risk[RiskLevel(risk).value] = count
        active = sum(by_risk.values()) + unassessed
        inactive = session.scalar(select(func.count()).where(Machine.is_active.is_(False))) or 0

        new_detections = (
            session.scalar(
                select(func.count()).where(
                    AnomalyEvent.is_anomaly, AnomalyEvent.created_at >= start
                )
            )
            or 0
        )
        machines_with_new = (
            session.scalar(
                select(func.count(func.distinct(AnomalyEvent.machine_id))).where(
                    AnomalyEvent.is_anomaly, AnomalyEvent.created_at >= start
                )
            )
            or 0
        )

        def events_of(event_type: EventType) -> int:
            return (
                session.scalar(
                    select(func.count()).where(
                        MachineEvent.event_type == event_type, MachineEvent.created_at >= start
                    )
                )
                or 0
            )

        active_anomalies = (
            session.scalar(
                select(func.count())
                .select_from(MachineMonitorState)
                .join(Machine, Machine.id == MachineMonitorState.machine_id)
                .where(MachineMonitorState.anomaly_active, Machine.is_active)
            )
            or 0
        )

        open_by_priority = {priority.value: 0 for priority in TicketPriority}
        for priority, count in session.execute(
            select(MaintenanceTicket.priority, func.count())
            .where(MaintenanceTicket.status.in_(ACTIVE_TICKET_STATUSES))
            .group_by(MaintenanceTicket.priority)
        ):
            open_by_priority[TicketPriority(priority).value] = count
        overdue = (
            session.scalar(
                select(func.count()).where(
                    MaintenanceTicket.status.in_(ACTIVE_TICKET_STATUSES),
                    MaintenanceTicket.due_at < now,
                )
            )
            or 0
        )
        opened = (
            session.scalar(select(func.count()).where(MaintenanceTicket.created_at >= start)) or 0
        )
        resolved = (
            session.scalar(select(func.count()).where(MaintenanceTicket.resolved_at >= start)) or 0
        )

        activities = session.execute(
            select(MaintenanceActivity, MaintenanceTicket, User)
            .join(MaintenanceTicket, MaintenanceTicket.id == MaintenanceActivity.ticket_id)
            .outerjoin(User, User.id == MaintenanceActivity.performed_by_id)
            .where(MaintenanceActivity.performed_at >= start)
            .order_by(MaintenanceActivity.performed_at.desc(), MaintenanceActivity.id.desc())
            .limit(20)
        ).all()
        attention = session.scalars(
            select(Machine)
            .where(
                Machine.is_active,
                Machine.current_risk_level.in_([RiskLevel.HIGH, RiskLevel.CRITICAL]),
            )
            .order_by(
                case({"critical": 0, "high": 1}, value=Machine.current_risk_level, else_=2),
                Machine.asset_tag,
            )
        ).all()
        return cast(
            dict[str, Any],
            _jsonable(
                {
                    "generated_at": now,
                    "period": {"start": start, "end": now, "hours": hours},
                    "machines": {
                        "monitored": active,
                        "inactive": inactive,
                        "by_risk": by_risk,
                        "unassessed": unassessed,
                    },
                    "anomalies": {
                        "new_detections": new_detections,
                        "machines_with_new_detections": machines_with_new,
                        "anomaly_events": events_of(EventType.ANOMALY_DETECTED),
                        "currently_active": active_anomalies,
                    },
                    "critical_failure_alerts": events_of(EventType.CRITICAL_FAILURE_PREDICTED),
                    "tickets": {
                        "open": sum(open_by_priority.values()),
                        "open_by_priority": open_by_priority,
                        "overdue": overdue,
                        "opened_in_period": opened,
                        "resolved_in_period": resolved,
                    },
                    "recent_activities": [
                        {
                            "ticket_id": ticket.id,
                            "ticket_title": ticket.title,
                            "machine": ticket.machine.asset_tag,
                            "activity_type": activity.activity_type.value,
                            "description": activity.description[:300],
                            "performed_at": activity.performed_at,
                            "performed_by": user.full_name if user else "system",
                        }
                        for activity, ticket, user in activities
                    ],
                    "attention": [
                        {
                            **_machine_brief(machine),
                            "risk_level": machine.current_risk_level,
                            "last_assessed_at": machine.last_assessed_at,
                        }
                        for machine in attention
                    ],
                    "data_note": DATA_NOTE,
                }
            ),
        )

    # --- risk-based scheduling ---

    def plan_maintenance(
        self, ref: RunRef | None, *, dry_run: bool, machine_id: int | None
    ) -> dict[str, Any]:
        """Schedule maintenance for at-risk machines, once per machine.

        For each active, assessed machine the planner computes a target date:
        the risk level's window, scaled by the machine's criticality, and
        shortened by the predicted RUL when cycles can be converted to days.
        If an open ticket or an active schedule is already due by then, nothing
        changes (that is the same job). If the
        planner's own schedule exists but is later, it is moved earlier.
        Otherwise one is created and given to the least-loaded engineer. The
        most urgent machines are planned first, so they get first pick of
        engineers.
        """
        if ref is not None and not dry_run:
            stored = self._find_run(ref.key)
            if stored is not None:
                return self._replay(stored)
        now = utcnow()
        planning = self.policy.planning
        statement = select(Machine).where(
            Machine.is_active, Machine.current_risk_level.is_not(None)
        )
        if machine_id is not None:
            statement = statement.where(Machine.id == machine_id)
        if not dry_run:
            statement = statement.with_for_update(of=Machine)
        machines = self.session.scalars(statement.order_by(Machine.id)).all()
        if machine_id is not None and not machines:
            raise NotFoundError("No active, assessed machine with this id.")
        rul_by_machine = self._latest_rul({machine.id for machine in machines})

        drafts: list[PlanDecision] = []
        for machine in machines:
            risk = machine.current_risk_level
            assert risk is not None
            rul = rul_by_machine.get(machine.id)
            window = planning.window_days.get(risk)
            decision = PlanDecision(
                machine=_machine_brief(machine),
                risk_level=risk.value,
                target_due_at=None,
                basis=[],
                outcome="not_needed",
                rul_cycles=rul,
            )
            if window is None:
                decision.basis.append(f"{risk.value} risk: no maintenance is planned")
                drafts.append(decision)
                continue
            factor = planning.criticality_factor[machine.criticality]
            days = window * factor
            decision.basis.append(f"{risk.value} risk: maintain within {window:g} days")
            decision.basis.append(f"{machine.criticality.value} criticality: x{factor:g}")
            if rul is not None:
                if planning.cycles_per_day:
                    rul_days = rul * planning.rul_safety_factor / planning.cycles_per_day
                    decision.basis.append(
                        f"predicted RUL {rul:.0f} cycles / {planning.cycles_per_day:g} "
                        f"cycles per day x safety {planning.rul_safety_factor:g} "
                        f"= {rul_days:.1f} days"
                    )
                    days = min(days, rul_days)
                else:
                    decision.basis.append(
                        f"predicted RUL {rul:.0f} cycles (acts through the risk level; "
                        "no date derived because cycles_per_day is not configured)"
                    )
            decision.target_due_at = max(
                now + timedelta(days=days), now + timedelta(hours=planning.min_lead_hours)
            )
            decision.outcome = "pending"
            drafts.append(decision)

        # Most urgent first: they get the least-loaded engineers.
        drafts.sort(key=lambda d: (d.target_due_at is None, d.target_due_at or now))
        by_id = {machine.id: machine for machine in machines}
        for decision in drafts:
            if decision.outcome != "pending":
                continue
            assert decision.target_due_at is not None
            machine = by_id[decision.machine["id"]]
            self._apply_plan(machine, decision, dry_run=dry_run)

        summary = Counter(decision.outcome for decision in drafts)
        result = {
            "action": "plan",
            "dry_run": dry_run,
            "generated_at": now,
            "summary": dict(summary),
            "decisions": [decision.as_dict() for decision in drafts],
            "note": (
                "Target dates are planning goals derived from risk, criticality and model "
                "estimates. " + RUL_NOTE
            ),
        }
        if dry_run:
            self.session.rollback()
            return _jsonable(result)  # type: ignore[no-any-return]
        if ref is not None:
            changed = summary.get("created", 0) + summary.get("rescheduled", 0)
            self.session.add(
                AutomationRun(
                    idempotency_key=ref.key,
                    workflow=ref.workflow,
                    execution_id=ref.execution_id,
                    action="plan",
                    status=(
                        AutomationRunStatus.SUCCEEDED if changed else AutomationRunStatus.SKIPPED
                    ),
                    attempts=1,
                    result=_jsonable(result),
                )
            )
        try:
            self.session.commit()
        except IntegrityError:
            self.session.rollback()
            raise ConflictError(
                "This plan run (idempotency key) was already recorded, or a concurrent "
                "planner run created the same schedule."
            ) from None
        return _jsonable(result)  # type: ignore[no-any-return]

    def _latest_rul(self, machine_ids: set[int]) -> dict[int, float]:
        if not machine_ids:
            return {}
        latest = (
            select(RulPrediction.machine_id, func.max(RulPrediction.created_at).label("at"))
            .where(RulPrediction.machine_id.in_(machine_ids))
            .group_by(RulPrediction.machine_id)
            .subquery()
        )
        rows = self.session.execute(
            select(RulPrediction.machine_id, RulPrediction.predicted_rul_cycles).join(
                latest,
                (RulPrediction.machine_id == latest.c.machine_id)
                & (RulPrediction.created_at == latest.c.at),
            )
        )
        return {machine_id: float(rul) for machine_id, rul in rows}

    def _apply_plan(self, machine: Machine, decision: PlanDecision, *, dry_run: bool) -> None:
        target = decision.target_due_at
        assert target is not None
        schedules = self._active_schedules(machine.id)
        # Work already demanded by an open ticket due in time is the same job:
        # planning it again would duplicate it.
        ticket = self.session.scalars(
            select(MaintenanceTicket)
            .where(
                MaintenanceTicket.machine_id == machine.id,
                MaintenanceTicket.status.in_(ACTIVE_TICKET_STATUSES),
                MaintenanceTicket.due_at.is_not(None),
                MaintenanceTicket.due_at <= target,
            )
            .order_by(MaintenanceTicket.due_at)
            .limit(1)
        ).first()
        if ticket is not None:
            assert ticket.due_at is not None
            decision.outcome = "covered"
            decision.ticket = _ticket_brief(ticket)
            decision.basis.append(
                f"already covered by open ticket #{ticket.id} "
                f"due {ticket.due_at:%Y-%m-%d %H:%M} UTC"
            )
            return
        covering = next((s for s in schedules if s.next_due_at <= target), None)
        if covering is not None:
            decision.outcome = "covered"
            decision.schedule = _schedule_brief(covering)
            decision.basis.append(
                f"already covered by schedule #{covering.id} "
                f"due {covering.next_due_at:%Y-%m-%d %H:%M} UTC"
            )
            return
        own = next((s for s in schedules if s.origin is ScheduleOrigin.RISK_PLAN), None)
        description = (
            "Planned by the risk-based scheduler.\nBasis: "
            + "; ".join(decision.basis)
            + ".\nThe due date is a planning target, not a predicted failure date."
        )
        if own is not None:
            decision.outcome = "rescheduled"
            decision.previous_due_at = own.next_due_at
            if not dry_run:
                previous = own.next_due_at
                own.next_due_at = target
                own.description = description
                self.audit.record(
                    actor=None,
                    action="schedule.rescheduled",
                    entity_type="maintenance_schedule",
                    entity_id=own.id,
                    changes={
                        "next_due_at": {"from": previous, "to": target},
                        "basis": decision.basis,
                    },
                )
            decision.schedule = _schedule_brief(own)
            return
        engineer, workload = self.least_loaded_engineer()
        decision.outcome = "created"
        decision.basis.append(
            f"assigned to {engineer.full_name} ({workload} open items)"
            if engineer
            else "no active engineer to assign"
        )
        if dry_run:
            return
        schedule = MaintenanceSchedule(
            machine_id=machine.id,
            title=f"Planned maintenance: {decision.risk_level} risk on {machine.asset_tag}"[:200],
            description=description,
            schedule_type=ScheduleType.PREVENTIVE,
            interval_days=None,
            next_due_at=target,
            origin=ScheduleOrigin.RISK_PLAN,
            assigned_to_id=engineer.id if engineer else None,
            is_active=True,
        )
        self.session.add(schedule)
        self.session.flush()
        self.session.refresh(schedule)
        self.audit.record(
            actor=None,
            action="schedule.created",
            entity_type="maintenance_schedule",
            entity_id=schedule.id,
            changes={
                "machine_id": machine.id,
                "origin": schedule.origin,
                "next_due_at": target,
                "assigned_to_id": schedule.assigned_to_id,
                "basis": decision.basis,
            },
        )
        if engineer is not None:
            self.notifications.notify(
                [engineer],
                type=NotificationType.RISK_ALERT,
                title=f"{machine.asset_tag}: maintenance planned",
                message=f"Due {target:%Y-%m-%d %H:%M} UTC. " + "; ".join(decision.basis),
                severity=NotificationSeverity.WARNING,
                machine_id=machine.id,
            )
        decision.schedule = _schedule_brief(schedule)


def _assessment_view(assessment: MachineHealthAssessment) -> dict[str, Any]:
    failure = assessment.failure_prediction
    anomaly = assessment.anomaly_event
    rul = assessment.rul_prediction
    return {
        "id": assessment.id,
        "assessed_at": assessment.assessed_at,
        "risk_level": assessment.overall_risk_level.value,
        "recommended_action": assessment.recommended_action,
        "methodology_note": assessment.methodology_note,
        "failure": None
        if failure is None
        else {
            "failure_probability": failure.failure_probability,
            "is_failure_predicted": failure.is_failure_predicted,
            "decision_threshold": failure.decision_threshold,
            "risk_level": failure.risk_level.value,
            "model_family": failure.model_family,
        },
        "anomaly": None
        if anomaly is None
        else {
            "anomaly_score": anomaly.anomaly_score,
            "is_anomaly": anomaly.is_anomaly,
            "anomaly_threshold": anomaly.anomaly_threshold,
        },
        "rul": None
        if rul is None
        else {
            "predicted_rul_cycles": rul.predicted_rul_cycles,
            "observed_cycles": rul.observed_cycles,
            "rul_upper_cap": rul.rul_upper_cap,
            "risk_level": rul.risk_level.value,
            "model_family": rul.model_family,
            "note": RUL_NOTE,
        },
    }
