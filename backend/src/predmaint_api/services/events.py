"""Machine events: creation with deduplication, storage, and live fan-out.

Deduplication is by **state transition**, not by suppressing repeats after the
fact. An event is raised only when something changes (the risk level differs
from the last assessment, an anomaly begins or ends, a limit level moves).
The "current state" each rule compares against is stored in the database
(`machines.current_risk_level`, `machine_monitor_states`), so a machine that
stays critical for a thousand readings produces one event, across restarts and
across worker processes.

Events reach live subscribers only after the transaction that created them has
committed: they are queued on the session and published from an
``after_commit`` hook, so a rolled-back request never announces anything.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque
from collections.abc import Sequence
from datetime import datetime
from typing import Any, ClassVar

from sqlalchemy import event, select
from sqlalchemy.orm import Session, sessionmaker

from predmaint.inference import (
    AnomalyDetectionResult,
    FailurePredictionResult,
    RulPredictionResult,
)
from predmaint_api.db.enums import EventType, NotificationSeverity, RiskLevel
from predmaint_api.db.models import (
    Machine,
    MachineEvent,
    MachineHealthAssessment,
    MachineMonitorState,
)
from predmaint_api.repositories.base import SortColumns, apply_sort, paginate
from predmaint_api.schemas.common import PageParams
from predmaint_api.services.base import utcnow

logger = logging.getLogger(__name__)

PENDING_KEY = "pending_events"
HIGH = RiskLevel.HIGH.rank


class EventHub:
    """In-process fan-out of committed events to WebSocket subscribers.

    ``publish`` may be called from any thread (request handlers run in a thread
    pool); delivery happens on the event loop. Each subscriber has a bounded
    queue: a client that cannot keep up loses its oldest events rather than
    slowing down ingestion or exhausting memory.

    One hub serves one process. With several API processes each has its own
    hub, so a subscriber sees the events of the process it is connected to; a
    shared bus would be needed to change that.
    """

    def __init__(self, *, queue_size: int = 500, history: int = 200) -> None:
        self._queue_size = queue_size
        self._subscribers: dict[
            asyncio.Queue[dict[str, Any]], tuple[frozenset[int] | None, bool]
        ] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self.recent: deque[dict[str, Any]] = deque(maxlen=history)
        self.published = 0
        self.dropped = 0

    def bind(self, loop: asyncio.AbstractEventLoop | None) -> None:
        """Attach to (or detach from) the event loop that owns the subscribers."""
        self._loop = loop

    def reset(self) -> None:
        """Clear buffered history and counters (used between isolated tests)."""
        with self._lock:
            self.recent.clear()
            self.published = 0
            self.dropped = 0

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def subscribe(
        self, machine_ids: Sequence[int] | None = None, *, readings: bool = False
    ) -> asyncio.Queue[dict[str, Any]]:
        """Register a subscriber (call on the event loop).

        Args:
            machine_ids: Only these machines; ``None`` means all machines.
            readings: Also receive every stored stream reading (for live
                charts). Off by default: readings are far more frequent than
                events, and alert consumers do not need them.
        """
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._queue_size)
        self._subscribers[queue] = (frozenset(machine_ids) if machine_ids else None, readings)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.pop(queue, None)

    def publish(self, payload: dict[str, Any]) -> None:
        """Deliver a message to every interested subscriber. Thread-safe; never blocks.

        Only events are kept for replay and counted; live readings are
        transient and simply fanned out.
        """
        if payload.get("type") == "event":
            with self._lock:
                self.recent.append(payload)
                self.published += 1
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._fan_out, payload)
        except RuntimeError:  # loop shut down between the check and the call
            logger.debug("Event loop closed; event %s not broadcast", payload.get("id"))

    def _fan_out(self, payload: dict[str, Any]) -> None:
        is_reading = payload.get("type") == "reading"
        for queue, (machines, wants_readings) in list(self._subscribers.items()):
            if machines is not None and payload.get("machine_id") not in machines:
                continue
            if is_reading and not wants_readings:
                continue
            if queue.full():
                queue.get_nowait()  # drop the oldest for this slow subscriber
                self.dropped += 1
            queue.put_nowait(payload)


def attach_event_publishing(factory: sessionmaker[Session], hub: EventHub) -> None:
    """Publish a session's queued events when, and only when, it commits."""

    @event.listens_for(factory, "after_commit")
    def publish_committed(session: Session) -> None:
        for payload in session.info.pop(PENDING_KEY, []):
            hub.publish(payload)

    @event.listens_for(factory, "after_rollback")
    def discard_rolled_back(session: Session) -> None:
        session.info.pop(PENDING_KEY, None)


def event_payload(row: MachineEvent, machine: Machine) -> dict[str, Any]:
    """The JSON form of an event sent to subscribers and returned in acknowledgements."""
    return {
        "type": "event",
        "id": row.id,
        "event_type": row.event_type.value,
        "severity": row.severity.value,
        "machine_id": machine.id,
        "machine": machine.asset_tag,
        "title": row.title,
        "message": row.message,
        "payload": row.payload,
        "health_assessment_id": row.health_assessment_id,
        "sensor_reading_id": row.sensor_reading_id,
        "created_at": row.created_at.isoformat(),
    }


def _severity_for(risk: RiskLevel) -> NotificationSeverity:
    if risk is RiskLevel.CRITICAL:
        return NotificationSeverity.CRITICAL
    return (
        NotificationSeverity.WARNING
        if risk.rank >= RiskLevel.WARNING.rank
        else NotificationSeverity.INFO
    )


class EventService:
    """Raises and queries machine events. Nothing here commits."""

    SORTABLE: ClassVar[SortColumns] = {"created_at": MachineEvent.created_at}

    def __init__(self, session: Session) -> None:
        self.session = session

    # --- state ---

    def state(self, machine_id: int) -> MachineMonitorState:
        """The machine's monitor state, created on first use.

        Callers hold the machine row lock, so two requests cannot both create it.
        """
        state = self.session.get(MachineMonitorState, machine_id)
        if state is None:
            state = MachineMonitorState(
                machine_id=machine_id,
                readings_total=0,
                readings_since_inference=0,
                anomaly_active=False,
                failure_alert_active=False,
                limit_states={},
                baselines={},
            )
            self.session.add(state)
            self.session.flush()
        return state

    # --- raising ---

    def emit(
        self,
        machine: Machine,
        event_type: EventType,
        severity: NotificationSeverity,
        title: str,
        message: str,
        *,
        payload: dict[str, Any] | None = None,
        assessment_id: int | None = None,
        reading_id: int | None = None,
    ) -> dict[str, Any]:
        """Store an event and queue it for broadcast after commit."""
        row = MachineEvent(
            machine_id=machine.id,
            event_type=event_type,
            severity=severity,
            title=title[:200],
            message=message,
            payload=payload or {},
            health_assessment_id=assessment_id,
            sensor_reading_id=reading_id,
            created_at=utcnow(),
        )
        self.session.add(row)
        self.session.flush()
        data = event_payload(row, machine)
        self.session.info.setdefault(PENDING_KEY, []).append(data)
        return data

    def health_transitions(
        self,
        machine: Machine,
        previous_risk: RiskLevel | None,
        assessment: MachineHealthAssessment,
        *,
        failure: FailurePredictionResult | None,
        anomaly: AnomalyDetectionResult | None,
        rul: RulPredictionResult | None,
        reading_id: int | None,
    ) -> list[dict[str, Any]]:
        """Events implied by a new assessment, compared with the machine's last state."""
        risk = assessment.overall_risk_level
        state = self.state(machine.id)
        common = {"assessment_id": assessment.id, "reading_id": reading_id}
        tag = machine.asset_tag
        events = []

        if previous_risk is not risk:
            before = previous_risk.value if previous_risk else "unknown"
            events.append(
                self.emit(
                    machine,
                    EventType.HEALTH_CHANGED,
                    _severity_for(risk),
                    f"{tag}: health {before} -> {risk.value}",
                    assessment.recommended_action,
                    payload={
                        "from": previous_risk.value if previous_risk else None,
                        "to": risk.value,
                    },
                    **common,
                )
            )
            was_high = previous_risk is not None and previous_risk.rank >= HIGH
            if risk.rank >= HIGH and not was_high:
                events.append(
                    self.emit(
                        machine,
                        EventType.RISK_THRESHOLD_CROSSED,
                        _severity_for(risk),
                        f"{tag}: risk crossed into {risk.value}",
                        assessment.recommended_action,
                        payload={"threshold": "high", "direction": "up", "risk_level": risk.value},
                        **common,
                    )
                )
            elif was_high and risk.rank < HIGH:
                events.append(
                    self.emit(
                        machine,
                        EventType.RISK_CLEARED,
                        NotificationSeverity.INFO,
                        f"{tag}: risk back below high ({risk.value})",
                        assessment.recommended_action,
                        payload={
                            "threshold": "high",
                            "direction": "down",
                            "risk_level": risk.value,
                        },
                        **common,
                    )
                )

        if anomaly is not None and anomaly.is_anomaly != state.anomaly_active:
            state.anomaly_active = anomaly.is_anomaly
            score = {"anomaly_score": anomaly.anomaly_score, "threshold": anomaly.anomaly_threshold}
            if anomaly.is_anomaly:
                top = ", ".join(f.feature for f in anomaly.top_deviating_features[:3])
                events.append(
                    self.emit(
                        machine,
                        EventType.ANOMALY_DETECTED,
                        NotificationSeverity.WARNING,
                        f"{tag}: unusual operating state",
                        f"Anomaly score {anomaly.anomaly_score:.2f} "
                        f"(threshold {anomaly.anomaly_threshold:.2f}). Most unusual: {top}.",
                        payload={**score, "top_features": top.split(", ")},
                        **common,
                    )
                )
            else:
                events.append(
                    self.emit(
                        machine,
                        EventType.ANOMALY_CLEARED,
                        NotificationSeverity.INFO,
                        f"{tag}: operating state back to normal",
                        f"Anomaly score {anomaly.anomaly_score:.2f} is below the threshold again.",
                        payload=score,
                        **common,
                    )
                )

        failure_critical = (
            failure is not None
            and failure.is_failure_predicted
            and failure.risk_level == "critical"
        )
        rul_critical = rul is not None and rul.risk_level == "critical"
        alert = failure_critical or rul_critical
        if alert and not state.failure_alert_active:
            if failure_critical and failure is not None:
                detail = f"Failure probability {failure.failure_probability:.1%}."
                data: dict[str, Any] = {"failure_probability": failure.failure_probability}
            else:
                assert rul is not None
                detail = f"Predicted remaining useful life {rul.predicted_rul_cycles:.0f} cycles."
                data = {"predicted_rul_cycles": rul.predicted_rul_cycles}
            events.append(
                self.emit(
                    machine,
                    EventType.CRITICAL_FAILURE_PREDICTED,
                    NotificationSeverity.CRITICAL,
                    f"{tag}: critical failure predicted",
                    f"{detail} {assessment.recommended_action}",
                    payload=data,
                    **common,
                )
            )
        state.failure_alert_active = alert
        return events

    # --- querying ---

    def search(
        self,
        params: PageParams,
        *,
        machine_id: int | None = None,
        event_type: EventType | None = None,
        severity: NotificationSeverity | None = None,
        created_from: datetime | None = None,
        created_to: datetime | None = None,
        sort: str | None = None,
    ) -> tuple[Sequence[MachineEvent], int]:
        statement = select(MachineEvent)
        if machine_id is not None:
            statement = statement.where(MachineEvent.machine_id == machine_id)
        if event_type is not None:
            statement = statement.where(MachineEvent.event_type == event_type)
        if severity is not None:
            statement = statement.where(MachineEvent.severity == severity)
        if created_from is not None:
            statement = statement.where(MachineEvent.created_at >= created_from)
        if created_to is not None:
            statement = statement.where(MachineEvent.created_at <= created_to)
        statement = apply_sort(
            statement, sort, self.SORTABLE, default="-created_at", tiebreak=MachineEvent.id
        )
        return paginate(self.session, statement, params)
