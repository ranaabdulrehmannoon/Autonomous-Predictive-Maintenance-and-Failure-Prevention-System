"""The stream processor: what happens to one reading that arrives in real time.

For every reading, in one transaction:

1. find and lock the machine, so readings of one machine are applied in order;
2. recognise and ignore a resend of something already stored;
3. store the reading;
4. check sensor limits and track baselines (cheap, every reading);
5. decide, by policy, whether to run the models now (expensive, occasionally);
6. raise events for whatever changed, and open or escalate a ticket if needed.

Model inference runs inside a savepoint: if a model is unavailable or rejects
the input, the reading is still stored and the failure is reported back to the
sender, instead of losing data because a model had a problem.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from predmaint_api.config import ApiSettings
from predmaint_api.db.enums import (
    EventType,
    LimitLevel,
    MonitoringProfile,
    NotificationSeverity,
    TicketPriority,
)
from predmaint_api.db.models import Machine, MachineMonitorState, SensorReading, User
from predmaint_api.errors import AppError, NotFoundError
from predmaint_api.ml.gateway import InferenceGateway
from predmaint_api.repositories.core import MachineRepository, ReadingRepository
from predmaint_api.schemas.predictions import AutoTicketOut
from predmaint_api.schemas.streaming import ReadingMessage
from predmaint_api.services.base import RequestContext, utcnow
from predmaint_api.services.events import PENDING_KEY, EventService
from predmaint_api.services.machines import MachineService, require_active, require_profile
from predmaint_api.services.maintenance import MaintenanceService
from predmaint_api.services.monitoring import (
    LimitTransition,
    evaluate_limits,
    update_baselines,
)
from predmaint_api.services.predictions import AssessmentOutcome, PredictionService

logger = logging.getLogger(__name__)


@dataclass
class StreamResult:
    """Outcome of processing one reading, reported back to the sender."""

    machine_id: int
    reading_id: int | None
    duplicate: bool = False
    inference: dict[str, Any] | None = None
    inference_error: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    ticket: AutoTicketOut | None = None

    def ack(self, seq: int | None) -> dict[str, Any]:
        return {
            "type": "ack",
            "seq": seq,
            "machine_id": self.machine_id,
            "reading_id": self.reading_id,
            "duplicate": self.duplicate,
            "inference": self.inference,
            "inference_error": self.inference_error,
            "events": self.events,
            "ticket": self.ticket.model_dump() if self.ticket else None,
        }


class StreamIngestionService:
    def __init__(
        self,
        session: Session,
        settings: ApiSettings,
        gateway: InferenceGateway,
        context: RequestContext,
    ) -> None:
        self.session = session
        self.settings = settings
        self.policy = settings.inference_policy
        self.machines = MachineRepository(session)
        self.readings = ReadingRepository(session)
        self.machine_service = MachineService(session, context)
        self.predictions = PredictionService(session, settings, gateway, context)
        self.maintenance = MaintenanceService(session, settings, context)
        self.events = EventService(session)

    def process(self, message: ReadingMessage, actor: User) -> StreamResult:
        """Store one reading and act on it. Commits once.

        Raises:
            AppError: The machine is unknown or inactive, the reading does not
                match the machine's type, or an engine cycle is out of sequence.
                Nothing is stored in that case.
        """
        machine = self._locked_machine(message)
        require_active(machine)
        state = self.events.state(machine.id)

        if self._is_resend(message, state):
            self.session.commit()  # nothing changed; releases the lock
            return StreamResult(machine.id, None, duplicate=True)

        result = StreamResult(machine.id, None)
        if message.snapshot is not None:
            self._snapshot(machine, state, message, actor, result)
        else:
            self._cycle(machine, state, message, actor, result)

        if message.stream_id is not None and message.seq is not None:
            state.last_stream_id, state.last_seq = message.stream_id, message.seq
        self._queue_live_reading(machine, result)
        self.session.commit()
        return result

    def _queue_live_reading(self, machine: Machine, result: StreamResult) -> None:
        """Queue the stored reading for live subscribers; sent only if this commits."""
        reading = self.session.get(SensorReading, result.reading_id) if result.reading_id else None
        if reading is None:
            return
        self.session.info.setdefault(PENDING_KEY, []).append(
            {
                "type": "reading",
                "machine_id": machine.id,
                "machine": machine.asset_tag,
                "reading_id": reading.id,
                "recorded_at": reading.recorded_at.isoformat(),
                "cycle": reading.cycle,
                "source": reading.source.value,
                "values": reading.values,
                "risk_level": machine.current_risk_level.value
                if machine.current_risk_level
                else None,
                "inference": result.inference,
            }
        )

    # --- steps ---

    def _locked_machine(self, message: ReadingMessage) -> Machine:
        if message.machine_id is not None:
            machine = self.machines.get(message.machine_id, for_update=True)
        else:
            assert message.machine is not None
            found = self.machines.get_by_asset_tag(message.machine)
            machine = self.machines.get(found.id, for_update=True) if found else None
        if machine is None:
            raise NotFoundError(
                f"Machine '{message.machine or message.machine_id}' is not registered."
            )
        return machine

    @staticmethod
    def _is_resend(message: ReadingMessage, state: MachineMonitorState) -> bool:
        """A sender that reconnects resends what it did not get an acknowledgement
        for; if that reading was in fact stored, it must not be stored twice."""
        return (
            message.stream_id is not None
            and message.seq is not None
            and state.last_stream_id == message.stream_id
            and state.last_seq is not None
            and message.seq <= state.last_seq
        )

    def _snapshot(
        self,
        machine: Machine,
        state: MachineMonitorState,
        message: ReadingMessage,
        actor: User,
        result: StreamResult,
    ) -> None:
        require_profile(machine, MonitoringProfile.AI4I_SNAPSHOT, "Snapshot readings")
        assert message.snapshot is not None
        snapshot = message.snapshot.model_copy(
            update={
                "source": message.source,
                "recorded_at": message.recorded_at or message.snapshot.recorded_at,
            }
        )
        reading = self.machine_service.add_snapshot(machine, snapshot, actor, message.context)
        result.reading_id = reading.id
        first_reading = state.readings_total == 0
        state.readings_total += 1
        state.readings_since_inference += 1

        # Cheap checks, every reading.
        limit_states, transitions = evaluate_limits(
            self.settings.sensor_limits, reading.values, state.limit_states
        )
        state.limit_states = limit_states
        for transition in transitions:
            self._limit_changed(machine, transition, reading, result)
        baselines, jumped = update_baselines(
            state.baselines, reading.values, sigma_trigger=self.policy.change_trigger_sigma
        )
        state.baselines = baselines

        # Expensive models, only when due.
        if not self.policy.snapshot_models_enabled():
            return
        triggered = bool(jumped) or any(t.worsened for t in transitions)
        reason = (
            "first_reading"
            if first_reading
            else self.policy.due(
                readings_since=state.readings_since_inference,
                triggered=triggered,
                cadence=self.policy.assess_every_n_readings,
            )
        )
        if reason is None:
            return
        if triggered and reason == "triggered":
            reason = "limit_change" if not jumped else f"input_change:{','.join(jumped)}"
        inputs = snapshot.model_inputs()
        self._infer(
            state,
            result,
            reason,
            lambda: self._run_snapshot_models(machine, reading, inputs, actor),
        )

    def _cycle(
        self,
        machine: Machine,
        state: MachineMonitorState,
        message: ReadingMessage,
        actor: User,
        result: StreamResult,
    ) -> None:
        require_profile(machine, MonitoringProfile.CMAPSS_ENGINE, "Engine cycles")
        assert message.cycle is not None
        cycle = message.cycle.model_copy(
            update={
                "source": message.source,
                "recorded_at": message.recorded_at or message.cycle.recorded_at,
            }
        )
        (reading,) = self.machine_service.add_cycles(machine, [cycle], actor, message.context)
        result.reading_id = reading.id
        state.readings_total += 1
        state.readings_since_inference += 1

        # The history is continuous from cycle 1, so the cycle number is its length.
        if not self.policy.predict_rul or cycle.cycle < self.policy.rul_min_cycles:
            return
        reason = (
            "window_filled"
            if state.last_inference_at is None
            else self.policy.due(
                readings_since=state.readings_since_inference,
                triggered=False,
                cadence=self.policy.rul_every_n_cycles,
            )
        )
        if reason is None:
            return
        self._infer(state, result, reason, lambda: self._run_engine_models(machine, actor))

    def _infer(
        self,
        state: MachineMonitorState,
        result: StreamResult,
        reason: str,
        run: Any,
    ) -> None:
        """Run the models in a savepoint so their failure cannot lose the reading."""
        pending = self.session.info.setdefault(PENDING_KEY, [])
        events_before = len(pending)
        try:
            with self.session.begin_nested():
                summary, outcome = run()
        except AppError as exc:
            del pending[events_before:]  # events raised inside the failed savepoint
            logger.warning("Stream inference failed: %s", exc.message)
            result.inference_error = {"code": exc.code, "message": exc.message}
            return
        state.readings_since_inference = 0
        state.last_inference_at = utcnow()
        result.inference = {"reason": reason, **summary}
        if outcome is not None:
            result.events.extend(outcome.events)
            result.ticket = outcome.ticket or result.ticket

    def _run_snapshot_models(
        self, machine: Machine, reading: SensorReading, inputs: dict[str, Any], actor: User
    ) -> tuple[dict[str, Any], AssessmentOutcome | None]:
        predictions = self.predictions
        if self.policy.update_health:
            outcome = predictions.assess_snapshot(machine, reading, inputs, actor)
            failure, anomaly = outcome.result.failure_prediction, outcome.result.anomaly_detection
            assert failure is not None and anomaly is not None
            return (
                {
                    "health_assessment_id": outcome.assessment.id,
                    "risk_level": outcome.assessment.overall_risk_level.value,
                    "failure_probability": failure.failure_probability,
                    "is_failure_predicted": failure.is_failure_predicted,
                    "anomaly_score": anomaly.anomaly_score,
                    "is_anomaly": anomaly.is_anomaly,
                },
                outcome,
            )
        summary: dict[str, Any] = {}
        if self.policy.predict_failure:
            failure = predictions.gateway.predict_failure(inputs)
            predictions.store_failure(machine, reading, failure, actor)
            summary |= {
                "failure_probability": failure.failure_probability,
                "is_failure_predicted": failure.is_failure_predicted,
                "risk_level": failure.risk_level,
            }
        if self.policy.detect_anomaly:
            anomaly = predictions.gateway.detect_anomaly(inputs)
            predictions.store_anomaly(machine, reading, anomaly, actor)
            summary |= {"anomaly_score": anomaly.anomaly_score, "is_anomaly": anomaly.is_anomaly}
        return summary, None

    def _run_engine_models(
        self, machine: Machine, actor: User
    ) -> tuple[dict[str, Any], AssessmentOutcome | None]:
        history = self.readings.cycle_history(machine.id)
        if self.policy.update_health:
            outcome = self.predictions.assess_engine(machine, history, actor)
            rul = outcome.result.rul_prediction
            assert rul is not None
            return (
                {
                    "health_assessment_id": outcome.assessment.id,
                    "risk_level": outcome.assessment.overall_risk_level.value,
                    "predicted_rul_cycles": rul.predicted_rul_cycles,
                    "observed_cycles": rul.observed_cycles,
                },
                outcome,
            )
        row, rul = self.predictions.rul_from_history(machine, history, actor)
        return (
            {
                "risk_level": rul.risk_level,
                "predicted_rul_cycles": row.predicted_rul_cycles,
                "observed_cycles": row.observed_cycles,
            },
            None,
        )

    def _limit_changed(
        self,
        machine: Machine,
        transition: LimitTransition,
        reading: SensorReading,
        result: StreamResult,
    ) -> None:
        limit, level, value = transition.limit, transition.current, transition.value
        threshold = (
            limit.alarm if LimitLevel.ALARM in (level, transition.previous) else limit.warning
        )
        payload = {
            "channel": limit.channel,
            "value": value,
            "from": transition.previous.value,
            "to": level.value,
            "warning_limit": limit.warning,
            "alarm_limit": limit.alarm,
            "direction": limit.direction,
            "rule_based": True,
        }
        if not transition.worsened:
            result.events.append(
                self.events.emit(
                    machine,
                    EventType.SENSOR_LIMIT_CLEARED,
                    NotificationSeverity.INFO,
                    f"{machine.asset_tag}: {limit.channel} back to {level.value}",
                    f"{limit.channel} = {value:g}, previously {transition.previous.value}.",
                    payload=payload,
                    reading_id=reading.id,
                )
            )
            return
        alarm = level is LimitLevel.ALARM
        message = (
            f"{limit.channel} = {value:g} is {'above' if limit.direction == 'high' else 'below'} "
            f"the {level.value} limit of {threshold:g}."
        )
        result.events.append(
            self.events.emit(
                machine,
                EventType.SENSOR_LIMIT_EXCEEDED,
                NotificationSeverity.CRITICAL if alarm else NotificationSeverity.WARNING,
                f"{machine.asset_tag}: {limit.channel} {level.value}",
                message,
                payload=payload,
                reading_id=reading.id,
            )
        )
        if (
            alarm
            and self.settings.stream_ticket_on_limit_alarm
            and self.settings.automation_ticket_mode == "api"
        ):
            result.ticket = self.maintenance.automatic_ticket(
                machine,
                priority=TicketPriority.HIGH,
                condition=f"{limit.channel} alarm",
                action=f"Inspect the machine: {limit.channel} is beyond its alarm limit.",
                evidence=f"Sensor limit (rule-based, not a model prediction): {message}",
                origin=f"sensor limit check on reading #{reading.id}",
                due_hours=self.settings.due_hours_for("high"),
                severity=NotificationSeverity.CRITICAL,
            )
