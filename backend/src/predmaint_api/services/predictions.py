"""Running models for machines and keeping what they said.

Every prediction is made by the ML package through the gateway, stored with
the model version that produced it and the reading it was made from, and
returned from the stored row. A use case commits once: the reading, the
prediction, any ticket and notifications are saved together or not at all.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from predmaint.inference import (
    AnomalyDetectionResult,
    FailurePredictionResult,
    RulPredictionResult,
)
from predmaint.inference import MachineHealthAssessment as EngineHealthAssessment
from predmaint_api.config import ApiSettings
from predmaint_api.db.enums import AssessmentMode, MonitoringProfile, RiskLevel
from predmaint_api.db.models import (
    AnomalyEvent,
    FailurePrediction,
    Machine,
    MachineHealthAssessment,
    ModelVersion,
    RulPrediction,
    SensorReading,
    User,
)
from predmaint_api.errors import InvalidInputError, NotFoundError, ServiceUnavailableError
from predmaint_api.ml.gateway import (
    AI4I_TASK,
    InferenceGateway,
    cmapss_task,
    training_range_warnings,
)
from predmaint_api.repositories.core import (
    MachineRepository,
    ModelVersionRepository,
    ReadingRepository,
)
from predmaint_api.repositories.operations import PredictionRepository
from predmaint_api.schemas.common import PageParams
from predmaint_api.schemas.predictions import (
    AutoTicketOut,
    EngineCycle,
    HealthAssessmentRequest,
    SnapshotReading,
)
from predmaint_api.schemas.resources import ModelSyncOut
from predmaint_api.services.base import AuditService, RequestContext, utcnow
from predmaint_api.services.events import EventService
from predmaint_api.services.machines import MachineService, require_active, require_profile
from predmaint_api.services.maintenance import MaintenanceService

logger = logging.getLogger(__name__)


class ModelRegistryService:
    """Mirrors the ML model registry (files on disk) into ``model_versions``."""

    def __init__(self, session: Session, gateway: InferenceGateway) -> None:
        self.session = session
        self.gateway = gateway
        self.models = ModelVersionRepository(session)

    def sync(self, *, commit: bool = True) -> ModelSyncOut:
        """Register new model versions and mark which one is live for each task."""
        registered = updated = 0
        active: dict[str, str] = {}
        problems: list[str] = []
        on_disk = self.gateway.registered_models()
        for entry in on_disk:
            task, version = entry["task"], entry["version"]
            if not entry["ok"]:
                problems.append(f"{task}@{version}: {'; '.join(entry['problems'])}")
            row = self.models.find(task, version)
            trained_at = (
                datetime.fromisoformat(entry["created_at"]) if entry.get("created_at") else None
            )
            if row is None:
                row = self.models.add(
                    ModelVersion(
                        task=task,
                        version=version,
                        selected_model=entry.get("selected_model"),
                        dataset_name=entry.get("dataset_name"),
                        dataset_version=entry.get("dataset_version"),
                        trained_at=trained_at,
                        metrics=entry["metrics"],
                        details=entry["details"],
                        artifacts_ok=entry["ok"],
                        is_active=False,
                        stage=entry["stage"],
                    )
                )
                registered += 1
            else:
                if row.artifacts_ok != entry["ok"]:
                    row.artifacts_ok = entry["ok"]
                    updated += 1
                if row.stage != entry["stage"]:
                    row.stage = entry["stage"]
                    updated += 1
            # Active means "in production" (lifecycle.json), not "newest built".
            if entry["is_production"]:
                active[task] = version
                if not row.is_active:
                    # Clear the old live version first: the partial unique
                    # index allows only one per task.
                    self.models.deactivate_others(task, version)
                    self.session.flush()
                    row.is_active = True
                    self.session.flush()
                    updated += 1
        for task in {e["task"] for e in on_disk} - set(active):
            self.models.deactivate_others(task, "")  # nothing is in production
        if commit:
            self.session.commit()
        return ModelSyncOut(
            registered=registered, updated=updated, active=active, problems=problems
        )

    def resolve(self, task: str, version: str) -> ModelVersion:
        """The row for the model version that just produced a prediction.

        A model trained after the last sync is registered on the fly. Does not
        commit.
        """
        row = self.models.find(task, version)
        if row is None:
            self.sync(commit=False)
            row = self.models.find(task, version)
        if row is None:
            raise ServiceUnavailableError(f"Model {task}@{version} is not in the registry.")
        return row

    def list(self, *, task: str | None, active_only: bool) -> Sequence[ModelVersion]:
        return self.models.list(task=task, active_only=active_only)

    def get(self, model_id: int) -> ModelVersion:
        row = self.models.get(model_id)
        if row is None:
            raise NotFoundError("Model version not found.")
        return row


@dataclass(frozen=True)
class AssessmentOutcome:
    """What recording a health assessment produced."""

    assessment: MachineHealthAssessment
    result: EngineHealthAssessment
    """The inference engine's output the assessment was stored from."""
    ticket: AutoTicketOut | None
    events: list[dict[str, Any]]


def _engine_records(readings: Sequence[SensorReading]) -> list[dict[str, Any]]:
    return [{"time_cycles": reading.cycle, **reading.values} for reading in readings]


class PredictionService:
    def __init__(
        self,
        session: Session,
        settings: ApiSettings,
        gateway: InferenceGateway,
        context: RequestContext,
    ) -> None:
        self.session = session
        self.gateway = gateway
        self.machines = MachineRepository(session)
        self.readings = ReadingRepository(session)
        self.predictions = PredictionRepository(session)
        self.registry = ModelRegistryService(session, gateway)
        self.machine_service = MachineService(session, context)
        self.maintenance = MaintenanceService(session, settings, context)
        self.audit = AuditService(session, context)
        self.events = EventService(session)

    # --- shared steps (none of these commit) ---

    def _machine(self, machine_id: int, profile: MonitoringProfile, what: str) -> Machine:
        # Locked for the rest of the transaction: predictions for one machine
        # are applied one at a time, in order.
        machine = self.machines.get(machine_id, for_update=True)
        if machine is None:
            raise NotFoundError("Machine not found.")
        require_profile(machine, profile, what)
        require_active(machine)
        return machine

    def _engine_history(
        self, machine: Machine, cycles: list[EngineCycle] | None, actor: User
    ) -> Sequence[SensorReading]:
        if cycles:
            self.machine_service.add_cycles(machine, cycles, actor)
        history = self.readings.cycle_history(machine.id)
        if not history:
            raise InvalidInputError(
                "This engine has no stored cycles. Send 'cycles' with the request, or store "
                "them first through the sensor-readings endpoint."
            )
        return history

    def store_failure(
        self,
        machine: Machine,
        reading: SensorReading,
        result: FailurePredictionResult,
        actor: User,
        assessment: MachineHealthAssessment | None = None,
    ) -> FailurePrediction:
        row: FailurePrediction = self.predictions.add(
            FailurePrediction(
                machine_id=machine.id,
                model_version=self.registry.resolve(AI4I_TASK, result.model_version),
                sensor_reading_id=reading.id,
                health_assessment_id=assessment.id if assessment else None,
                requested_by_id=actor.id,
                failure_probability=result.failure_probability,
                is_failure_predicted=result.is_failure_predicted,
                decision_threshold=result.decision_threshold,
                risk_level=RiskLevel(result.risk_level),
                model_family=result.model_family,
                top_factors=[factor.model_dump() for factor in result.top_factors],
            )
        )
        return row

    def store_anomaly(
        self,
        machine: Machine,
        reading: SensorReading,
        result: AnomalyDetectionResult,
        actor: User,
        assessment: MachineHealthAssessment | None = None,
    ) -> AnomalyEvent:
        row: AnomalyEvent = self.predictions.add(
            AnomalyEvent(
                machine_id=machine.id,
                model_version=self.registry.resolve(AI4I_TASK, result.model_version),
                sensor_reading_id=reading.id,
                health_assessment_id=assessment.id if assessment else None,
                requested_by_id=actor.id,
                anomaly_score=result.anomaly_score,
                is_anomaly=result.is_anomaly,
                anomaly_threshold=result.anomaly_threshold,
                top_deviating_features=[f.model_dump() for f in result.top_deviating_features],
            )
        )
        return row

    def store_rul(
        self,
        machine: Machine,
        reading: SensorReading,
        result: RulPredictionResult,
        actor: User,
        assessment: MachineHealthAssessment | None = None,
    ) -> RulPrediction:
        row: RulPrediction = self.predictions.add(
            RulPrediction(
                machine_id=machine.id,
                model_version=self.registry.resolve(
                    cmapss_task(result.subset), result.model_version
                ),
                sensor_reading_id=reading.id,
                health_assessment_id=assessment.id if assessment else None,
                requested_by_id=actor.id,
                subset=result.subset,
                observed_cycles=result.observed_cycles,
                predicted_rul_cycles=result.predicted_rul_cycles,
                rul_upper_cap=result.rul_upper_cap,
                risk_level=RiskLevel(result.risk_level),
                model_family=result.model_family,
                top_factors=[factor.model_dump() for factor in result.top_factors],
            )
        )
        return row

    # --- use cases ---

    def predict_failure(
        self, machine_id: int, snapshot: SnapshotReading, actor: User
    ) -> tuple[FailurePrediction, str, list[str]]:
        machine = self._machine(machine_id, MonitoringProfile.AI4I_SNAPSHOT, "Failure predictions")
        inputs = snapshot.model_inputs()
        result = self.gateway.predict_failure(inputs)
        reading = self.machine_service.add_snapshot(machine, snapshot, actor)
        row = self.store_failure(machine, reading, result, actor)
        self.session.commit()
        return row, result.explainability_note, training_range_warnings(inputs)

    def detect_anomaly(
        self, machine_id: int, snapshot: SnapshotReading, actor: User
    ) -> tuple[AnomalyEvent, str, list[str]]:
        machine = self._machine(machine_id, MonitoringProfile.AI4I_SNAPSHOT, "Anomaly detection")
        inputs = snapshot.model_inputs()
        result = self.gateway.detect_anomaly(inputs)
        reading = self.machine_service.add_snapshot(machine, snapshot, actor)
        row = self.store_anomaly(machine, reading, result, actor)
        self.session.commit()
        return row, result.interpretation_note, training_range_warnings(inputs)

    def predict_rul(
        self, machine_id: int, cycles: list[EngineCycle] | None, actor: User
    ) -> tuple[RulPrediction, str]:
        machine = self._machine(machine_id, MonitoringProfile.CMAPSS_ENGINE, "RUL predictions")
        history = self._engine_history(machine, cycles, actor)
        row, result = self.rul_from_history(machine, history, actor)
        self.session.commit()
        return row, result.explainability_note

    def rul_from_history(
        self, machine: Machine, history: Sequence[SensorReading], actor: User
    ) -> tuple[RulPrediction, RulPredictionResult]:
        """Estimate RUL from stored cycles and store the result. Does not commit."""
        subset = machine.machine_type.cmapss_subset or "FD001"
        result = self.gateway.predict_rul(_engine_records(history), subset)
        return self.store_rul(machine, history[-1], result, actor), result

    def assess_health(
        self, machine_id: int, request: HealthAssessmentRequest, actor: User
    ) -> tuple[MachineHealthAssessment, list[str], AutoTicketOut | None]:
        """Assess a machine, store the result, and open a ticket if the risk warrants it."""
        machine = self.machines.get(machine_id, for_update=True)
        if machine is None:
            raise NotFoundError("Machine not found.")
        require_active(machine)
        profile = machine.machine_type.monitoring_profile
        warnings: list[str] = []

        if profile is MonitoringProfile.AI4I_SNAPSHOT:
            if request.snapshot is None:
                raise InvalidInputError(
                    f"Machine type '{machine.machine_type.code}' is assessed from a 'snapshot'."
                )
            inputs = request.snapshot.model_inputs()
            warnings = training_range_warnings(inputs)
            reading = self.machine_service.add_snapshot(machine, request.snapshot, actor)
            outcome = self.assess_snapshot(machine, reading, inputs, actor)
        else:
            if request.snapshot is not None:
                raise InvalidInputError(
                    f"Machine type '{machine.machine_type.code}' is assessed from engine 'cycles'."
                )
            history = self._engine_history(machine, request.cycles, actor)
            outcome = self.assess_engine(machine, history, actor)

        self.session.commit()
        stored = self.predictions.get_assessment(outcome.assessment.id)
        assert stored is not None
        return stored, warnings, outcome.ticket

    # --- assessment steps shared by the REST use case and the stream processor ---

    def assess_snapshot(
        self, machine: Machine, reading: SensorReading, inputs: dict[str, Any], actor: User
    ) -> AssessmentOutcome:
        """Run the snapshot models on a stored reading and record the assessment.

        Does not commit. The caller holds the machine row lock.
        """
        return self._record_assessment(
            machine, reading, self.gateway.assess_health(snapshot=inputs), actor
        )

    def assess_engine(
        self, machine: Machine, history: Sequence[SensorReading], actor: User
    ) -> AssessmentOutcome:
        """Run the RUL model on an engine's stored history and record the assessment.

        Does not commit. The caller holds the machine row lock.
        """
        result = self.gateway.assess_health(
            cycles=_engine_records(history), subset=machine.machine_type.cmapss_subset
        )
        return self._record_assessment(machine, history[-1], result, actor)

    def _record_assessment(
        self,
        machine: Machine,
        reading: SensorReading,
        result: EngineHealthAssessment,
        actor: User,
    ) -> AssessmentOutcome:
        """Store an assessment with its predictions, then act on it.

        Acting on it means: update the machine's risk level, raise events for
        whatever changed, and open or escalate the automatic ticket.
        """
        assessment: MachineHealthAssessment = self.predictions.add(
            MachineHealthAssessment(
                machine_id=machine.id,
                mode=AssessmentMode(result.assessment_mode),
                overall_risk_level=RiskLevel(result.overall_risk_level),
                recommended_action=result.recommended_action,
                methodology_note=result.methodology_note,
                requested_by_id=actor.id,
            )
        )
        evidence: list[str] = []
        if result.failure_prediction is not None:
            self.store_failure(machine, reading, result.failure_prediction, actor, assessment)
            evidence.append(
                f"failure probability {result.failure_prediction.failure_probability:.1%}"
            )
        if result.anomaly_detection is not None:
            self.store_anomaly(machine, reading, result.anomaly_detection, actor, assessment)
            if result.anomaly_detection.is_anomaly:
                evidence.append(
                    "anomalous operating state "
                    f"(score {result.anomaly_detection.anomaly_score:.2f})"
                )
        if result.rul_prediction is not None:
            self.store_rul(machine, reading, result.rul_prediction, actor, assessment)
            evidence.append(
                f"predicted remaining useful life "
                f"{result.rul_prediction.predicted_rul_cycles:.0f} cycles"
            )

        previous_risk = machine.current_risk_level
        machine.current_risk_level = assessment.overall_risk_level
        machine.last_assessed_at = utcnow()
        if previous_risk is not assessment.overall_risk_level:
            self.audit.record(
                actor=actor,
                action="machine.risk_changed",
                entity_type="machine",
                entity_id=machine.id,
                changes={
                    "risk_level": {"from": previous_risk, "to": assessment.overall_risk_level},
                    "health_assessment_id": assessment.id,
                },
            )
        events = self.events.health_transitions(
            machine,
            previous_risk,
            assessment,
            failure=result.failure_prediction,
            anomaly=result.anomaly_detection,
            rul=result.rul_prediction,
            reading_id=reading.id,
        )
        ticket = self.maintenance.handle_assessment(
            machine, assessment, "Model evidence: " + "; ".join(evidence) + "."
        )
        return AssessmentOutcome(assessment, result, ticket, events)

    # --- history ---

    def failure_history(
        self, params: PageParams, **filters: Any
    ) -> tuple[Sequence[FailurePrediction], int]:
        return self.predictions.failure_history(params, **filters)

    def anomaly_history(
        self, params: PageParams, **filters: Any
    ) -> tuple[Sequence[AnomalyEvent], int]:
        return self.predictions.anomaly_history(params, **filters)

    def rul_history(
        self, params: PageParams, **filters: Any
    ) -> tuple[Sequence[RulPrediction], int]:
        return self.predictions.rul_history(params, **filters)

    def health_history(
        self, machine_id: int, params: PageParams, **filters: Any
    ) -> tuple[Sequence[MachineHealthAssessment], int]:
        if self.machines.get(machine_id) is None:
            raise NotFoundError("Machine not found.")
        return self.predictions.health_history(params, machine_id=machine_id, **filters)

    def get_assessment(self, assessment_id: int) -> MachineHealthAssessment:
        assessment = self.predictions.get_assessment(assessment_id)
        if assessment is None:
            raise NotFoundError("Health assessment not found.")
        return assessment
