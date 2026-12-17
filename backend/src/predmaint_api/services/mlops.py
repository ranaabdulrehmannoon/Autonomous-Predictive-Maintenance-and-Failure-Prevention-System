"""MLOps use cases of the API: lifecycle, experiments, drift, live performance, retraining.

The model lifecycle itself (which version serves, promotion and rollback
rules, acceptance evaluations) lives in :mod:`predmaint.mlops`; this service
exposes it with authorisation, auditing and the database mirror
(``model_versions``). Drift reports, ground-truth outcomes and retraining runs
are stored in the database.

Drift and performance are kept strictly apart: drift compares input
distributions with the training data; performance is measured only where a
ground-truth outcome exists, and is reported as "insufficient ground truth"
otherwise.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
from sqlalchemy import Integer, and_, cast, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from predmaint.data import schemas as ml_schemas
from predmaint.data.loaders import load_ai4i
from predmaint.mlops import drift, gate, labels, lifecycle, retrain
from predmaint.models.registry import (
    ModelEntry,
    ModelRegistryError,
    list_registered_models,
    load_model_metadata,
)
from predmaint_api.config import ApiSettings
from predmaint_api.db.enums import (
    DriftStatus,
    LabelOrigin,
    MonitoringProfile,
    NotificationSeverity,
    NotificationType,
    ReadingSource,
    RetrainingOutcome,
    RetrainingStatus,
    RetrainingTrigger,
)
from predmaint_api.db.models import (
    DriftBaseline,
    DriftReport,
    FailurePrediction,
    Machine,
    MachineType,
    ModelVersion,
    PredictionOutcome,
    RetrainingRun,
    RulPrediction,
    SensorReading,
    User,
)
from predmaint_api.errors import (
    ConflictError,
    InvalidInputError,
    NotFoundError,
    ServiceUnavailableError,
)
from predmaint_api.ml.gateway import InferenceGateway
from predmaint_api.schemas.common import PageParams
from predmaint_api.services.base import AuditService, NotificationService, RequestContext, utcnow
from predmaint_api.services.predictions import ModelRegistryService

logger = logging.getLogger(__name__)

TASKS: tuple[str, ...] = ("ai4i", "cmapss_fd001", "cmapss_fd002", "cmapss_fd003", "cmapss_fd004")
AUXILIARY_CHANNELS: tuple[str, ...] = ("vibration_mm_s", "pressure_bar")
"""Simulated CNC channels that no training dataset contains."""

LABEL_ORIGIN_BY_SOURCE = {
    ReadingSource.SENSOR: LabelOrigin.RECORDED,
    ReadingSource.MANUAL: LabelOrigin.RECORDED,
    ReadingSource.SIMULATED: LabelOrigin.SIMULATED,
    ReadingSource.DATASET_REPLAY: LabelOrigin.DATASET,
}


def _check_task(task: str) -> str:
    if task not in TASKS:
        raise NotFoundError(f"Unknown model task {task!r}.")
    return task


def _round(value: float | None, digits: int = 4) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(value, digits)


class MlopsService:
    def __init__(
        self,
        session: Session,
        settings: ApiSettings,
        gateway: InferenceGateway,
        context: RequestContext,
    ) -> None:
        self.session = session
        self.settings = settings
        self.gateway = gateway
        self.ml = gateway.settings
        self.audit = AuditService(session, context)
        self.notifications = NotificationService(session)

    # --- lifecycle --------------------------------------------------------------

    def task_lifecycle(self, task: str) -> dict[str, Any]:
        _check_task(task)
        if not (self.ml.registry_dir / task).is_dir():
            raise NotFoundError(f"No models are registered for {task}.")
        status = lifecycle.task_status(self.ml, task)
        for version in status["versions"]:
            metadata = load_model_metadata(self.ml.registry_dir / task / version["version"])
            version["test_metrics"] = metadata.get("test_metrics", {})
        return status

    def evaluation(self, task: str, evaluation_id: str) -> dict[str, Any]:
        _check_task(task)
        try:
            return lifecycle.get_evaluation(self.ml, task, evaluation_id)
        except lifecycle.LifecycleError as exc:
            raise NotFoundError(str(exc)) from exc

    def evaluate(self, task: str, version: str, actor: User) -> dict[str, Any]:
        """Evaluate a candidate against production. Changes nothing that serves."""
        _check_task(task)
        try:
            report = gate.evaluate_candidate(self.ml, task, version, actor=f"user:{actor.id}")
        except ModelRegistryError as exc:
            raise InvalidInputError(f"The evaluation could not run: {exc}") from exc
        self.audit.record(
            actor=actor,
            action="model.evaluate",
            entity_type="model_version",
            entity_id=self._model_row_id(task, version),
            changes={
                "task": task,
                "version": version,
                "passed": report["passed"],
                "evaluation_id": report["evaluation_id"],
            },
        )
        ModelRegistryService(self.session, self.gateway).sync(commit=False)
        self.session.commit()
        return report

    def _model_row_id(self, task: str, version: str) -> int | None:
        return self.session.scalar(
            select(ModelVersion.id).where(
                ModelVersion.task == task, ModelVersion.version == version
            )
        )

    def _after_change(
        self, task: str, event: dict[str, Any], actor: User, action: str
    ) -> dict[str, Any]:
        ModelRegistryService(self.session, self.gateway).sync(commit=False)
        self.audit.record(
            actor=actor,
            action=action,
            entity_type="model_version",
            entity_id=self._model_row_id(task, event["version"]),
            changes={
                "task": task,
                "from": event["previous"],
                "to": event["version"],
                "reason": event["reason"],
            },
        )
        verb = "rolled back to" if event["action"] == "rollback" else "promoted to production:"
        self.notifications.notify(
            self.notifications.maintenance_staff(),
            type=NotificationType.MODEL_LIFECYCLE,
            severity=NotificationSeverity.WARNING
            if event["action"] == "rollback"
            else NotificationSeverity.INFO,
            title=f"Model {task} {verb} {event['version']}",
            message=f"Previous production version: {event['previous']}. Reason: {event['reason']}",
            exclude=actor,
        )
        self.session.commit()
        synced, error = True, None
        if self.ml.mlflow_tracking_uri:
            from predmaint.mlops import tracking

            try:
                tracking.sync_lifecycle(self.ml, task)
            except tracking.TrackingError as exc:
                synced, error = False, str(exc)
                logger.warning("MLflow alias for %s not updated: %s", task, exc)
        else:
            synced, error = False, "MLflow is not configured"
        return {"task": task, "event": event, "mlflow_synced": synced, "mlflow_error": error}

    def promote(
        self, task: str, version: str, *, reason: str, evaluation_id: str | None, actor: User
    ) -> dict[str, Any]:
        _check_task(task)
        try:
            event = lifecycle.promote(
                self.ml, task, version, actor=f"user:{actor.id} ({actor.email})",
                reason=reason, evaluation_id=evaluation_id,
            )  # fmt: skip
        except lifecycle.LifecycleError as exc:
            raise ConflictError(str(exc)) from exc
        except ModelRegistryError as exc:
            raise InvalidInputError(str(exc)) from exc
        return self._after_change(task, event, actor, "model.promote")

    def rollback(self, task: str, *, to: str | None, reason: str, actor: User) -> dict[str, Any]:
        _check_task(task)
        try:
            event = lifecycle.rollback(
                self.ml, task, actor=f"user:{actor.id} ({actor.email})", reason=reason, to=to,
                check=lambda version: gate.smoke_test(self.ml, task, version),
            )  # fmt: skip
        except lifecycle.LifecycleError as exc:
            raise ConflictError(str(exc)) from exc
        except ModelRegistryError as exc:
            raise InvalidInputError(str(exc)) from exc
        return self._after_change(task, event, actor, "model.rollback")

    # --- MLflow ---------------------------------------------------------------

    def mlflow_status(self) -> dict[str, Any]:
        from predmaint.mlops import tracking

        status = tracking.server_status(self.ml)
        uri = status.get("uri")
        # The tracking URI may be an internal address (http://mlflow:5000 in Docker);
        # the dashboard links to the address a browser can reach.
        public = self.settings.mlops_mlflow_ui_url
        status["ui_url"] = public or (uri if uri and str(uri).startswith("http") else None)
        return status

    def experiments(self, task: str | None, limit: int) -> list[dict[str, Any]]:
        from predmaint.mlops import tracking

        if task is not None:
            _check_task(task)
        if not self.ml.mlflow_tracking_uri:
            raise ServiceUnavailableError("MLflow is not configured (PDM_MLFLOW_TRACKING_URI).")
        try:
            runs = tracking.recent_runs(self.ml, task=task, limit=limit)
        except tracking.TrackingError as exc:
            raise ServiceUnavailableError(f"MLflow is not reachable: {exc}") from exc
        for run in runs:
            for key in ("start_time", "end_time"):
                value = run.get(key)
                run[key] = (
                    datetime.fromtimestamp(value / 1000, tz=utcnow().tzinfo) if value else None
                )
        return runs

    # --- overview --------------------------------------------------------------

    def overview(self) -> dict[str, Any]:
        tasks = []
        latest_drift = {r.scope: r for r in self.latest_drift_reports()}
        # One registry listing (with its checksum pass) shared by every task.
        listing = list_registered_models(self.ml.registry_dir)
        for task in TASKS:
            if not (self.ml.registry_dir / task).is_dir():
                continue
            status = lifecycle.task_status(self.ml, task, entries=listing)
            production = status["production"]
            meta: dict[str, Any] = {}
            if production:
                meta = load_model_metadata(self.ml.registry_dir / task / production)
            versions = status["versions"]
            newest = versions[0] if versions else None
            evaluations = lifecycle.list_evaluations(self.ml, task)
            last_run = self.session.scalars(
                select(RetrainingRun)
                .where(RetrainingRun.task == task)
                .order_by(RetrainingRun.created_at.desc())
                .limit(1)
            ).first()
            tasks.append(
                {
                    "task": task,
                    "managed": status["managed"],
                    "production_version": production,
                    "selected_model": meta.get("selected_model"),
                    "trained_at": meta.get("created_at"),
                    "test_metrics": meta.get("test_metrics", {}),
                    "latest_version": newest["version"] if newest else None,
                    "latest_trained_at": newest["created_at"] if newest else None,
                    "candidates": sum(v["stage"] == "candidate" for v in versions),
                    "rejected": sum(v["stage"] == "rejected" for v in versions),
                    "latest_evaluation": lifecycle._evaluation_summary(evaluations[0])
                    if evaluations
                    else None,
                    "last_change": status["history"][0] if status["history"] else None,
                    "last_retraining": last_run,
                    "drift": self.brief(latest_drift[task]) if task in latest_drift else None,
                }
            )
        last_check = self.session.scalar(select(func.max(DriftReport.created_at)))
        last_retraining = self.session.scalar(select(func.max(RetrainingRun.finished_at)))
        return {
            "tasks": tasks,
            "mlflow": self.mlflow_status(),
            "monitor_enabled": self.settings.mlops_monitor_enabled,
            "drift_interval_minutes": self.settings.mlops_drift_interval_minutes,
            "drift_window_hours": self.settings.mlops_drift_window_hours,
            "auto_promote": self.ml.mlops_auto_promote,
            "retraining_enabled": self.settings.mlops_retraining_enabled,
            "retrain_policy": self.settings.mlops_retrain_policy.model_dump(),
            "acceptance": self.ml.mlops_acceptance.model_dump(),
            "drift_thresholds": self.ml.drift_thresholds.model_dump(),
            "last_drift_check": last_check,
            "last_retraining": last_retraining,
        }

    # --- drift ------------------------------------------------------------------

    @staticmethod
    def brief(report: DriftReport) -> dict[str, Any]:
        summary = drift.summarise({"features": report.features}) if report.features else {}
        return {
            "id": report.id,
            "created_at": report.created_at,
            "scope": report.scope,
            "status": report.status,
            "model_version": report.model_version,
            "dataset_version": report.dataset_version,
            "window_start": report.window_start,
            "window_end": report.window_end,
            "samples": report.samples,
            "machine_count": report.machine_count,
            "data_origins": report.data_origins,
            "drifted_features": report.drifted_features,
            "feature_summary": summary,
            "auxiliary_status": (report.auxiliary or {}).get("status"),
            "recommendation": report.recommendation,
            "triggered_by": report.triggered_by,
            "machine_filter": report.machine_filter,
        }

    @staticmethod
    def detail(report: DriftReport) -> dict[str, Any]:
        return {
            **MlopsService.brief(report),
            "features": report.features,
            "auxiliary": report.auxiliary,
            "thresholds": report.thresholds,
        }

    def latest_drift_reports(self) -> Sequence[DriftReport]:
        latest = (
            select(DriftReport.scope, func.max(DriftReport.id).label("id"))
            .where(DriftReport.machine_filter.is_(None))
            .group_by(DriftReport.scope)
            .subquery()
        )
        return self.session.scalars(
            select(DriftReport)
            .join(latest, DriftReport.id == latest.c.id)
            .order_by(DriftReport.scope)
        ).all()

    def drift_history(
        self, scope: str | None, params: PageParams
    ) -> tuple[Sequence[DriftReport], int]:
        statement = select(DriftReport)
        if scope:
            statement = statement.where(DriftReport.scope == _check_task(scope))
        total = self.session.scalar(select(func.count()).select_from(statement.subquery())) or 0
        items = self.session.scalars(
            statement.order_by(DriftReport.created_at.desc(), DriftReport.id.desc())
            .offset(params.offset)
            .limit(params.page_size)
        ).all()
        return items, total

    def drift_report(self, report_id: int) -> DriftReport:
        report = self.session.get(DriftReport, report_id)
        if report is None:
            raise NotFoundError("Drift report not found.")
        return report

    def _scope_filter(self, scope: str) -> Any:
        if scope == "ai4i":
            return MachineType.monitoring_profile == MonitoringProfile.AI4I_SNAPSHOT
        subset = scope.removeprefix("cmapss_").upper()
        return and_(
            MachineType.monitoring_profile == MonitoringProfile.CMAPSS_ENGINE,
            MachineType.cmapss_subset == subset,
        )

    def _readings(
        self,
        scope: str,
        start: datetime,
        end: datetime,
        machine_ids: Sequence[int] | None,
    ) -> list[tuple[dict[str, Any], ReadingSource, int]]:
        statement = (
            select(SensorReading.values, SensorReading.source, SensorReading.machine_id)
            .join(Machine, Machine.id == SensorReading.machine_id)
            .join(MachineType, MachineType.id == Machine.machine_type_id)
            .where(self._scope_filter(scope))
            .where(SensorReading.recorded_at >= start, SensorReading.recorded_at <= end)
            .order_by(SensorReading.recorded_at.desc())
            .limit(self.settings.mlops_drift_max_readings)
        )
        if machine_ids:
            statement = statement.where(SensorReading.machine_id.in_(list(machine_ids)))
        return [(row[0], row[1], row[2]) for row in self.session.execute(statement)]

    def _reference(self, task: str) -> tuple[dict[str, Any], str, str]:
        production = lifecycle.production_version(self.ml, task)
        if production is None:
            raise ModelRegistryError(f"{task} has no production model")
        directory = self.ml.registry_dir / task / production
        metadata = load_model_metadata(directory)
        dataset_version = str(metadata["dataset_version"])
        try:
            reference = drift.load_reference(self.ml, task, dataset_version)
        except drift.DriftError:
            entry = ModelEntry(
                task=task, version=production, directory=directory, metadata=metadata
            )
            drift.ensure_reference(self.ml, entry)
            reference = drift.load_reference(self.ml, task, dataset_version)
        return reference, production, dataset_version

    @staticmethod
    def _frame(scope: str, values: list[dict[str, Any]]) -> pd.DataFrame:
        frame = pd.DataFrame.from_records(values) if values else pd.DataFrame()
        if scope != "ai4i":
            return frame
        required = [ml_schemas.AI4I_TYPE, *ml_schemas.AI4I_SENSORS]
        if frame.empty or any(c not in frame.columns for c in required):
            return pd.DataFrame(columns=list(drift.AI4I_DRIFT_FEATURES))
        complete = frame.dropna(subset=required)
        return drift.ai4i_frame(complete) if len(complete) else pd.DataFrame()

    def check_drift(
        self,
        *,
        scope: str | None = None,
        machine_ids: Sequence[int] | None = None,
        window_hours: float | None = None,
        triggered_by: str,
        commit: bool = True,
    ) -> list[DriftReport]:
        """Compare recent readings of each scope with the production model's training data."""
        scopes = (
            [_check_task(scope)]
            if scope
            else [t for t in TASKS if lifecycle.production_version(self.ml, t) is not None]
        )
        end = utcnow()
        start = end - timedelta(hours=window_hours or self.settings.mlops_drift_window_hours)
        thresholds = self.ml.drift_thresholds
        reports = []
        for task in scopes:
            try:
                reference, production, dataset_version = self._reference(task)
            except ModelRegistryError as exc:
                logger.warning("Drift check of %s skipped: %s", task, exc)
                continue
            rows = self._readings(task, start, end, machine_ids)
            frame = self._frame(task, [r[0] for r in rows])
            assessment = drift.assess(reference, frame, thresholds)
            auxiliary: dict[str, Any] = {}
            if task == "ai4i":
                auxiliary = self._auxiliary(rows, thresholds)
            report = DriftReport(
                scope=task,
                status=DriftStatus(assessment["status"]),
                model_version=production,
                dataset_version=dataset_version,
                window_start=start,
                window_end=end,
                samples=len(frame),
                machine_count=len({r[2] for r in rows}),
                data_origins=dict(Counter(str(r[1]) for r in rows)),
                drifted_features=assessment["drifted_features"],
                features=assessment["features"],
                auxiliary=auxiliary,
                thresholds=assessment["thresholds"],
                recommendation={},
                triggered_by=triggered_by,
                machine_filter=list(machine_ids) if machine_ids else None,
            )
            self.session.add(report)
            self.session.flush()
            recommendation = self.recommend(report)
            if triggered_by == "schedule" and report.status == DriftStatus.DRIFT:
                self.notifications.notify(
                    self.notifications.maintenance_staff(),
                    type=NotificationType.MODEL_LIFECYCLE,
                    severity=NotificationSeverity.WARNING,
                    title=f"Data drift detected on {report.scope}",
                    message=(
                        f"Drifted features: {', '.join(report.drifted_features)}. "
                        f"Recommendation: {recommendation.get('action', 'none')}."
                    ),
                )
            if (
                triggered_by == "schedule"
                and self.settings.mlops_retrain_policy.auto_retrain
                and self.settings.mlops_retraining_enabled
                and recommendation.get("action") == "retrain_recommended"
            ):
                with contextlib.suppress(ConflictError, ServiceUnavailableError):
                    queued = self.request_retraining(
                        task=report.scope,
                        reason=(
                            "Automatic retraining triggered by consecutive scheduled drift "
                            f"reports ({', '.join(report.drifted_features)})."
                        ),
                        include_labels=True,
                        overrides={},
                        actor=None,
                        trigger=RetrainingTrigger.DRIFT,
                        commit=False,
                    )
                    recommendation = {**recommendation, "queued_retraining_run_id": queued.id}
            report.recommendation = recommendation
            reports.append(report)
        if commit:
            self.session.commit()
        return reports

    def _auxiliary(
        self, rows: list[tuple[dict[str, Any], ReadingSource, int]], thresholds: Any
    ) -> dict[str, Any]:
        baseline = self.session.scalars(
            select(DriftBaseline)
            .where(DriftBaseline.scope == "ai4i")
            .order_by(DriftBaseline.created_at.desc())
            .limit(1)
        ).first()
        if baseline is None:
            return {
                "status": "no_baseline",
                "channels": list(AUXILIARY_CHANNELS),
                "note": "No model uses these channels and no training data contains them. "
                "Capture a production baseline (admin) to monitor them for drift.",
            }
        frame = pd.DataFrame.from_records([r[0] for r in rows]) if rows else pd.DataFrame()
        result = drift.assess(baseline.reference, frame, thresholds)
        return {
            **result,
            "baseline_id": baseline.id,
            "baseline_window": [baseline.window_start.isoformat(), baseline.window_end.isoformat()],
            "note": "Compared with a production baseline, not training data: no model uses "
            "these channels.",
        }

    def capture_baseline(
        self,
        *,
        actor: User,
        window_hours: float | None,
        machine_ids: Sequence[int] | None,
    ) -> DriftBaseline:
        end = utcnow()
        start = end - timedelta(hours=window_hours or self.settings.mlops_drift_window_hours)
        rows = self._readings("ai4i", start, end, machine_ids)
        frame = pd.DataFrame.from_records([r[0] for r in rows]) if rows else pd.DataFrame()
        present = [c for c in AUXILIARY_CHANNELS if c in frame.columns]
        minimum = self.ml.drift_thresholds.min_samples
        if not present or frame[present].notna().sum().min() < minimum:
            raise InvalidInputError(
                f"A baseline needs at least {minimum} readings with {list(AUXILIARY_CHANNELS)} "
                f"in the window; found {len(frame)} readings."
            )
        reference = drift.build_reference(
            frame,
            numeric=present,
            meta={
                "task": "ai4i",
                "source": "production_baseline",
                "window": [start.isoformat(), end.isoformat()],
            },
        )
        baseline = DriftBaseline(
            scope="ai4i",
            window_start=start,
            window_end=end,
            samples=len(frame),
            reference=reference,
            created_by_id=actor.id,
        )
        self.session.add(baseline)
        self.session.flush()
        self.audit.record(
            actor=actor, action="drift.baseline", entity_type="drift_baseline",
            entity_id=baseline.id, changes={"samples": len(frame), "channels": present},
        )  # fmt: skip
        self.session.commit()
        return baseline

    # --- retraining policy -----------------------------------------------------

    def new_labels_since_deployment(self, task: str) -> int:
        """Outcomes recorded since the current production model went into service."""
        if task != "ai4i":
            return 0
        history = lifecycle.load(self.ml, task)["history"]
        since = datetime.fromisoformat(history[-1]["at"]) if history else None
        statement = select(func.count(PredictionOutcome.id))
        if since is not None:
            statement = statement.where(PredictionOutcome.created_at > since)
        policy = self.settings.mlops_retrain_policy
        if not policy.allow_simulated_labels:
            statement = statement.where(PredictionOutcome.label_origin != LabelOrigin.SIMULATED)
        return int(self.session.scalar(statement) or 0)

    def recommend(self, report: DriftReport) -> dict[str, Any]:
        """What the retraining policy concludes from a drift report (does not act)."""
        policy = self.settings.mlops_retrain_policy
        drifted = len(report.drifted_features) >= policy.min_drifted_features
        if not drifted:
            return {"action": "none", "reasons": ["drift condition not met"]}
        recent = self.session.scalars(
            select(DriftReport)
            .where(DriftReport.scope == report.scope, DriftReport.machine_filter.is_(None))
            .where(DriftReport.triggered_by == "schedule")
            .order_by(DriftReport.created_at.desc())
            .limit(policy.consecutive_reports)
        ).all()
        consecutive = len(recent) >= policy.consecutive_reports and all(
            len(r.drifted_features) >= policy.min_drifted_features for r in recent
        )
        reasons = [
            f"{len(report.drifted_features)} drifted features "
            f"(policy: {policy.min_drifted_features})"
        ]
        if not consecutive:
            reasons.append(
                f"not yet {policy.consecutive_reports} consecutive scheduled reports with drift"
            )
            return {"action": "investigate", "reasons": reasons}
        if report.scope != "ai4i":
            reasons.append(
                "no labelled run-to-failure trajectories are collected for this model; drift "
                "alone cannot produce training labels"
            )
            return {"action": "retrain_blocked", "reasons": reasons}
        new_labels = self.new_labels_since_deployment(report.scope)
        if new_labels < policy.min_new_labels:
            reasons.append(
                f"{new_labels} new labelled outcomes since deployment "
                f"(policy: {policy.min_new_labels}); unlabelled readings are not training data"
            )
            return {"action": "retrain_blocked", "reasons": reasons, "new_labels": new_labels}
        cutoff = utcnow() - timedelta(hours=policy.cooldown_hours)
        recent_run = self.session.scalar(
            select(func.count(RetrainingRun.id)).where(
                RetrainingRun.task == report.scope, RetrainingRun.created_at > cutoff
            )
        )
        if recent_run:
            reasons.append(f"a retraining ran within the last {policy.cooldown_hours:g} hours")
            return {"action": "retrain_blocked", "reasons": reasons}
        reasons.append(f"{new_labels} new labelled outcomes available")
        return {"action": "retrain_recommended", "reasons": reasons, "new_labels": new_labels}

    # --- ground truth and performance -------------------------------------------

    def record_outcome(
        self,
        *,
        failure_prediction_id: int,
        failure_occurred: bool,
        failure_mode: str | None,
        observed_at: datetime | None,
        notes: str | None,
        actor: User,
    ) -> PredictionOutcome:
        prediction = self.session.get(FailurePrediction, failure_prediction_id)
        if prediction is None:
            raise NotFoundError("Failure prediction not found.")
        if failure_mode is not None and not failure_occurred:
            raise InvalidInputError("A failure mode can only be given when a failure occurred.")
        origin = LabelOrigin.RECORDED
        if prediction.sensor_reading_id is not None:
            reading = self.session.get(SensorReading, prediction.sensor_reading_id)
            if reading is not None:
                origin = LABEL_ORIGIN_BY_SOURCE.get(reading.source, LabelOrigin.RECORDED)
        outcome = PredictionOutcome(
            machine_id=prediction.machine_id,
            failure_prediction_id=prediction.id,
            failure_occurred=failure_occurred,
            failure_mode=failure_mode,
            label_origin=origin,
            observed_at=observed_at or utcnow(),
            notes=notes,
            recorded_by_id=actor.id,
        )
        self.session.add(outcome)
        try:
            self.session.flush()
        except IntegrityError as exc:
            self.session.rollback()
            raise ConflictError("An outcome is already recorded for this prediction.") from exc
        self.audit.record(
            actor=actor, action="outcome.record", entity_type="prediction_outcome",
            entity_id=outcome.id,
            changes={"failure_prediction_id": prediction.id, "failure_occurred": failure_occurred,
                     "label_origin": origin.value},
        )  # fmt: skip
        self.session.commit()
        return outcome

    @staticmethod
    def outcome_view(outcome: PredictionOutcome) -> dict[str, Any]:
        prediction = outcome.failure_prediction
        return {
            "id": outcome.id,
            "machine_id": outcome.machine_id,
            "failure_prediction_id": outcome.failure_prediction_id,
            "failure_occurred": outcome.failure_occurred,
            "failure_mode": outcome.failure_mode,
            "label_origin": outcome.label_origin,
            "observed_at": outcome.observed_at,
            "notes": outcome.notes,
            "recorded_by_id": outcome.recorded_by_id,
            "created_at": outcome.created_at,
            "predicted_failure": prediction.is_failure_predicted,
            "failure_probability": prediction.failure_probability,
            "model_version": prediction.model_version.version,
        }

    def list_outcomes(
        self, params: PageParams, machine_id: int | None
    ) -> tuple[Sequence[PredictionOutcome], int]:
        statement = select(PredictionOutcome)
        if machine_id is not None:
            statement = statement.where(PredictionOutcome.machine_id == machine_id)
        total = self.session.scalar(select(func.count()).select_from(statement.subquery())) or 0
        items = self.session.scalars(
            statement.order_by(PredictionOutcome.created_at.desc())
            .offset(params.offset)
            .limit(params.page_size)
        ).all()
        return items, total

    def performance(self, window_days: float | None) -> dict[str, Any]:
        since = utcnow() - timedelta(days=window_days) if window_days else None
        return {
            "window_days": window_days,
            "classification": self._classification_performance(since),
            "rul": self._rul_performance(since),
            "note": "Measured only on predictions with a ground-truth outcome. Without enough "
            "outcomes there is no verdict; drift alone is never reported as lower accuracy.",
        }

    def _classification_performance(self, since: datetime | None) -> list[dict[str, Any]]:
        policy = self.settings.mlops_performance
        statement = (
            select(
                ModelVersion.version,
                ModelVersion.metrics,
                PredictionOutcome.label_origin,
                FailurePrediction.is_failure_predicted,
                PredictionOutcome.failure_occurred,
            )
            .join(
                FailurePrediction, FailurePrediction.id == PredictionOutcome.failure_prediction_id
            )
            .join(ModelVersion, ModelVersion.id == FailurePrediction.model_version_id)
        )
        if since is not None:
            statement = statement.where(PredictionOutcome.observed_at >= since)
        groups: dict[tuple[str, str], dict[str, Any]] = {}
        for version, metrics, origin, predicted, actual in self.session.execute(statement):
            group = groups.setdefault(
                (version, str(origin)),
                {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "reference": (metrics or {}).get("test", {})},
            )
            key = ("tp" if actual else "fp") if predicted else ("fn" if actual else "tn")
            group[key] += 1
        out = []
        for (version, origin), g in sorted(groups.items()):
            labels_n = g["tp"] + g["fp"] + g["fn"] + g["tn"]
            failures = g["tp"] + g["fn"]
            precision = g["tp"] / (g["tp"] + g["fp"]) if g["tp"] + g["fp"] else None
            recall = g["tp"] / failures if failures else None
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision is not None and recall is not None and precision + recall > 0
                else None
            )
            enough = labels_n >= policy.min_labels and failures >= policy.min_failures
            reference = {k: g["reference"].get(k) for k in ("precision", "recall", "f1", "pr_auc")}
            degraded: bool | None = None
            detail = (
                f"{labels_n} labelled predictions with {failures} failures; a verdict needs "
                f"{policy.min_labels} and {policy.min_failures}."
            )
            if enough:
                drops = []
                if (
                    recall is not None
                    and reference["recall"] is not None
                    and (recall < reference["recall"] - policy.max_recall_drop)
                ):
                    drops.append(f"recall {recall:.3f} vs {reference['recall']:.3f} at training")
                if (
                    precision is not None
                    and reference["precision"] is not None
                    and (precision < reference["precision"] - policy.max_precision_drop)
                ):
                    drops.append(
                        f"precision {precision:.3f} vs {reference['precision']:.3f} at training"
                    )
                degraded = bool(drops)
                detail = (
                    "Measured performance is below the training evaluation: " + "; ".join(drops)
                    if drops
                    else "Measured performance is within tolerance of the training evaluation."
                )
            out.append(
                {
                    "task": "ai4i",
                    "model_version": version,
                    "label_origin": origin,
                    "status": "evaluated" if enough else "insufficient_ground_truth",
                    "labels": labels_n,
                    "failures": failures,
                    "true_positives": g["tp"],
                    "false_positives": g["fp"],
                    "false_negatives": g["fn"],
                    "true_negatives": g["tn"],
                    "precision": _round(precision),
                    "recall": _round(recall),
                    "f1": _round(f1),
                    "reference": reference,
                    "degraded": degraded,
                    "detail": detail,
                }
            )
        return out

    def _held_out_units(self, task: str, dataset_version: str | None) -> set[int] | None:
        if not dataset_version:
            return None
        from predmaint.pipelines import artifacts
        from predmaint.pipelines import cmapss as cmapss_pipeline

        subset = task.removeprefix("cmapss_").upper()
        directory = cmapss_pipeline.processed_parent(self.ml, subset) / dataset_version
        try:
            metadata = artifacts.load_metadata(directory)
        except OSError:
            return None
        return {int(u) for u in metadata["splits"]["val_units"]}

    def _rul_performance(self, since: datetime | None) -> list[dict[str, Any]]:
        policy = self.settings.mlops_performance
        true_rul = cast(SensorReading.context["replay"]["true_rul"].astext, Integer)
        unit = cast(SensorReading.context["replay"]["unit"].astext, Integer)
        statement = (
            select(
                ModelVersion.task,
                ModelVersion.version,
                ModelVersion.metrics,
                ModelVersion.dataset_version,
                RulPrediction.predicted_rul_cycles,
                RulPrediction.rul_upper_cap,
                true_rul,
                unit,
                RulPrediction.machine_id,
            )
            .join(SensorReading, SensorReading.id == RulPrediction.sensor_reading_id)
            .join(ModelVersion, ModelVersion.id == RulPrediction.model_version_id)
            .where(SensorReading.context.is_not(None))
            .where(SensorReading.context["replay"]["true_rul"].astext.is_not(None))
        )
        if since is not None:
            statement = statement.where(RulPrediction.created_at >= since)
        groups: dict[tuple[str, str], dict[str, Any]] = {}
        for (
            task,
            version,
            metrics,
            dataset_version,
            predicted,
            cap,
            truth,
            unit_no,
            machine,
        ) in self.session.execute(statement):
            group = groups.setdefault(
                (task, version),
                {
                    "errors": [],
                    "held_out": [],
                    "machines": set(),
                    "reference": (metrics or {}).get("test", {}),
                    "held_units": self._held_out_units(task, dataset_version),
                },
            )
            error = float(predicted) - min(int(truth), int(cap))
            group["errors"].append(error)
            group["machines"].add(machine)
            if group["held_units"] is not None and unit_no in group["held_units"]:
                group["held_out"].append(error)
        out = []
        for (task, version), g in sorted(groups.items()):
            errors, held = g["errors"], g["held_out"]

            def mae(values: list[float]) -> float | None:
                return sum(abs(v) for v in values) / len(values) if values else None

            def rmse(values: list[float]) -> float | None:
                return math.sqrt(sum(v * v for v in values) / len(values)) if values else None

            reference = {k: g["reference"].get(k) for k in ("mae", "rmse")}
            enough = len(held) >= policy.min_rul_points
            degraded: bool | None = None
            detail = (
                f"{len(held)} predictions on engines held out from training (validation units); "
                f"a verdict needs {policy.min_rul_points}. The other {len(errors) - len(held)} "
                "points are on engines the model trained on, so their error is optimistic."
            )
            held_mae = mae(held)
            if enough and held_mae is not None and reference["mae"]:
                limit = float(reference["mae"]) * (1 + policy.max_rul_mae_increase)
                degraded = held_mae > limit
                detail = (
                    f"Held-out MAE {held_mae:.2f} vs {float(reference['mae']):.2f} at training "
                    f"(limit {limit:.2f}). Note: this compares every point of each trajectory, "
                    "the training figure compares last cycles only."
                )
            out.append(
                {
                    "task": task,
                    "model_version": version,
                    "status": "evaluated" if enough else "insufficient_ground_truth",
                    "points": len(errors),
                    "engines": len(g["machines"]),
                    "held_out_points": len(held),
                    "mae": _round(mae(errors), 3),
                    "rmse": _round(rmse(errors), 3),
                    "held_out_mae": _round(held_mae, 3),
                    "held_out_rmse": _round(rmse(held), 3),
                    "reference": reference,
                    "degraded": degraded,
                    "detail": detail,
                }
            )
        return out

    # --- retraining -------------------------------------------------------------

    def labelled_observations(self) -> list[dict[str, Any]]:
        """Every outcome with the inputs of the observation it labels (AI4I)."""
        statement = (
            select(PredictionOutcome, SensorReading.values)
            .join(
                FailurePrediction, FailurePrediction.id == PredictionOutcome.failure_prediction_id
            )
            .join(SensorReading, SensorReading.id == FailurePrediction.sensor_reading_id)
            .order_by(PredictionOutcome.id)
        )
        rows = []
        for outcome, values in self.session.execute(statement):
            rows.append(
                {
                    "outcome_id": outcome.id,
                    **{k: values.get(k) for k in ("type", *ml_schemas.AI4I_SENSORS)},
                    "machine_failure": outcome.failure_occurred,
                    "failure_mode": outcome.failure_mode,
                    "label_origin": outcome.label_origin.value,
                    "observed_at": outcome.observed_at,
                }
            )
        return rows

    def request_retraining(
        self,
        *,
        task: str,
        reason: str,
        include_labels: bool,
        overrides: dict[str, Any],
        actor: User | None,
        trigger: RetrainingTrigger = RetrainingTrigger.MANUAL,
        commit: bool = True,
    ) -> RetrainingRun:
        _check_task(task)
        if not self.settings.mlops_retraining_enabled:
            raise ServiceUnavailableError(
                "Retraining is disabled (PDM_API_MLOPS_RETRAINING_ENABLED)."
            )
        self.expire_timed_out_runs(commit=False)
        if lifecycle.production_version(self.ml, task) is None:
            raise ConflictError(f"{task} has no production model to retrain from.")
        snapshot_id: str | None = None
        validation: dict[str, Any] = {}
        if task == "ai4i" and include_labels:
            observations = self.labelled_observations()
            if not observations:
                validation = {"note": "no labelled outcomes recorded yet"}
            else:
                policy = self.settings.mlops_retrain_policy
                result = labels.validate_observations(
                    observations,
                    base=load_ai4i(self.ml.raw_dir),
                    policy=labels.LabelPolicy(
                        allow_simulated=policy.allow_simulated_labels,
                        min_rows=policy.min_new_labels,
                        min_failures=policy.min_failures,
                        min_non_failures=policy.min_non_failures,
                    ),
                )
                validation = {
                    "passed": result["passed"],
                    "checks": result["checks"],
                    "summary": result["summary"],
                    "rejected": result["rejected"][:100],
                }
                if result["passed"]:
                    snapshot_id = labels.write_snapshot(
                        self.ml,
                        result["accepted"],
                        validation=result,
                        created_by=f"user:{actor.id}" if actor else trigger.value,
                    )
                    validation["snapshot_id"] = snapshot_id
                else:
                    validation["note"] = (
                        "not enough valid labelled observations; the candidate is trained "
                        "without new labels"
                    )
        elif task != "ai4i":
            validation = {
                "note": "C-MAPSS models learn from complete run-to-failure trajectories; none "
                "are collected in production (replayed engines are already training data)."
            }
        run = RetrainingRun(
            task=task,
            trigger=trigger,
            status=RetrainingStatus.QUEUED,
            reason=reason,
            overrides=overrides,
            snapshot_id=snapshot_id,
            data_validation=validation,
            baseline_version=lifecycle.production_version(self.ml, task),
            requested_by_id=actor.id if actor else None,
        )
        try:
            with self.session.begin_nested():
                self.session.add(run)
                self.session.flush()
        except IntegrityError as exc:
            raise ConflictError(f"A retraining of {task} is already queued or running.") from exc
        self.audit.record(
            actor=actor, action="retraining.request", entity_type="retraining_run",
            entity_id=run.id,
            changes={"task": task, "trigger": trigger.value, "snapshot_id": snapshot_id,
                     "overrides": overrides},
        )  # fmt: skip
        if commit:
            self.session.commit()
        return run

    def expire_timed_out_runs(self, *, commit: bool = True) -> int:
        """Fail any retraining run left in ``running`` past the configured timeout."""
        cutoff = utcnow() - timedelta(minutes=self.settings.mlops_retraining_timeout_minutes)
        stale = self.session.scalars(
            select(RetrainingRun)
            .where(RetrainingRun.status == RetrainingStatus.RUNNING)
            .where(RetrainingRun.started_at < cutoff)
            .with_for_update(skip_locked=True)
        ).all()
        now = utcnow()
        for run in stale:
            run.status = RetrainingStatus.FAILED
            run.error = (
                f"Timed out after {self.settings.mlops_retraining_timeout_minutes:g} minutes."
            )
            run.finished_at = now
        if stale and commit:
            self.session.commit()
        return len(stale)

    def execute_retraining(self, run_id: int) -> RetrainingRun:
        """Run one queued retraining pipeline to completion and record the decision."""
        run = self.session.scalars(
            select(RetrainingRun).where(RetrainingRun.id == run_id).with_for_update()
        ).first()
        if run is None:
            raise NotFoundError("Retraining run not found.")
        if run.status in (RetrainingStatus.COMPLETED, RetrainingStatus.FAILED):
            return run
        if run.status == RetrainingStatus.RUNNING:
            raise ConflictError("This retraining run is already running.")
        run.status = RetrainingStatus.RUNNING
        run.started_at = utcnow()
        self.session.commit()

        actor_tag = (
            f"user:{run.requested_by_id}"
            if run.requested_by_id is not None
            else f"policy:{run.trigger.value}"
        )
        try:
            report = retrain.retrain(
                self.ml,
                run.task,
                snapshot_id=run.snapshot_id,
                overrides=run.overrides,
                trigger=run.trigger.value,
                reason=run.reason,
                run_tag=f"retraining_run:{run.id}",
                actor=actor_tag,
                verbose=False,
            )
        except Exception as exc:
            run.status = RetrainingStatus.FAILED
            run.error = f"{type(exc).__name__}: {exc}"
            run.finished_at = utcnow()
            steps = run.report.get("steps", []) if isinstance(run.report, dict) else []
            if steps:
                run.log_tail = "\n".join(
                    f"[{s['at']}] {s['name']}: "
                    + json.dumps(
                        {k: v for k, v in s.items() if k not in ("name", "at")}, default=str
                    )
                    for s in steps
                )[-8000:]
            self.audit.record(
                actor=None,
                action="retraining.failed",
                entity_type="retraining_run",
                entity_id=run.id,
                changes={"task": run.task, "error": run.error},
            )
            self.notifications.notify(
                self.notifications.maintenance_staff(),
                type=NotificationType.MODEL_LIFECYCLE,
                severity=NotificationSeverity.WARNING,
                title=f"Retraining {run.task} failed",
                message=run.error[:500],
            )
            self.session.commit()
            return run

        outcome = RetrainingOutcome(str(report["outcome"]))
        run.status = RetrainingStatus.COMPLETED
        run.outcome = outcome
        run.candidate_version = report.get("candidate_version")
        run.evaluation_id = report.get("evaluation_id")
        run.report = report
        run.log_tail = "\n".join(
            f"[{s['at']}] {s['name']}: "
            + json.dumps({k: v for k, v in s.items() if k not in ("name", "at")}, default=str)
            for s in report.get("steps", [])
        )[-8000:]
        run.error = None
        run.finished_at = utcnow()
        ModelRegistryService(self.session, self.gateway).sync(commit=False)
        self.audit.record(
            actor=None,
            action="retraining.completed",
            entity_type="retraining_run",
            entity_id=run.id,
            changes={
                "task": run.task,
                "outcome": outcome.value,
                "baseline_version": run.baseline_version,
                "candidate_version": run.candidate_version,
                "evaluation_id": run.evaluation_id,
            },
        )
        self.notifications.notify(
            self.notifications.maintenance_staff(),
            type=NotificationType.MODEL_LIFECYCLE,
            severity=(
                NotificationSeverity.WARNING
                if outcome is RetrainingOutcome.REJECTED
                else NotificationSeverity.INFO
            ),
            title=f"Retraining {run.task}: {outcome.value}",
            message=(
                f"Candidate {run.candidate_version} vs baseline {run.baseline_version}: "
                f"{outcome.value}."
            ),
        )
        self.session.commit()
        return run

    def list_retraining(
        self, params: PageParams, task: str | None
    ) -> tuple[Sequence[RetrainingRun], int]:
        statement = select(RetrainingRun)
        if task:
            statement = statement.where(RetrainingRun.task == _check_task(task))
        total = self.session.scalar(select(func.count()).select_from(statement.subquery())) or 0
        items = self.session.scalars(
            statement.order_by(RetrainingRun.created_at.desc(), RetrainingRun.id.desc())
            .offset(params.offset)
            .limit(params.page_size)
        ).all()
        return items, total

    def retraining_run(self, run_id: int) -> RetrainingRun:
        run = self.session.get(RetrainingRun, run_id)
        if run is None:
            raise NotFoundError("Retraining run not found.")
        return run


class MlopsRunner:
    """Executes queued retraining runs and scheduled drift checks in worker threads."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: ApiSettings,
        gateway: InferenceGateway,
    ) -> None:
        self._factory = session_factory
        self._settings = settings
        self._gateway = gateway
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None

    def bind(self, loop: asyncio.AbstractEventLoop | None) -> asyncio.Event | None:
        self._loop = loop
        self._wake = asyncio.Event() if loop is not None else None
        return self._wake

    def wake(self) -> None:
        loop, wake = self._loop, self._wake
        if loop is not None and wake is not None and not loop.is_closed():
            loop.call_soon_threadsafe(wake.set)

    def run_pending_retraining(self, limit: int = 10) -> list[int]:
        """Execute up to ``limit`` queued retraining runs; return their ids."""
        completed: list[int] = []
        if not self._settings.mlops_retraining_enabled:
            return completed
        with self._factory() as session:
            MlopsService(
                session, self._settings, self._gateway, RequestContext()
            ).expire_timed_out_runs()
        for _ in range(limit):
            with self._factory() as session:
                run_id = session.scalar(
                    select(RetrainingRun.id)
                    .where(RetrainingRun.status == RetrainingStatus.QUEUED)
                    .order_by(RetrainingRun.created_at, RetrainingRun.id)
                    .limit(1)
                    .with_for_update(skip_locked=True)
                )
                if run_id is None:
                    break
                MlopsService(
                    session, self._settings, self._gateway, RequestContext()
                ).execute_retraining(run_id)
                completed.append(run_id)
        return completed

    def run_scheduled_check(self) -> list[int]:
        """Run one scheduled drift check across production tasks, then any queued retrainings."""
        with self._factory() as session:
            MlopsService(session, self._settings, self._gateway, RequestContext()).check_drift(
                triggered_by="schedule"
            )
        return self.run_pending_retraining()


async def run_mlops_monitor(
    runner: MlopsRunner,
    *,
    drift_enabled: bool,
    interval_seconds: float,
    stop: asyncio.Event,
) -> None:
    """Run queued retraining runs and (when enabled) periodic drift checks until ``stop``."""
    wake = runner.bind(asyncio.get_running_loop())
    assert wake is not None
    next_drift = asyncio.get_running_loop().time() + interval_seconds
    try:
        while not stop.is_set():
            wake.clear()
            try:
                await asyncio.to_thread(runner.run_pending_retraining)
                now = asyncio.get_running_loop().time()
                if drift_enabled and now >= next_drift:
                    await asyncio.to_thread(runner.run_scheduled_check)
                    next_drift = asyncio.get_running_loop().time() + interval_seconds
            except Exception:
                logger.exception("MLOps background monitor error")
            timeout = (
                max(0.1, next_drift - asyncio.get_running_loop().time()) if drift_enabled else 30.0
            )
            waiters = {asyncio.ensure_future(stop.wait()), asyncio.ensure_future(wake.wait())}
            _, pending = await asyncio.wait(
                waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
    finally:
        runner.bind(None)
