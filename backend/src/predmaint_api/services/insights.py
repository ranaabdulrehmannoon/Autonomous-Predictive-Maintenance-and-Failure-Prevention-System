"""Read-only aggregates for dashboards and analytics.

Everything here is computed from stored rows at request time; nothing is
estimated or filled in. Where a figure is derived (the fleet health index),
its formula is part of the response so the client can show it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Integer, and_, cast, func, select
from sqlalchemy.orm import Session

from predmaint_api.db.enums import ACTIVE_TICKET_STATUSES, RiskLevel, TicketStatus
from predmaint_api.db.models import (
    AnomalyEvent,
    FailurePrediction,
    Machine,
    MachineEvent,
    MachineHealthAssessment,
    MachineMonitorState,
    MaintenanceTicket,
    RulPrediction,
    SensorReading,
)
from predmaint_api.errors import NotFoundError

HEALTH_WEIGHTS: dict[str, float] = {
    "healthy": 100.0,
    "warning": 67.0,
    "high": 33.0,
    "critical": 0.0,
}
HEALTH_INDEX_FORMULA = (
    "Mean over assessed active machines of a score set by each machine's latest risk "
    "level: healthy 100, warning 67, high 33, critical 0. A summary of model risk "
    "tiers, not a model output."
)


def _day(column: Any) -> Any:
    """Calendar day in UTC (sessions run in UTC, so this is the stored day)."""
    return func.date_trunc("day", column)


class InsightsService:
    def __init__(self, session: Session) -> None:
        self.session = session

    # --- overview ---

    def dashboard_summary(self) -> dict[str, Any]:
        session = self.session
        risk_rows = session.execute(
            select(Machine.current_risk_level, func.count())
            .where(Machine.is_active)
            .group_by(Machine.current_risk_level)
        ).all()
        by_risk = {level.value: 0 for level in RiskLevel}
        unassessed = 0
        for level, count in risk_rows:
            if level is None:
                unassessed = int(count)
            else:
                by_risk[level.value] = int(count)
        assessed = sum(by_risk.values())
        health_index = (
            round(sum(HEALTH_WEIGHTS[k] * v for k, v in by_risk.items()) / assessed, 1)
            if assessed
            else None
        )
        inactive = session.scalar(
            select(func.count()).select_from(Machine).where(~Machine.is_active)
        )

        active_anomalies = session.scalar(
            select(func.count())
            .select_from(MachineMonitorState)
            .join(Machine, Machine.id == MachineMonitorState.machine_id)
            .where(MachineMonitorState.anomaly_active, Machine.is_active)
        )
        now = datetime.now(UTC)
        live = MaintenanceTicket.status.in_(ACTIVE_TICKET_STATUSES)
        tickets = session.execute(
            select(
                func.count().filter(live),
                func.count().filter(live, MaintenanceTicket.priority.in_(("high", "critical"))),
                func.count().filter(live, MaintenanceTicket.due_at < now),
                func.count().filter(live, MaintenanceTicket.assigned_to_id.is_(None)),
            ).select_from(MaintenanceTicket)
        ).one()
        since = now - timedelta(hours=24)
        events: dict[str, int] = {
            severity.value: int(count)
            for severity, count in session.execute(
                select(MachineEvent.severity, func.count())
                .where(MachineEvent.created_at >= since)
                .group_by(MachineEvent.severity)
            ).all()
        }
        latest_assessment = session.scalar(select(func.max(MachineHealthAssessment.assessed_at)))
        latest_reading = session.scalar(select(func.max(SensorReading.recorded_at)))
        return {
            "machines": {
                "total": assessed + unassessed,
                "inactive": int(inactive or 0),
                "unassessed": unassessed,
                "by_risk": by_risk,
            },
            "health_index": health_index,
            "health_index_formula": HEALTH_INDEX_FORMULA,
            "active_anomalies": int(active_anomalies or 0),
            "tickets": {
                "pending": int(tickets[0]),
                "high_or_critical": int(tickets[1]),
                "overdue": int(tickets[2]),
                "unassigned": int(tickets[3]),
            },
            "events_last_24h": {
                "info": int(events.get("info", 0)),
                "warning": int(events.get("warning", 0)),
                "critical": int(events.get("critical", 0)),
            },
            "latest_assessment_at": latest_assessment,
            "latest_reading_at": latest_reading,
            "generated_at": now,
        }

    # --- analytics ---

    def analytics(self, days: int) -> dict[str, Any]:
        session = self.session
        now = datetime.now(UTC)
        start = (now - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0, microsecond=0)
        calendar = [(start + timedelta(days=i)).date().isoformat() for i in range(days)]
        series: dict[str, dict[str, Any]] = {
            day: {
                "date": day,
                "assessments": {level.value: 0 for level in RiskLevel},
                "failure_predictions": 0,
                "mean_failure_probability": None,
                "anomalies": 0,
                "anomaly_checks": 0,
                "events": {"info": 0, "warning": 0, "critical": 0},
                "tickets_opened": 0,
                "tickets_resolved": 0,
            }
            for day in calendar
        }

        def key(value: datetime) -> str:
            return value.date().isoformat()

        day = _day(MachineHealthAssessment.assessed_at)
        for bucket, level, count in session.execute(
            select(day, MachineHealthAssessment.overall_risk_level, func.count())
            .where(MachineHealthAssessment.assessed_at >= start)
            .group_by(day, MachineHealthAssessment.overall_risk_level)
        ):
            series[key(bucket)]["assessments"][level.value] = int(count)

        day = _day(FailurePrediction.created_at)
        for bucket, count, mean in session.execute(
            select(day, func.count(), func.avg(FailurePrediction.failure_probability))
            .where(FailurePrediction.created_at >= start)
            .group_by(day)
        ):
            series[key(bucket)]["failure_predictions"] = int(count)
            series[key(bucket)]["mean_failure_probability"] = round(float(mean), 4)

        day = _day(AnomalyEvent.created_at)
        for bucket, checks, anomalies in session.execute(
            select(day, func.count(), func.count().filter(AnomalyEvent.is_anomaly))
            .where(AnomalyEvent.created_at >= start)
            .group_by(day)
        ):
            series[key(bucket)]["anomaly_checks"] = int(checks)
            series[key(bucket)]["anomalies"] = int(anomalies)

        day = _day(MachineEvent.created_at)
        for bucket, severity, count in session.execute(
            select(day, MachineEvent.severity, func.count())
            .where(MachineEvent.created_at >= start)
            .group_by(day, MachineEvent.severity)
        ):
            series[key(bucket)]["events"][severity.value] = int(count)

        day = _day(MaintenanceTicket.created_at)
        for bucket, count in session.execute(
            select(day, func.count()).where(MaintenanceTicket.created_at >= start).group_by(day)
        ):
            series[key(bucket)]["tickets_opened"] = int(count)
        day = _day(MaintenanceTicket.resolved_at)
        for bucket, count in session.execute(
            select(day, func.count()).where(MaintenanceTicket.resolved_at >= start).group_by(day)
        ):
            series[key(bucket)]["tickets_resolved"] = int(count)

        return {
            "days": days,
            "start": start,
            "generated_at": now,
            "daily": [series[day] for day in calendar],
            "maintenance": self._maintenance_stats(start),
            "machines": self._machine_performance(start),
        }

    def _maintenance_stats(self, start: datetime) -> dict[str, Any]:
        session = self.session
        by_status = dict(
            session.execute(
                select(MaintenanceTicket.status, func.count()).group_by(MaintenanceTicket.status)
            ).all()
        )
        live = MaintenanceTicket.status.in_(ACTIVE_TICKET_STATUSES)
        by_priority: dict[str, int] = {
            priority.value: int(count)
            for priority, count in session.execute(
                select(MaintenanceTicket.priority, func.count())
                .where(live)
                .group_by(MaintenanceTicket.priority)
            ).all()
        }
        by_source = dict(
            session.execute(
                select(MaintenanceTicket.source, func.count())
                .where(MaintenanceTicket.created_at >= start)
                .group_by(MaintenanceTicket.source)
            ).all()
        )
        hours = (
            func.extract("epoch", MaintenanceTicket.resolved_at - MaintenanceTicket.created_at)
            / 3600
        )
        resolved = session.execute(
            select(func.count(), func.avg(hours), func.percentile_cont(0.5).within_group(hours))
            .select_from(MaintenanceTicket)
            .where(MaintenanceTicket.resolved_at >= start)
        ).one()
        return {
            "by_status": {status.value: int(by_status.get(status, 0)) for status in TicketStatus},
            "open_by_priority": {
                key: int(by_priority.get(key, 0)) for key in ("low", "medium", "high", "critical")
            },
            "created_by_source": {k.value: int(v) for k, v in by_source.items()},
            "resolved_in_period": int(resolved[0]),
            "mean_hours_to_resolve": round(float(resolved[1]), 2)
            if resolved[1] is not None
            else None,
            "median_hours_to_resolve": round(float(resolved[2]), 2)
            if resolved[2] is not None
            else None,
        }

    def _machine_performance(self, start: datetime) -> list[dict[str, Any]]:
        """Per machine, over the period: how often it was assessed and how risky it was."""
        session = self.session
        a = MachineHealthAssessment
        assessments = (
            select(
                a.machine_id.label("machine_id"),
                func.count().label("assessments"),
                func.count()
                .filter(a.overall_risk_level.in_(("high", "critical")))
                .label("high_risk"),
                func.count().filter(a.overall_risk_level == "critical").label("critical"),
            )
            .where(a.assessed_at >= start)
            .group_by(a.machine_id)
            .subquery()
        )
        failures = (
            select(
                FailurePrediction.machine_id.label("machine_id"),
                func.avg(FailurePrediction.failure_probability).label("mean_probability"),
                func.max(FailurePrediction.failure_probability).label("max_probability"),
            )
            .where(FailurePrediction.created_at >= start)
            .group_by(FailurePrediction.machine_id)
            .subquery()
        )
        anomalies = (
            select(
                AnomalyEvent.machine_id.label("machine_id"),
                func.count().filter(AnomalyEvent.is_anomaly).label("anomalies"),
            )
            .where(AnomalyEvent.created_at >= start)
            .group_by(AnomalyEvent.machine_id)
            .subquery()
        )
        tickets = (
            select(
                MaintenanceTicket.machine_id.label("machine_id"),
                func.count().label("open_tickets"),
            )
            .where(MaintenanceTicket.status.in_(ACTIVE_TICKET_STATUSES))
            .group_by(MaintenanceTicket.machine_id)
            .subquery()
        )
        rows = session.execute(
            select(
                Machine.id,
                Machine.asset_tag,
                Machine.name,
                Machine.current_risk_level,
                func.coalesce(assessments.c.assessments, 0),
                func.coalesce(assessments.c.high_risk, 0),
                func.coalesce(assessments.c.critical, 0),
                failures.c.mean_probability,
                failures.c.max_probability,
                func.coalesce(anomalies.c.anomalies, 0),
                func.coalesce(tickets.c.open_tickets, 0),
            )
            .outerjoin(assessments, assessments.c.machine_id == Machine.id)
            .outerjoin(failures, failures.c.machine_id == Machine.id)
            .outerjoin(anomalies, anomalies.c.machine_id == Machine.id)
            .outerjoin(tickets, tickets.c.machine_id == Machine.id)
            .where(Machine.is_active)
            .order_by(func.coalesce(assessments.c.high_risk, 0).desc(), Machine.asset_tag)
            .limit(50)
        ).all()
        return [
            {
                "machine_id": row[0],
                "asset_tag": row[1],
                "name": row[2],
                "current_risk_level": row[3].value if row[3] else None,
                "assessments": int(row[4]),
                "high_risk_assessments": int(row[5]),
                "critical_assessments": int(row[6]),
                "mean_failure_probability": round(float(row[7]), 4) if row[7] is not None else None,
                "max_failure_probability": round(float(row[8]), 4) if row[8] is not None else None,
                "anomalies": int(row[9]),
                "open_tickets": int(row[10]),
            }
            for row in rows
        ]

    # --- RUL against ground truth ---

    def rul_accuracy(self, machine_id: int | None, limit: int) -> dict[str, Any]:
        """RUL predictions next to the true RUL, where the truth is known.

        Ground truth exists only for replayed run-to-failure engines, whose
        stored readings carry the true remaining life in their provenance
        context. The models are trained against a target capped at
        ``rul_upper_cap``, so the comparison uses the capped truth.
        """
        if machine_id is not None and self.session.get(Machine, machine_id) is None:
            raise NotFoundError("Machine not found.")
        true_rul = cast(SensorReading.context["replay"]["true_rul"].astext, Integer)
        statement = (
            select(
                RulPrediction.id,
                RulPrediction.machine_id,
                Machine.asset_tag,
                RulPrediction.created_at,
                RulPrediction.observed_cycles,
                RulPrediction.predicted_rul_cycles,
                RulPrediction.rul_upper_cap,
                true_rul,
            )
            .join(Machine, Machine.id == RulPrediction.machine_id)
            .join(SensorReading, SensorReading.id == RulPrediction.sensor_reading_id)
            .where(
                and_(
                    SensorReading.context.is_not(None),
                    SensorReading.context["replay"]["true_rul"].astext.is_not(None),
                )
            )
            .order_by(RulPrediction.machine_id, RulPrediction.observed_cycles, RulPrediction.id)
        )
        if machine_id is not None:
            statement = statement.where(RulPrediction.machine_id == machine_id)
        rows = self.session.execute(statement.limit(limit)).all()
        points = []
        errors: list[float] = []
        for row in rows:
            capped = min(int(row[7]), int(row[6]))
            error = float(row[5]) - capped
            errors.append(error)
            points.append(
                {
                    "prediction_id": row[0],
                    "machine_id": row[1],
                    "asset_tag": row[2],
                    "created_at": row[3],
                    "observed_cycles": row[4],
                    "predicted_rul_cycles": round(float(row[5]), 3),
                    "rul_upper_cap": row[6],
                    "true_rul_cycles": int(row[7]),
                    "true_rul_capped": capped,
                    "error_cycles": round(error, 3),
                }
            )
        summary = None
        if errors:
            summary = {
                "count": len(errors),
                "mae": round(sum(abs(e) for e in errors) / len(errors), 3),
                "rmse": round(math.sqrt(sum(e * e for e in errors) / len(errors)), 3),
                "mean_error": round(sum(errors) / len(errors), 3),
            }
        return {
            "points": points,
            "summary": summary,
            "note": "Ground truth is available only for replayed run-to-failure engines "
            "(C-MAPSS training trajectories). Errors compare against the true RUL "
            "capped at the model's target cap.",
        }

    # --- readings for charts ---

    def readings_series(self, machine_id: int, limit: int) -> Sequence[SensorReading]:
        """The most recent ``limit`` readings of a machine, oldest first."""
        if self.session.get(Machine, machine_id) is None:
            raise NotFoundError("Machine not found.")
        recent = (
            select(SensorReading)
            .where(SensorReading.machine_id == machine_id)
            .order_by(SensorReading.recorded_at.desc(), SensorReading.id.desc())
            .limit(limit)
            .subquery()
        )
        alias = select(SensorReading).join(recent, recent.c.id == SensorReading.id)
        return self.session.scalars(
            alias.order_by(SensorReading.recorded_at, SensorReading.id)
        ).all()
