"""Response schemas of the dashboard and analytics endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from predmaint_api.schemas.common import ApiModel


class MachineCounts(ApiModel):
    total: int = Field(description="Active machines")
    inactive: int
    unassessed: int = Field(description="Active machines that have never been assessed")
    by_risk: dict[str, int] = Field(description="Active machines by latest risk level")


class TicketCounts(ApiModel):
    pending: int = Field(description="Tickets that are open, in progress or on hold")
    high_or_critical: int
    overdue: int
    unassigned: int


class DashboardSummary(ApiModel):
    machines: MachineCounts
    health_index: float | None = Field(
        description="Derived fleet health score, 0 to 100; null until a machine is assessed"
    )
    health_index_formula: str
    active_anomalies: int = Field(description="Active machines whose last anomaly check flagged")
    tickets: TicketCounts
    events_last_24h: dict[str, int]
    latest_assessment_at: datetime | None
    latest_reading_at: datetime | None
    generated_at: datetime


class DailyAnalytics(ApiModel):
    date: str
    assessments: dict[str, int]
    failure_predictions: int
    mean_failure_probability: float | None
    anomalies: int
    anomaly_checks: int
    events: dict[str, int]
    tickets_opened: int
    tickets_resolved: int


class MaintenanceStats(ApiModel):
    by_status: dict[str, int]
    open_by_priority: dict[str, int]
    created_by_source: dict[str, int]
    resolved_in_period: int
    mean_hours_to_resolve: float | None
    median_hours_to_resolve: float | None


class MachinePerformance(ApiModel):
    machine_id: int
    asset_tag: str
    name: str
    current_risk_level: str | None
    assessments: int
    high_risk_assessments: int
    critical_assessments: int
    mean_failure_probability: float | None
    max_failure_probability: float | None
    anomalies: int
    open_tickets: int


class AnalyticsOverview(ApiModel):
    days: int
    start: datetime
    generated_at: datetime
    daily: list[DailyAnalytics]
    maintenance: MaintenanceStats
    machines: list[MachinePerformance]


class RulAccuracyPoint(ApiModel):
    prediction_id: int
    machine_id: int
    asset_tag: str
    created_at: datetime
    observed_cycles: int
    predicted_rul_cycles: float
    rul_upper_cap: int
    true_rul_cycles: int
    true_rul_capped: int
    error_cycles: float = Field(description="Predicted minus capped true RUL")


class RulAccuracy(ApiModel):
    points: list[RulAccuracyPoint]
    summary: dict[str, Any] | None
    note: str
