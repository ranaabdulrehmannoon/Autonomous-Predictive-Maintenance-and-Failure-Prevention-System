"""The configurable rules of the maintenance automation.

Kept free of database and web dependencies so configuration can load it.
Configured with ``PDM_API_AUTOMATION_POLICY`` (JSON); risk levels or fields
left out keep their defaults.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from predmaint_api.db.enums import MachineCriticality, RiskLevel, TicketPriority

RiskAction = Literal["monitor", "inspection", "ticket"]


class RiskRule(BaseModel):
    """What the automation does when a machine is at one risk level."""

    model_config = ConfigDict(extra="forbid")

    action: RiskAction
    """``monitor``: record only. ``inspection``: recommend an inspection.
    ``ticket``: open (or escalate) the machine's maintenance ticket."""
    priority: TicketPriority | None = None
    """Ticket priority (``ticket`` only)."""
    due_hours: int | None = Field(default=None, ge=1, le=24 * 90)
    """Ticket due date, hours from now (``ticket`` only)."""
    inspection_due_days: int | None = Field(default=None, ge=1, le=90)
    """Inspection due date, days from now (``inspection`` only)."""
    notify: bool = False
    """Send a Telegram/email notification when the action changes something."""
    assign: bool = False
    """Assign a new ticket to the engineer with the lightest workload."""

    @model_validator(mode="after")
    def _complete(self) -> RiskRule:
        if self.action == "ticket" and (self.priority is None or self.due_hours is None):
            raise ValueError("a 'ticket' rule needs priority and due_hours")
        if self.action == "inspection" and self.inspection_due_days is None:
            raise ValueError("an 'inspection' rule needs inspection_due_days")
        return self


DEFAULT_RISK_RULES: dict[RiskLevel, RiskRule] = {
    RiskLevel.HEALTHY: RiskRule(action="monitor"),
    RiskLevel.WARNING: RiskRule(action="inspection", inspection_due_days=7),
    RiskLevel.HIGH: RiskRule(
        action="ticket", priority=TicketPriority.HIGH, due_hours=72, notify=True, assign=True
    ),
    RiskLevel.CRITICAL: RiskRule(
        action="ticket", priority=TicketPriority.CRITICAL, due_hours=24, notify=True, assign=True
    ),
}
"""Low risk: keep monitoring. Medium: recommend an inspection. High: ticket and
notify. Critical: critical-priority ticket and an immediate notification."""


DEFAULT_WINDOW_DAYS: dict[RiskLevel, float | None] = {
    RiskLevel.CRITICAL: 1.0,
    RiskLevel.HIGH: 3.0,
    RiskLevel.WARNING: 14.0,
    RiskLevel.HEALTHY: None,
}
DEFAULT_CRITICALITY_FACTOR: dict[MachineCriticality, float] = {
    MachineCriticality.CRITICAL: 0.5,
    MachineCriticality.HIGH: 0.75,
    MachineCriticality.MEDIUM: 1.0,
    MachineCriticality.LOW: 1.5,
}


class PlanningPolicy(BaseModel):
    """Rules of the risk-based maintenance planner."""

    model_config = ConfigDict(extra="forbid")

    window_days: dict[RiskLevel, float | None] = Field(
        default_factory=lambda: dict(DEFAULT_WINDOW_DAYS)
    )
    """Plan maintenance within this many days of the assessment; None: do not plan."""
    criticality_factor: dict[MachineCriticality, float] = Field(
        default_factory=lambda: dict(DEFAULT_CRITICALITY_FACTOR)
    )
    """Multiplies the window: important machines are planned sooner."""
    cycles_per_day: float | None = Field(default=None, gt=0)
    """Average operating cycles per day of the engines. When set, a predicted RUL
    (in cycles) can shorten the window; when unset, RUL only acts through the
    risk level, because cycles cannot be turned into dates without it."""
    rul_safety_factor: float = Field(default=0.5, gt=0, le=1)
    """Plan within this fraction of the RUL-derived time: an estimate is not a
    guaranteed failure date, so maintenance aims well before it."""
    min_lead_hours: float = Field(default=4.0, ge=0)
    """Earliest a job is scheduled, so there is time to prepare."""
    availability_horizon_days: int = Field(default=7, ge=1, le=90)
    """Workload counted for engineer availability: open tickets plus schedules due
    within this many days."""

    @model_validator(mode="after")
    def _fill(self) -> PlanningPolicy:
        # Levels left out of the configuration keep their defaults.
        self.window_days = {**DEFAULT_WINDOW_DAYS, **self.window_days}
        self.criticality_factor = {**DEFAULT_CRITICALITY_FACTOR, **self.criticality_factor}
        for level, days in self.window_days.items():
            if days is not None and days < 0:
                raise ValueError(f"window_days[{level}] cannot be negative")
        for criticality, factor in self.criticality_factor.items():
            if factor <= 0:
                raise ValueError(f"criticality_factor[{criticality}] must be positive")
        return self


DEFAULT_EVENT_RISK_FLOOR: dict[str, RiskLevel] = {
    "critical_failure_predicted": RiskLevel.CRITICAL,
    "sensor_limit_exceeded:alarm": RiskLevel.HIGH,
    "sensor_limit_exceeded:warning": RiskLevel.WARNING,
    "anomaly_detected": RiskLevel.WARNING,
}


class AutomationPolicy(BaseModel):
    """Every automation rule, as served to the workflows by ``GET /automation/policy``."""

    model_config = ConfigDict(extra="forbid")

    risk: dict[RiskLevel, RiskRule] = Field(default_factory=lambda: dict(DEFAULT_RISK_RULES))
    planning: PlanningPolicy = Field(default_factory=PlanningPolicy)
    reminder_window_hours: int = Field(default=24, ge=1, le=24 * 30)
    """Remind about tickets and schedules due within this many hours (and overdue ones)."""
    event_risk_floor: dict[str, RiskLevel] = Field(
        default_factory=lambda: dict(DEFAULT_EVENT_RISK_FLOOR)
    )
    """Lowest risk level an event implies, whatever the machine's assessed risk.
    Keys are event types, or ``<event type>:<payload "to" value>`` for events with
    levels (sensor limits). The workflow acts on the higher of this floor and the
    risk the backend has stored."""

    @model_validator(mode="before")
    @classmethod
    def _merge_risk(cls, data: Any) -> Any:
        # Risk levels left out of the configuration keep their default rule.
        if isinstance(data, dict) and isinstance(data.get("risk"), dict):
            merged: dict[Any, Any] = {
                level.value: rule for level, rule in DEFAULT_RISK_RULES.items()
            }
            merged.update(data["risk"])
            data = {**data, "risk": merged}
        return data

    def rule_for(self, risk: RiskLevel) -> RiskRule:
        return self.risk[risk]
