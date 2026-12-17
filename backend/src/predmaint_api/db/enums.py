"""Enumerations stored in the database.

They are persisted as short strings guarded by CHECK constraints (not native
PostgreSQL enum types), so adding a value later is an ordinary migration.
"""

from __future__ import annotations

from enum import StrEnum


class UserRole(StrEnum):
    ADMIN = "admin"
    """Full access, including user management, deactivation and audit logs."""
    ENGINEER = "engineer"
    """Maintenance engineer: runs predictions, manages machines and tickets."""
    VIEWER = "viewer"
    """Read-only access."""

    @property
    def rank(self) -> int:
        return {"viewer": 0, "engineer": 1, "admin": 2}[self.value]


class MonitoringProfile(StrEnum):
    """Which kind of sensor data, and therefore which models, apply to a machine."""

    AI4I_SNAPSHOT = "ai4i_snapshot"
    """Independent snapshots: failure probability and anomaly detection."""
    CMAPSS_ENGINE = "cmapss_engine"
    """Per-cycle engine history: remaining useful life."""


class RiskLevel(StrEnum):
    HEALTHY = "healthy"
    WARNING = "warning"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {"healthy": 0, "warning": 1, "high": 2, "critical": 3}[self.value]


class ReadingSource(StrEnum):
    """Provenance of a sensor reading, declared by whoever submits it."""

    SENSOR = "sensor"
    """Measured on physical equipment."""
    SIMULATED = "simulated"
    """Produced by a simulator or generator."""
    DATASET_REPLAY = "dataset_replay"
    """Replayed from a public dataset."""
    MANUAL = "manual"
    """Entered by a person."""


class AssessmentMode(StrEnum):
    AI4I_SNAPSHOT = "ai4i_snapshot"
    CMAPSS_DEGRADATION = "cmapss_degradation"
    COMBINED = "combined"


class TicketStatus(StrEnum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    ON_HOLD = "on_hold"
    RESOLVED = "resolved"
    CLOSED = "closed"
    CANCELLED = "cancelled"


ACTIVE_TICKET_STATUSES = (TicketStatus.OPEN, TicketStatus.IN_PROGRESS, TicketStatus.ON_HOLD)

TICKET_TRANSITIONS: dict[TicketStatus, frozenset[TicketStatus]] = {
    TicketStatus.OPEN: frozenset(
        {
            TicketStatus.IN_PROGRESS,
            TicketStatus.ON_HOLD,
            TicketStatus.RESOLVED,
            TicketStatus.CANCELLED,
        }
    ),
    TicketStatus.IN_PROGRESS: frozenset(
        {TicketStatus.ON_HOLD, TicketStatus.RESOLVED, TicketStatus.CANCELLED}
    ),
    TicketStatus.ON_HOLD: frozenset({TicketStatus.IN_PROGRESS, TicketStatus.CANCELLED}),
    TicketStatus.RESOLVED: frozenset({TicketStatus.CLOSED, TicketStatus.IN_PROGRESS}),
    TicketStatus.CLOSED: frozenset(),
    TicketStatus.CANCELLED: frozenset(),
}
"""Allowed status changes. Closed and cancelled tickets are final."""


class TicketPriority(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {"low": 0, "medium": 1, "high": 2, "critical": 3}[self.value]


class TicketSource(StrEnum):
    MANUAL = "manual"
    AUTOMATIC = "automatic"
    """Opened by the system from a health assessment."""
    SCHEDULE = "schedule"
    """Opened from a maintenance schedule."""


class ActivityType(StrEnum):
    NOTE = "note"
    INSPECTION = "inspection"
    REPAIR = "repair"
    REPLACEMENT = "replacement"
    STATUS_CHANGE = "status_change"
    ASSIGNMENT = "assignment"
    SYSTEM = "system"


class ScheduleType(StrEnum):
    PREVENTIVE = "preventive"
    INSPECTION = "inspection"
    CALIBRATION = "calibration"
    OVERHAUL = "overhaul"


class NotificationType(StrEnum):
    RISK_ALERT = "risk_alert"
    TICKET_CREATED = "ticket_created"
    TICKET_ASSIGNED = "ticket_assigned"
    TICKET_STATUS = "ticket_status"
    MODEL_LIFECYCLE = "model_lifecycle"
    """Model promotions, rollbacks, retraining results and data drift."""


class NotificationSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class EventType(StrEnum):
    """Things worth telling someone about. Each is emitted on a *change* of state."""

    HEALTH_CHANGED = "health_changed"
    """The machine's overall risk level differs from the previous assessment."""
    RISK_THRESHOLD_CROSSED = "risk_threshold_crossed"
    """Risk rose from below "high" to "high" or "critical"."""
    RISK_CLEARED = "risk_cleared"
    """Risk fell back below "high"."""
    ANOMALY_DETECTED = "anomaly_detected"
    ANOMALY_CLEARED = "anomaly_cleared"
    CRITICAL_FAILURE_PREDICTED = "critical_failure_predicted"
    """A model predicts failure at critical risk (failure imminent or RUL exhausted)."""
    SENSOR_LIMIT_EXCEEDED = "sensor_limit_exceeded"
    """A monitored channel moved to a worse limit level (warning or alarm)."""
    SENSOR_LIMIT_CLEARED = "sensor_limit_cleared"


class LimitLevel(StrEnum):
    NORMAL = "normal"
    WARNING = "warning"
    ALARM = "alarm"

    @property
    def rank(self) -> int:
        return {"normal": 0, "warning": 1, "alarm": 2}[self.value]


class MachineCriticality(StrEnum):
    """How much the operation depends on a machine. Shortens or relaxes maintenance windows."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {"low": 0, "medium": 1, "high": 2, "critical": 3}[self.value]


class ScheduleOrigin(StrEnum):
    """Who created a maintenance schedule."""

    MANUAL = "manual"
    RISK_INSPECTION = "risk_inspection"
    """Inspection recommended by the risk automation (medium risk by default)."""
    RISK_PLAN = "risk_plan"
    """Maintenance planned by the risk-based scheduler."""


class OutboxStatus(StrEnum):
    PENDING = "pending"
    """Waiting for (re)delivery."""
    DELIVERED = "delivered"
    DEAD = "dead"
    """Gave up after the maximum number of attempts; can be retried by an admin."""


class AutomationRunStatus(StrEnum):
    PENDING = "pending"
    """Claimed but not finished (for example a reminder whose notification is in flight)."""
    SUCCEEDED = "succeeded"
    SKIPPED = "skipped"
    """Nothing needed doing (for example the risk policy says: keep monitoring)."""
    FAILED = "failed"


class ModelStage(StrEnum):
    """Where a model version is in its lifecycle (mirrors ``lifecycle.json``)."""

    PRODUCTION = "production"
    """Serves predictions."""
    RETIRED = "retired"
    """Served before; a rollback target."""
    CANDIDATE = "candidate"
    """Trained, never served; not evaluated yet or passed its latest evaluation."""
    REJECTED = "rejected"
    """Failed its latest acceptance evaluation."""


class DriftStatus(StrEnum):
    OK = "ok"
    WARNING = "warning"
    DRIFT = "drift"
    INSUFFICIENT_DATA = "insufficient_data"


class RetrainingStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class RetrainingOutcome(StrEnum):
    PROMOTED = "promoted"
    """The candidate passed and was promoted automatically."""
    ACCEPTED = "accepted"
    """The candidate passed and waits for an engineer to promote it."""
    REJECTED = "rejected"
    """The candidate failed an acceptance check; production was kept."""
    UNCHANGED = "unchanged"
    """Same data and configuration as production: nothing new to evaluate."""


class RetrainingTrigger(StrEnum):
    MANUAL = "manual"
    DRIFT = "drift"
    SCHEDULE = "schedule"
    PERFORMANCE = "performance"
    LABELS = "labels"


class LabelOrigin(StrEnum):
    """Where a ground-truth outcome comes from."""

    RECORDED = "recorded"
    """Entered by a person for a real (sensor) observation."""
    SIMULATED = "simulated"
    """For a simulated observation: the simulator's ground truth."""
    DATASET = "dataset"
    """For a replayed public-dataset observation: the dataset's recorded label."""
