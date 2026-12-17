"""SQLAlchemy models: the persistent state of the system.

Conventions
-----------
* Every timestamp is ``timestamptz`` and is written in UTC.
* Enumerated columns are strings guarded by CHECK constraints.
* Foreign keys state their delete behaviour explicitly. History (readings,
  predictions, audit logs) is never cascaded away with a user: the reference
  is set to NULL instead.
* Model outputs keep their scalar results in typed columns (queryable,
  indexable) and their variable-length explanations in JSONB.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from predmaint_api.db.enums import (
    ACTIVE_TICKET_STATUSES,
    ActivityType,
    AssessmentMode,
    AutomationRunStatus,
    DriftStatus,
    EventType,
    LabelOrigin,
    MachineCriticality,
    ModelStage,
    MonitoringProfile,
    NotificationSeverity,
    NotificationType,
    OutboxStatus,
    ReadingSource,
    RetrainingOutcome,
    RetrainingStatus,
    RetrainingTrigger,
    RiskLevel,
    ScheduleOrigin,
    ScheduleType,
    TicketPriority,
    TicketSource,
    TicketStatus,
    UserRole,
)

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def enum_type(enum_class: type[StrEnum], name: str) -> Enum:
    """A string column restricted to the values of ``enum_class`` by a CHECK constraint."""
    return Enum(
        enum_class,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=32,
        values_callable=lambda members: [member.value for member in members],
        validate_strings=True,
    )


TIMESTAMP = DateTime(timezone=True)
ACTIVE_TICKET_SQL = "status IN ('open', 'in_progress', 'on_hold')"


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP, server_default=func.now(), onupdate=func.now()
    )


# --- People ------------------------------------------------------------------------


class User(TimestampMixin, Base):
    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("email = lower(email)", name="email_lowercase"),
        Index("ix_users_role_active", "role", "is_active"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True)
    full_name: Mapped[str] = mapped_column(String(200))
    hashed_password: Mapped[str] = mapped_column(String(255))
    role: Mapped[UserRole] = mapped_column(
        enum_type(UserRole, "role"), server_default=UserRole.VIEWER.value
    )
    is_active: Mapped[bool] = mapped_column(Boolean, server_default=text("true"))
    last_login_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)


# --- Assets ------------------------------------------------------------------------


class MachineType(TimestampMixin, Base):
    __tablename__ = "machine_types"
    __table_args__ = (
        CheckConstraint(
            "(monitoring_profile = 'cmapss_engine') = (cmapss_subset IS NOT NULL)",
            name="subset_matches_profile",
        ),
        CheckConstraint(
            "cmapss_subset IS NULL OR cmapss_subset IN ('FD001', 'FD002', 'FD003', 'FD004')",
            name="known_subset",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(64), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    monitoring_profile: Mapped[MonitoringProfile] = mapped_column(
        enum_type(MonitoringProfile, "monitoring_profile")
    )
    cmapss_subset: Mapped[str | None] = mapped_column(String(8))
    """Which C-MAPSS model family serves engines of this type."""

    machines: Mapped[list[Machine]] = relationship(back_populates="machine_type")


class Machine(TimestampMixin, Base):
    __tablename__ = "machines"
    __table_args__ = (
        CheckConstraint("is_active OR deactivated_at IS NOT NULL", name="inactive_has_timestamp"),
        Index("ix_machines_type_active", "machine_type_id", "is_active"),
        Index("ix_machines_risk", "current_risk_level"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    asset_tag: Mapped[str] = mapped_column(String(64), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    machine_type_id: Mapped[int] = mapped_column(
        ForeignKey("machine_types.id", ondelete="RESTRICT")
    )
    location: Mapped[str | None] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    installed_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    is_active: Mapped[bool] = mapped_column(Boolean, server_default=text("true"))
    deactivated_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    current_risk_level: Mapped[RiskLevel | None] = mapped_column(
        enum_type(RiskLevel, "current_risk_level")
    )
    """Risk from the most recent health assessment (denormalised for list views)."""
    criticality: Mapped[MachineCriticality] = mapped_column(
        enum_type(MachineCriticality, "criticality"),
        server_default=MachineCriticality.MEDIUM.value,
    )
    """Business importance, set by people. Used by the risk-based maintenance planner."""
    last_assessed_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    created_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))

    machine_type: Mapped[MachineType] = relationship(back_populates="machines", lazy="joined")


class SensorReading(Base):
    """One observation of a machine: a snapshot, or one operating cycle of an engine."""

    __tablename__ = "sensor_readings"
    __table_args__ = (
        CheckConstraint("cycle IS NULL OR cycle >= 1", name="cycle_positive"),
        CheckConstraint("jsonb_typeof(\"values\") = 'object'", name="values_is_object"),
        Index("ix_sensor_readings_machine_recorded", "machine_id", "recorded_at"),
        # An engine cannot have two different readings for the same cycle.
        Index(
            "uq_sensor_readings_machine_cycle",
            "machine_id",
            "cycle",
            unique=True,
            postgresql_where=text("cycle IS NOT NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"))
    recorded_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())
    cycle: Mapped[int | None] = mapped_column(Integer)
    values: Mapped[dict[str, Any]] = mapped_column(JSONB)
    """Sensor name to value. JSONB because the sensor set differs by machine type."""
    source: Mapped[ReadingSource] = mapped_column(
        enum_type(ReadingSource, "source"), server_default=ReadingSource.MANUAL.value
    )
    context: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    """Provenance details that are not sensor values, such as the simulator's
    scenario, seed and hidden state. Never used as model input."""
    submitted_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())


# --- Models and their outputs ------------------------------------------------------


class ModelVersion(Base):
    """A trained model set in the ML registry, mirrored here so results can reference it."""

    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("task", "version"),
        # At most one active version per task.
        Index(
            "uq_model_versions_active_task",
            "task",
            unique=True,
            postgresql_where=text("is_active"),
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    task: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(64))
    selected_model: Mapped[str | None] = mapped_column(String(64))
    dataset_name: Mapped[str | None] = mapped_column(String(64))
    dataset_version: Mapped[str | None] = mapped_column(String(64))
    trained_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    is_active: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    """True for the version in production for this task (it serves predictions)."""
    stage: Mapped[ModelStage] = mapped_column(
        enum_type(ModelStage, "stage"), server_default=ModelStage.CANDIDATE.value
    )
    artifacts_ok: Mapped[bool] = mapped_column(Boolean, server_default=text("true"))
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    registered_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())


class MachineHealthAssessment(Base):
    __tablename__ = "machine_health_assessments"
    __table_args__ = (Index("ix_health_machine_assessed", "machine_id", "assessed_at"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"))
    assessed_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())
    mode: Mapped[AssessmentMode] = mapped_column(enum_type(AssessmentMode, "mode"))
    overall_risk_level: Mapped[RiskLevel] = mapped_column(
        enum_type(RiskLevel, "overall_risk_level"), index=True
    )
    recommended_action: Mapped[str] = mapped_column(Text)
    methodology_note: Mapped[str] = mapped_column(Text)
    requested_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))

    failure_prediction: Mapped[FailurePrediction | None] = relationship(
        back_populates="health_assessment", uselist=False
    )
    anomaly_event: Mapped[AnomalyEvent | None] = relationship(
        back_populates="health_assessment", uselist=False
    )
    rul_prediction: Mapped[RulPrediction | None] = relationship(
        back_populates="health_assessment", uselist=False
    )


class PredictionMixin:
    """Columns shared by every stored model output."""

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"))
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="RESTRICT")
    )
    sensor_reading_id: Mapped[int | None] = mapped_column(
        ForeignKey("sensor_readings.id", ondelete="SET NULL")
    )
    """The reading the prediction was made from (the latest cycle for RUL)."""
    health_assessment_id: Mapped[int | None] = mapped_column(
        ForeignKey("machine_health_assessments.id", ondelete="CASCADE"), index=True
    )
    requested_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())


class FailurePrediction(PredictionMixin, Base):
    __tablename__ = "failure_predictions"
    __table_args__ = (
        CheckConstraint("failure_probability BETWEEN 0 AND 1", name="probability_range"),
        CheckConstraint("decision_threshold BETWEEN 0 AND 1", name="threshold_range"),
        Index("ix_failure_predictions_machine_created", "machine_id", "created_at"),
    )

    failure_probability: Mapped[float] = mapped_column(Float)
    is_failure_predicted: Mapped[bool] = mapped_column(Boolean)
    decision_threshold: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[RiskLevel] = mapped_column(enum_type(RiskLevel, "risk_level"), index=True)
    model_family: Mapped[str] = mapped_column(String(64))
    top_factors: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)

    health_assessment: Mapped[MachineHealthAssessment | None] = relationship(
        back_populates="failure_prediction"
    )
    model_version: Mapped[ModelVersion] = relationship(lazy="joined")


class AnomalyEvent(PredictionMixin, Base):
    """Result of one anomaly detection run; ``is_anomaly`` marks the actual anomalies."""

    __tablename__ = "anomaly_events"
    __table_args__ = (
        CheckConstraint("anomaly_score BETWEEN 0 AND 1", name="score_range"),
        Index("ix_anomaly_events_machine_created", "machine_id", "created_at"),
        Index(
            "ix_anomaly_events_anomalies",
            "machine_id",
            "created_at",
            postgresql_where=text("is_anomaly"),
        ),
    )

    anomaly_score: Mapped[float] = mapped_column(Float)
    is_anomaly: Mapped[bool] = mapped_column(Boolean)
    anomaly_threshold: Mapped[float] = mapped_column(Float)
    top_deviating_features: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)

    health_assessment: Mapped[MachineHealthAssessment | None] = relationship(
        back_populates="anomaly_event"
    )
    model_version: Mapped[ModelVersion] = relationship(lazy="joined")


class RulPrediction(PredictionMixin, Base):
    __tablename__ = "rul_predictions"
    __table_args__ = (
        CheckConstraint("predicted_rul_cycles >= 0", name="rul_non_negative"),
        CheckConstraint("observed_cycles >= 1", name="observed_positive"),
        Index("ix_rul_predictions_machine_created", "machine_id", "created_at"),
    )

    subset: Mapped[str] = mapped_column(String(8))
    observed_cycles: Mapped[int] = mapped_column(Integer)
    predicted_rul_cycles: Mapped[float] = mapped_column(Float)
    rul_upper_cap: Mapped[int] = mapped_column(Integer)
    risk_level: Mapped[RiskLevel] = mapped_column(enum_type(RiskLevel, "risk_level"), index=True)
    model_family: Mapped[str] = mapped_column(String(64))
    top_factors: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)

    health_assessment: Mapped[MachineHealthAssessment | None] = relationship(
        back_populates="rul_prediction"
    )
    model_version: Mapped[ModelVersion] = relationship(lazy="joined")


# --- Maintenance -------------------------------------------------------------------


class MaintenanceTicket(TimestampMixin, Base):
    __tablename__ = "maintenance_tickets"
    __table_args__ = (
        CheckConstraint(
            "(status IN ('resolved', 'closed')) = (resolved_at IS NOT NULL)",
            name="resolved_has_timestamp",
        ),
        Index("ix_tickets_status_priority", "status", "priority"),
        Index("ix_tickets_machine_status", "machine_id", "status"),
        Index("ix_tickets_assignee_status", "assigned_to_id", "status"),
        Index("ix_tickets_due", "due_at", postgresql_where=text(ACTIVE_TICKET_SQL)),
        # The system keeps at most one live automatic ticket per machine, so a
        # machine that stays at high risk does not flood the queue.
        Index(
            "uq_tickets_one_active_automatic",
            "machine_id",
            unique=True,
            postgresql_where=text(f"source = 'automatic' AND {ACTIVE_TICKET_SQL}"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"))
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    status: Mapped[TicketStatus] = mapped_column(
        enum_type(TicketStatus, "status"), server_default=TicketStatus.OPEN.value
    )
    priority: Mapped[TicketPriority] = mapped_column(
        enum_type(TicketPriority, "priority"), server_default=TicketPriority.MEDIUM.value
    )
    source: Mapped[TicketSource] = mapped_column(
        enum_type(TicketSource, "source"), server_default=TicketSource.MANUAL.value
    )
    health_assessment_id: Mapped[int | None] = mapped_column(
        ForeignKey("machine_health_assessments.id", ondelete="SET NULL")
    )
    """The assessment that triggered an automatic ticket."""
    schedule_id: Mapped[int | None] = mapped_column(
        ForeignKey("maintenance_schedules.id", ondelete="SET NULL")
    )
    assigned_to_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    """NULL for tickets opened by the system."""
    due_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    resolved_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    closed_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)

    machine: Mapped[Machine] = relationship(lazy="joined")
    assigned_to: Mapped[User | None] = relationship(foreign_keys=[assigned_to_id], lazy="joined")
    activities: Mapped[list[MaintenanceActivity]] = relationship(
        back_populates="ticket", order_by="MaintenanceActivity.performed_at", passive_deletes=True
    )

    @property
    def is_overdue(self) -> bool:
        """True while the ticket is still live and past its due date."""
        return (
            self.due_at is not None
            and self.status in ACTIVE_TICKET_STATUSES
            and self.due_at < datetime.now(UTC)
        )


class MaintenanceActivity(Base):
    """Work done or a note recorded on a ticket. Append-only."""

    __tablename__ = "maintenance_activities"
    __table_args__ = (Index("ix_activities_ticket_performed", "ticket_id", "performed_at"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("maintenance_tickets.id", ondelete="CASCADE"))
    activity_type: Mapped[ActivityType] = mapped_column(enum_type(ActivityType, "activity_type"))
    description: Mapped[str] = mapped_column(Text)
    performed_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    performed_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())

    ticket: Mapped[MaintenanceTicket] = relationship(back_populates="activities")


class MaintenanceSchedule(TimestampMixin, Base):
    """Planned maintenance, one-off or recurring every ``interval_days``."""

    __tablename__ = "maintenance_schedules"
    __table_args__ = (
        CheckConstraint("interval_days IS NULL OR interval_days >= 1", name="interval_positive"),
        Index("ix_schedules_machine", "machine_id"),
        Index("ix_schedules_due", "next_due_at", postgresql_where=text("is_active")),
        # The automation keeps at most one live schedule of each automatic kind
        # per machine, so repeated events or planner runs cannot pile up jobs.
        Index(
            "uq_schedules_one_active_automated",
            "machine_id",
            "origin",
            unique=True,
            postgresql_where=text("is_active AND origin <> 'manual'"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"))
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    schedule_type: Mapped[ScheduleType] = mapped_column(
        enum_type(ScheduleType, "schedule_type"), server_default=ScheduleType.PREVENTIVE.value
    )
    interval_days: Mapped[int | None] = mapped_column(Integer)
    next_due_at: Mapped[datetime] = mapped_column(TIMESTAMP)
    last_completed_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    is_active: Mapped[bool] = mapped_column(Boolean, server_default=text("true"))
    created_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    origin: Mapped[ScheduleOrigin] = mapped_column(
        enum_type(ScheduleOrigin, "origin"), server_default=ScheduleOrigin.MANUAL.value
    )
    assigned_to_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    """Engineer expected to do the work (chosen by workload for automated schedules)."""

    machine: Mapped[Machine] = relationship(lazy="joined")
    assigned_to: Mapped[User | None] = relationship(foreign_keys=[assigned_to_id], lazy="joined")


# --- Cross-cutting -----------------------------------------------------------------


class Notification(Base):
    __tablename__ = "notifications"
    __table_args__ = (
        CheckConstraint("is_read = (read_at IS NOT NULL)", name="read_has_timestamp"),
        Index("ix_notifications_user_created", "user_id", "created_at"),
        Index("ix_notifications_unread", "user_id", postgresql_where=text("NOT is_read")),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    type: Mapped[NotificationType] = mapped_column(enum_type(NotificationType, "type"))
    severity: Mapped[NotificationSeverity] = mapped_column(
        enum_type(NotificationSeverity, "severity"), server_default=NotificationSeverity.INFO.value
    )
    title: Mapped[str] = mapped_column(String(200))
    message: Mapped[str] = mapped_column(Text)
    machine_id: Mapped[int | None] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"))
    ticket_id: Mapped[int | None] = mapped_column(
        ForeignKey("maintenance_tickets.id", ondelete="CASCADE")
    )
    is_read: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    read_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())


class MachineEvent(Base):
    """A structured event raised when a machine's condition changes. Append-only."""

    __tablename__ = "machine_events"
    __table_args__ = (
        Index("ix_events_machine_created", "machine_id", "created_at"),
        Index("ix_events_type_created", "event_type", "created_at"),
        Index("ix_events_created", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"))
    event_type: Mapped[EventType] = mapped_column(enum_type(EventType, "event_type"))
    severity: Mapped[NotificationSeverity] = mapped_column(
        enum_type(NotificationSeverity, "severity")
    )
    title: Mapped[str] = mapped_column(String(200))
    message: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    health_assessment_id: Mapped[int | None] = mapped_column(
        ForeignKey("machine_health_assessments.id", ondelete="SET NULL")
    )
    sensor_reading_id: Mapped[int | None] = mapped_column(
        ForeignKey("sensor_readings.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())

    machine: Mapped[Machine] = relationship(lazy="joined")


class MachineMonitorState(Base):
    """What the stream processor remembers about a machine between readings.

    Kept in the database, not in process memory, so alert deduplication and
    the inference schedule survive restarts and are shared by every worker.
    """

    __tablename__ = "machine_monitor_states"
    __table_args__ = (
        CheckConstraint("readings_since_inference >= 0", name="counter_non_negative"),
    )

    machine_id: Mapped[int] = mapped_column(
        ForeignKey("machines.id", ondelete="CASCADE"), primary_key=True
    )
    readings_total: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    readings_since_inference: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    last_inference_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    anomaly_active: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    failure_alert_active: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    """Latched while a critical failure prediction stands, so it is announced once."""
    limit_states: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    """Per channel: current limit level and debounce progress."""
    baselines: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    """Per channel: running mean and variance used to spot sudden changes."""
    last_stream_id: Mapped[str | None] = mapped_column(String(64))
    last_seq: Mapped[int | None] = mapped_column(BigInteger)
    """Last sequence number accepted from ``last_stream_id`` (resend detection)."""
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP, server_default=func.now(), onupdate=func.now()
    )


class AuditLog(Base):
    """Who changed what, when. Append-only; rows are never updated or deleted."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_entity", "entity_type", "entity_id", "created_at"),
        Index("ix_audit_actor_created", "actor_id", "created_at"),
        Index("ix_audit_created", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    actor_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    """NULL when the system acted on its own (for example an automatic ticket)."""
    action: Mapped[str] = mapped_column(String(64))
    entity_type: Mapped[str] = mapped_column(String(64))
    entity_id: Mapped[int | None] = mapped_column(BigInteger)
    changes: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    request_id: Mapped[str | None] = mapped_column(String(64))
    ip_address: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())

    actor: Mapped[User | None] = relationship(lazy="joined")


# --- Automation ----------------------------------------------------------------------


class AutomationOutbox(Base):
    """A machine event waiting to be delivered to the workflow engine.

    Written in the same transaction as the event (transactional outbox), so an
    event is never announced without being stored, nor stored without being
    eventually delivered. Delivery is at least once; receivers deduplicate by
    event id.
    """

    __tablename__ = "automation_outbox"
    __table_args__ = (
        CheckConstraint("attempts >= 0", name="attempts_non_negative"),
        CheckConstraint(
            "(status = 'delivered') = (delivered_at IS NOT NULL)", name="delivered_has_timestamp"
        ),
        Index("ix_outbox_due", "next_attempt_at", postgresql_where=text("status = 'pending'")),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("machine_events.id", ondelete="CASCADE"), unique=True
    )
    status: Mapped[OutboxStatus] = mapped_column(
        enum_type(OutboxStatus, "status"), server_default=OutboxStatus.PENDING.value
    )
    attempts: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    next_attempt_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())
    last_status_code: Mapped[int | None] = mapped_column(Integer)
    last_error: Mapped[str | None] = mapped_column(Text)
    delivered_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())

    event: Mapped[MachineEvent] = relationship(lazy="joined")


class AutomationRun(TimestampMixin, Base):
    """One execution of an automation step, keyed by an idempotency key.

    A repeated request with the same key returns the stored result instead of
    acting again, which makes workflow retries and event redeliveries safe.
    """

    __tablename__ = "automation_runs"
    __table_args__ = (
        CheckConstraint("attempts >= 1", name="attempts_positive"),
        Index("ix_runs_workflow_created", "workflow", "created_at"),
        Index("ix_runs_machine_created", "machine_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String(200), unique=True)
    workflow: Mapped[str] = mapped_column(String(100))
    execution_id: Mapped[str | None] = mapped_column(String(64))
    """The workflow engine's execution id, for cross-referencing its logs."""
    event_id: Mapped[int | None] = mapped_column(
        ForeignKey("machine_events.id", ondelete="SET NULL")
    )
    machine_id: Mapped[int | None] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"))
    action: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[AutomationRunStatus] = mapped_column(enum_type(AutomationRunStatus, "status"))
    attempts: Mapped[int] = mapped_column(Integer, server_default=text("1"))
    notified: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    """True once the notification for this run was delivered (so retries do not repeat it)."""
    result: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    error: Mapped[str | None] = mapped_column(Text)


class PredictionOutcome(Base):
    """The observed outcome of a failure prediction: ground truth for monitoring and retraining.

    One outcome per prediction. ``label_origin`` keeps recorded, simulated and
    replayed-dataset ground truth apart; metrics are reported per origin.
    """

    __tablename__ = "prediction_outcomes"
    __table_args__ = (
        UniqueConstraint("failure_prediction_id"),
        CheckConstraint(
            "failure_mode IS NULL OR failure_mode IN ('twf', 'hdf', 'pwf', 'osf', 'rnf')",
            name="known_failure_mode",
        ),
        CheckConstraint("failure_mode IS NULL OR failure_occurred", name="mode_needs_failure"),
        Index("ix_outcomes_machine_observed", "machine_id", "observed_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id", ondelete="CASCADE"))
    failure_prediction_id: Mapped[int] = mapped_column(
        ForeignKey("failure_predictions.id", ondelete="CASCADE")
    )
    failure_occurred: Mapped[bool] = mapped_column(Boolean)
    failure_mode: Mapped[str | None] = mapped_column(String(8))
    label_origin: Mapped[LabelOrigin] = mapped_column(enum_type(LabelOrigin, "label_origin"))
    observed_at: Mapped[datetime] = mapped_column(TIMESTAMP)
    notes: Mapped[str | None] = mapped_column(Text)
    recorded_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())

    failure_prediction: Mapped[FailurePrediction] = relationship(lazy="joined")


class DriftReport(Base):
    """One drift check of a monitoring scope (a model task) over a time window."""

    __tablename__ = "drift_reports"
    __table_args__ = (
        CheckConstraint("samples >= 0", name="samples_non_negative"),
        Index("ix_drift_reports_scope_created", "scope", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())
    scope: Mapped[str] = mapped_column(String(64))
    """The model task whose inputs were checked (``ai4i``, ``cmapss_fd001``...)."""
    status: Mapped[DriftStatus] = mapped_column(enum_type(DriftStatus, "status"))
    model_version: Mapped[str | None] = mapped_column(String(64))
    dataset_version: Mapped[str | None] = mapped_column(String(64))
    window_start: Mapped[datetime] = mapped_column(TIMESTAMP)
    window_end: Mapped[datetime] = mapped_column(TIMESTAMP)
    samples: Mapped[int] = mapped_column(Integer)
    machine_count: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    data_origins: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    """Readings per provenance (sensor, simulated, dataset_replay)."""
    drifted_features: Mapped[list[str]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    features: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    """Full per-feature comparison with the training reference."""
    auxiliary: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    """Channels no model uses (vibration, pressure), compared with a production baseline."""
    thresholds: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    recommendation: Mapped[dict[str, Any]] = mapped_column(
        JSONB, server_default=text("'{}'::jsonb")
    )
    """What the retraining policy concluded from this report."""
    triggered_by: Mapped[str] = mapped_column(String(64))
    """``schedule`` or ``user:<id>``."""
    machine_filter: Mapped[list[int] | None] = mapped_column(JSONB(none_as_null=True))


class DriftBaseline(Base):
    """A production-data reference for channels that no training data covers."""

    __tablename__ = "drift_baselines"
    __table_args__ = (Index("ix_drift_baselines_scope_created", "scope", "created_at"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())
    scope: Mapped[str] = mapped_column(String(64))
    window_start: Mapped[datetime] = mapped_column(TIMESTAMP)
    window_end: Mapped[datetime] = mapped_column(TIMESTAMP)
    samples: Mapped[int] = mapped_column(Integer)
    reference: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))


class RetrainingRun(Base):
    """One execution of the retraining pipeline for a model task."""

    __tablename__ = "retraining_runs"
    __table_args__ = (
        # At most one queued or running retraining per task.
        Index(
            "uq_retraining_runs_one_active_task",
            "task",
            unique=True,
            postgresql_where=text("status IN ('queued', 'running')"),
        ),
        Index("ix_retraining_runs_created", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    task: Mapped[str] = mapped_column(String(64))
    trigger: Mapped[RetrainingTrigger] = mapped_column(enum_type(RetrainingTrigger, "trigger"))
    status: Mapped[RetrainingStatus] = mapped_column(enum_type(RetrainingStatus, "status"))
    outcome: Mapped[RetrainingOutcome | None] = mapped_column(
        enum_type(RetrainingOutcome, "outcome")
    )
    reason: Mapped[str] = mapped_column(Text, server_default=text("''"))
    overrides: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    snapshot_id: Mapped[str | None] = mapped_column(String(12))
    data_validation: Mapped[dict[str, Any]] = mapped_column(
        JSONB, server_default=text("'{}'::jsonb")
    )
    baseline_version: Mapped[str | None] = mapped_column(String(64))
    candidate_version: Mapped[str | None] = mapped_column(String(64))
    evaluation_id: Mapped[str | None] = mapped_column(String(100))
    report: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    log_tail: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    requested_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
    finished_at: Mapped[datetime | None] = mapped_column(TIMESTAMP)
