"""The schema itself: migrations, constraints, relationships, and UTC timestamps.

These tests talk to PostgreSQL directly, bypassing the API, to prove the
database refuses bad data on its own.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import psycopg
import pytest
from alembic import command
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, func, inspect, select, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from predmaint_api.cli import alembic_config
from predmaint_api.db.enums import (
    AssessmentMode,
    MonitoringProfile,
    RiskLevel,
    TicketSource,
    TicketStatus,
    UserRole,
)
from predmaint_api.db.models import (
    AuditLog,
    Base,
    FailurePrediction,
    Machine,
    MachineHealthAssessment,
    MachineType,
    MaintenanceActivity,
    MaintenanceTicket,
    ModelVersion,
    Notification,
    SensorReading,
    User,
)

EXPECTED_TABLES = {
    "users", "machine_types", "machines", "sensor_readings", "machine_health_assessments",
    "failure_predictions", "anomaly_events", "rul_predictions", "maintenance_tickets",
    "maintenance_activities", "maintenance_schedules", "notifications", "model_versions",
    "audit_logs", "machine_events", "machine_monitor_states", "automation_outbox",
    "automation_runs", "prediction_outcomes", "drift_reports", "drift_baselines",
    "retraining_runs",
}  # fmt: skip


# --- migrations --------------------------------------------------------------------


def test_database_is_at_the_latest_migration(engine: Engine, database_url: URL) -> None:
    config = alembic_config(database_url.render_as_string(hide_password=False))
    head = ScriptDirectory.from_config(config).get_current_head()

    with engine.connect() as connection:
        current = MigrationContext.configure(connection).get_current_revision()

    assert current == head == "0004"
    assert set(inspect(engine).get_table_names()) == EXPECTED_TABLES | {"alembic_version"}


def test_models_and_migrations_do_not_drift(database_url: URL) -> None:
    """Fails if a model was changed without writing a migration."""
    config = alembic_config(database_url.render_as_string(hide_password=False))
    config.attributes["configure_logging"] = False

    command.check(config)  # raises when autogenerate would produce changes


def test_migration_downgrade_and_upgrade_round_trip(database_url: URL) -> None:
    """On a scratch database: up, down to nothing, up again."""
    admin_url = database_url.set(drivername="postgresql").render_as_string(hide_password=False)
    scratch = database_url.set(database=f"{database_url.database}_roundtrip")
    scratch_dsn = scratch.set(drivername="postgresql").render_as_string(hide_password=False)

    def tables() -> set[str]:
        with psycopg.connect(scratch_dsn) as connection:
            rows = connection.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            ).fetchall()
        return {row[0] for row in rows}

    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(f'DROP DATABASE IF EXISTS "{scratch.database}" WITH (FORCE)')
        admin.execute(f'CREATE DATABASE "{scratch.database}"')
    try:
        config = alembic_config(scratch.render_as_string(hide_password=False))
        config.attributes["configure_logging"] = False
        command.upgrade(config, "head")
        assert tables() == EXPECTED_TABLES | {"alembic_version"}
        command.downgrade(config, "base")
        assert tables() == {"alembic_version"}
        command.upgrade(config, "head")
        assert tables() == EXPECTED_TABLES | {"alembic_version"}
    finally:
        with psycopg.connect(admin_url, autocommit=True) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{scratch.database}" WITH (FORCE)')


def test_every_table_has_a_primary_key_and_timezone_aware_timestamps(engine: Engine) -> None:
    inspector = inspect(engine)
    for table in EXPECTED_TABLES:
        # One state row per machine, so that table is keyed by the machine.
        key = ["machine_id"] if table == "machine_monitor_states" else ["id"]
        assert inspector.get_pk_constraint(table)["constrained_columns"] == key, table
        for column in inspector.get_columns(table):
            if "TIMESTAMP" in str(column["type"]).upper():
                assert column["type"].timezone, f"{table}.{column['name']} is not timestamptz"  # type: ignore[attr-defined]


def test_foreign_key_columns_used_for_lookups_are_indexed(engine: Engine) -> None:
    """Every foreign key that list endpoints filter or join on leads an index."""
    inspector = inspect(engine)
    lookups = {
        "machines": ["machine_type_id"],
        "sensor_readings": ["machine_id"],
        "machine_health_assessments": ["machine_id"],
        "failure_predictions": ["machine_id", "health_assessment_id"],
        "anomaly_events": ["machine_id", "health_assessment_id"],
        "rul_predictions": ["machine_id", "health_assessment_id"],
        "maintenance_tickets": ["machine_id", "assigned_to_id"],
        "maintenance_activities": ["ticket_id"],
        "maintenance_schedules": ["machine_id"],
        "notifications": ["user_id"],
        "audit_logs": ["actor_id", "entity_type"],
        "automation_runs": ["machine_id"],
        "prediction_outcomes": ["machine_id", "failure_prediction_id"],
    }
    for table, columns in lookups.items():
        leading = {index["column_names"][0] for index in inspector.get_indexes(table)}
        for column in columns:
            assert column in leading, f"{table}.{column} has no index"


# --- fixtures for direct inserts ---------------------------------------------------


@pytest.fixture
def user(db: Session) -> User:
    row = User(email="direct@example.com", full_name="Direct", hashed_password="x")
    db.add(row)
    db.commit()
    return row


@pytest.fixture
def mill_type(db: Session) -> MachineType:
    found = db.scalar(select(MachineType).where(MachineType.code == "cnc_milling_machine"))
    assert found is not None
    return found


@pytest.fixture
def machine(db: Session, mill_type: MachineType, user: User) -> Machine:
    row = Machine(
        asset_tag="DB-1", name="Direct", machine_type_id=mill_type.id, created_by_id=user.id
    )
    db.add(row)
    db.commit()
    return row


@pytest.fixture
def model_version(db: Session) -> ModelVersion:
    found = db.scalar(select(ModelVersion).limit(1))
    if found is None:
        found = ModelVersion(task="ai4i", version="testversion", is_active=True)
        db.add(found)
        db.commit()
    return found


def rejected(db: Session, build: Callable[[], Any], constraint: str) -> None:
    """Assert that saving ``build()`` violates the named constraint."""
    db.add(build())
    with pytest.raises(IntegrityError) as excinfo:
        db.commit()
    db.rollback()
    assert constraint in str(excinfo.value.orig), str(excinfo.value.orig)


# --- constraints -------------------------------------------------------------------


def test_user_constraints(db: Session, user: User) -> None:
    def make(**fields: Any) -> User:
        return User(
            **{"email": "a@example.com", "full_name": "A", "hashed_password": "x", **fields}
        )

    rejected(db, lambda: make(email="direct@example.com"), "uq_users_email")
    rejected(db, lambda: make(email="Mixed@Example.com"), "ck_users_email_lowercase")
    rejected(db, lambda: make(full_name=None), "full_name")
    db.execute(text("SAVEPOINT s"))
    with pytest.raises(IntegrityError, match="ck_users_role"):
        db.execute(text("UPDATE users SET role = 'superuser'"))
    db.rollback()
    assert user.role is UserRole.VIEWER  # server default


def test_machine_and_type_constraints(
    db: Session, machine: Machine, mill_type: MachineType
) -> None:
    rejected(
        db,
        lambda: Machine(asset_tag="DB-1", name="Dup", machine_type_id=mill_type.id),
        "uq_machines_asset_tag",
    )
    rejected(
        db,
        lambda: Machine(asset_tag="DB-2", name="No type", machine_type_id=99999),
        "fk_machines_machine_type_id",
    )
    rejected(
        db,
        lambda: Machine(
            asset_tag="DB-3", name="Off", machine_type_id=mill_type.id, is_active=False
        ),
        "ck_machines_inactive_has_timestamp",
    )
    rejected(
        db,
        lambda: MachineType(
            code="e1", name="Engine", monitoring_profile=MonitoringProfile.CMAPSS_ENGINE
        ),
        "ck_machine_types_subset_matches_profile",
    )
    rejected(
        db,
        lambda: MachineType(
            code="e2",
            name="Engine",
            monitoring_profile=MonitoringProfile.CMAPSS_ENGINE,
            cmapss_subset="FD999",
        ),
        "ck_machine_types_known_subset",
    )
    # A machine type that is in use cannot be deleted.
    with pytest.raises(IntegrityError, match="fk_machines_machine_type_id"):
        db.execute(text("DELETE FROM machine_types WHERE id = :id"), {"id": mill_type.id})
    db.rollback()


def test_sensor_reading_constraints(db: Session, machine: Machine) -> None:
    def reading(**fields: Any) -> SensorReading:
        return SensorReading(**{"machine_id": machine.id, "values": {"a": 1}, **fields})

    db.add(reading(cycle=1))
    db.commit()
    rejected(db, lambda: reading(cycle=1), "uq_sensor_readings_machine_cycle")
    rejected(db, lambda: reading(cycle=0), "ck_sensor_readings_cycle_positive")
    rejected(db, lambda: reading(values=[1, 2]), "ck_sensor_readings_values_is_object")
    rejected(db, lambda: reading(machine_id=99999), "fk_sensor_readings_machine_id")
    # Snapshots have no cycle, so any number of them may coexist.
    db.add_all([reading(), reading()])
    db.commit()
    assert db.scalar(select(func.count()).select_from(SensorReading)) == 3


def test_prediction_constraints(db: Session, machine: Machine, model_version: ModelVersion) -> None:
    def prediction(**fields: Any) -> FailurePrediction:
        base = {
            "machine_id": machine.id,
            "model_version_id": model_version.id,
            "failure_probability": 0.5,
            "is_failure_predicted": True,
            "decision_threshold": 0.5,
            "risk_level": RiskLevel.HIGH,
            "model_family": "rf",
            "top_factors": [],
        }
        return FailurePrediction(**{**base, **fields})

    rejected(
        db, lambda: prediction(failure_probability=1.2), "ck_failure_predictions_probability_range"
    )
    rejected(
        db, lambda: prediction(failure_probability=-0.1), "ck_failure_predictions_probability_range"
    )
    rejected(
        db, lambda: prediction(model_version_id=99999), "fk_failure_predictions_model_version_id"
    )
    db.add(prediction())
    db.commit()
    # A model version that produced predictions cannot be deleted.
    with pytest.raises(IntegrityError, match="fk_failure_predictions_model_version_id"):
        db.execute(text("DELETE FROM model_versions WHERE id = :id"), {"id": model_version.id})
    db.rollback()
    with pytest.raises(IntegrityError, match="ck_failure_predictions_risk_level"):
        db.execute(text("UPDATE failure_predictions SET risk_level = 'doomed'"))
    db.rollback()


def test_only_one_active_model_version_per_task(db: Session, model_version: ModelVersion) -> None:
    rejected(
        db,
        lambda: ModelVersion(task=model_version.task, version="another", is_active=True),
        "uq_model_versions_active_task",
    )
    rejected(
        db,
        lambda: ModelVersion(task=model_version.task, version=model_version.version),
        "uq_model_versions_task",
    )
    db.add(ModelVersion(task=model_version.task, version="older", is_active=False))
    db.commit()
    db.execute(text("DELETE FROM model_versions WHERE version = 'older'"))
    db.commit()


def test_ticket_constraints(db: Session, machine: Machine) -> None:
    def ticket(**fields: Any) -> MaintenanceTicket:
        return MaintenanceTicket(**{"machine_id": machine.id, "title": "T", **fields})

    rejected(
        db,
        lambda: ticket(status=TicketStatus.RESOLVED),
        "ck_maintenance_tickets_resolved_has_timestamp",
    )
    rejected(
        db,
        lambda: ticket(resolved_at=datetime.now(UTC)),
        "ck_maintenance_tickets_resolved_has_timestamp",
    )
    db.add(ticket(source=TicketSource.AUTOMATIC))
    db.commit()
    # A second live automatic ticket for the same machine is refused by the database.
    rejected(
        db,
        lambda: ticket(source=TicketSource.AUTOMATIC, status=TicketStatus.IN_PROGRESS),
        "uq_tickets_one_active_automatic",
    )
    # Manual tickets, and automatic ones that are finished, are not limited.
    db.add_all([
        ticket(), ticket(),
        ticket(source=TicketSource.AUTOMATIC, status=TicketStatus.CANCELLED),
        ticket(source=TicketSource.AUTOMATIC, status=TicketStatus.RESOLVED,
               resolved_at=datetime.now(UTC)),
    ])  # fmt: skip
    db.commit()
    assert db.scalar(select(func.count()).select_from(MaintenanceTicket)) == 5


def test_notification_constraint(db: Session, user: User) -> None:
    rejected(
        db,
        lambda: Notification(
            user_id=user.id, type="risk_alert", title="t", message="m", is_read=True
        ),
        "ck_notifications_read_has_timestamp",
    )


# --- relationships and delete behaviour --------------------------------------------


def test_deleting_a_machine_removes_its_data_but_never_the_audit_log(
    db: Session, machine: Machine, user: User, model_version: ModelVersion
) -> None:
    reading = SensorReading(machine_id=machine.id, values={"a": 1})
    assessment = MachineHealthAssessment(
        machine_id=machine.id,
        mode=AssessmentMode.AI4I_SNAPSHOT,
        overall_risk_level=RiskLevel.HIGH,
        recommended_action="a",
        methodology_note="m",
    )
    db.add_all([reading, assessment])
    db.flush()
    ticket = MaintenanceTicket(machine_id=machine.id, title="T", health_assessment_id=assessment.id)
    db.add_all([
        ticket,
        FailurePrediction(
            machine_id=machine.id, model_version_id=model_version.id, sensor_reading_id=reading.id,
            health_assessment_id=assessment.id, failure_probability=0.9, is_failure_predicted=True,
            decision_threshold=0.5, risk_level=RiskLevel.HIGH, model_family="rf", top_factors=[],
        ),
        AuditLog(
            actor_id=user.id, action="machine.created", entity_type="machine",
            entity_id=machine.id,
        ),
    ])  # fmt: skip
    db.flush()
    db.add_all([
        MaintenanceActivity(ticket_id=ticket.id, activity_type="note", description="d"),
        Notification(
            user_id=user.id, type="risk_alert", title="t", message="m", ticket_id=ticket.id
        ),
    ])  # fmt: skip
    db.commit()

    db.execute(text("DELETE FROM machines WHERE id = :id"), {"id": machine.id})
    db.commit()

    for model in (
        SensorReading,
        MachineHealthAssessment,
        FailurePrediction,
        MaintenanceTicket,
        MaintenanceActivity,
        Notification,
    ):
        assert db.scalar(select(func.count()).select_from(model)) == 0, model.__tablename__
    assert db.scalar(select(func.count()).select_from(AuditLog)) == 1  # history survives
    assert db.get(ModelVersion, model_version.id) is not None


def test_deleting_a_user_keeps_their_work_and_clears_the_reference(
    db: Session, machine: Machine, user: User
) -> None:
    ticket = MaintenanceTicket(
        machine_id=machine.id, title="T", created_by_id=user.id, assigned_to_id=user.id
    )
    db.add_all([
        ticket,
        SensorReading(machine_id=machine.id, values={"a": 1}, submitted_by_id=user.id),
        AuditLog(actor_id=user.id, action="x", entity_type="machine", entity_id=machine.id),
        Notification(user_id=user.id, type="risk_alert", title="t", message="m"),
    ])  # fmt: skip
    db.commit()

    db.execute(text("DELETE FROM users WHERE id = :id"), {"id": user.id})
    db.commit()
    db.expire_all()

    kept = db.scalar(select(MaintenanceTicket))
    assert kept is not None and kept.created_by_id is None and kept.assigned_to_id is None
    assert db.scalar(select(SensorReading.submitted_by_id)) is None
    assert db.scalar(select(func.count()).select_from(AuditLog)) == 1
    assert db.scalar(select(AuditLog.actor_id)) is None
    assert db.get(Machine, machine.id).created_by_id is None  # type: ignore[union-attr]
    # A user's own inbox goes with them.
    assert db.scalar(select(func.count()).select_from(Notification)) == 0


def test_relationships_load_related_rows(
    db: Session, machine: Machine, mill_type: MachineType
) -> None:
    ticket = MaintenanceTicket(machine_id=machine.id, title="T")
    db.add(ticket)
    db.flush()
    db.add_all([
        MaintenanceActivity(ticket_id=ticket.id, activity_type="note", description="second",
                            performed_at=datetime.now(UTC)),
        MaintenanceActivity(ticket_id=ticket.id, activity_type="repair", description="first",
                            performed_at=datetime.now(UTC) - timedelta(hours=2)),
    ])  # fmt: skip
    db.commit()
    db.expire_all()

    loaded = db.get(MaintenanceTicket, ticket.id)
    assert loaded is not None
    assert loaded.machine.asset_tag == "DB-1"
    assert loaded.machine.machine_type.code == mill_type.code
    assert [a.description for a in loaded.activities] == ["first", "second"]
    assert machine in db.get(MachineType, mill_type.id).machines  # type: ignore[union-attr]


# --- UTC ---------------------------------------------------------------------------


def test_timestamps_are_stored_and_returned_in_utc(db: Session, machine: Machine) -> None:
    karachi = timezone(timedelta(hours=5))
    local = datetime(2026, 6, 1, 14, 30, tzinfo=karachi)
    db.add(SensorReading(machine_id=machine.id, values={"a": 1}, recorded_at=local))
    db.commit()
    db.expire_all()

    stored = db.scalar(select(SensorReading))
    assert stored is not None
    assert stored.recorded_at == local  # the same instant
    assert stored.recorded_at.utcoffset() == timedelta(0)
    assert stored.recorded_at.hour == 9  # 14:30 at UTC+5 is 09:30 UTC
    assert abs(stored.created_at - datetime.now(UTC)) < timedelta(minutes=1)
    assert db.scalar(text("SHOW timezone")).lower() == "utc"


def test_every_model_is_covered_by_the_migration(engine: Engine) -> None:
    assert {table.name for table in Base.metadata.sorted_tables} == EXPECTED_TABLES
