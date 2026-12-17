"""Machine types, machines, and the sensor readings stored for them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from predmaint_api.db.enums import MonitoringProfile
from predmaint_api.db.models import Machine, MachineType, SensorReading, User
from predmaint_api.errors import ConflictError, InvalidInputError, NotFoundError
from predmaint_api.metrics import READINGS_STORED
from predmaint_api.repositories.core import MachineRepository, ReadingRepository
from predmaint_api.schemas.common import PageParams
from predmaint_api.schemas.predictions import EngineCycle, SensorReadingsIn, SnapshotReading
from predmaint_api.schemas.resources import MachineCreate, MachineTypeCreate, MachineUpdate
from predmaint_api.services.base import AuditService, RequestContext, diff, utcnow

DEFAULT_MACHINE_TYPES: tuple[dict[str, Any], ...] = (
    {
        "code": "cnc_milling_machine",
        "name": "CNC milling machine",
        "description": "Machining equipment monitored through process snapshots "
        "(temperatures, speed, torque, tool wear). Served by the AI4I 2020 failure "
        "classifier and anomaly detector.",
        "monitoring_profile": MonitoringProfile.AI4I_SNAPSHOT,
        "cmapss_subset": None,
    },
    *(
        {
            "code": f"turbofan_{subset.lower()}",
            "name": f"Turbofan engine ({subset}: {conditions}, {faults})",
            "description": f"Turbofan engine monitored per operating cycle. Served by the "
            f"C-MAPSS {subset} remaining-useful-life model.",
            "monitoring_profile": MonitoringProfile.CMAPSS_ENGINE,
            "cmapss_subset": subset,
        }
        for subset, conditions, faults in (
            ("FD001", "one operating condition", "one fault mode"),
            ("FD002", "six operating conditions", "one fault mode"),
            ("FD003", "one operating condition", "two fault modes"),
            ("FD004", "six operating conditions", "two fault modes"),
        )
    ),
)
"""Machine types the trained models can serve. Created on first start."""


class MachineService:
    def __init__(self, session: Session, context: RequestContext) -> None:
        self.session = session
        self.machines = MachineRepository(session)
        self.readings = ReadingRepository(session)
        self.audit = AuditService(session, context)

    # --- machine types ---

    def ensure_default_types(self) -> int:
        """Create any missing default machine type. Idempotent; commits."""
        created = 0
        for definition in DEFAULT_MACHINE_TYPES:
            if self.machines.get_type_by_code(definition["code"]) is None:
                self.machines.add_type(MachineType(**definition))
                created += 1
        self.session.commit()
        return created

    def list_types(self) -> Sequence[MachineType]:
        return self.machines.list_types()

    def get_type(self, type_id: int) -> MachineType:
        machine_type = self.machines.get_type(type_id)
        if machine_type is None:
            raise NotFoundError("Machine type not found.")
        return machine_type

    def create_type(self, data: MachineTypeCreate, actor: User) -> MachineType:
        is_engine = data.monitoring_profile is MonitoringProfile.CMAPSS_ENGINE
        if is_engine != (data.cmapss_subset is not None):
            raise InvalidInputError(
                "cmapss_subset is required for the cmapss_engine profile and not allowed otherwise."
            )
        if self.machines.get_type_by_code(data.code) is not None:
            raise ConflictError(f"Machine type '{data.code}' already exists.")
        machine_type = self.machines.add_type(MachineType(**data.model_dump()))
        self.audit.record(
            actor=actor,
            action="machine_type.created",
            entity_type="machine_type",
            entity_id=machine_type.id,
            changes=data.model_dump(),
        )
        self.session.commit()
        return machine_type

    # --- machines ---

    def get(self, machine_id: int) -> Machine:
        machine = self.machines.get(machine_id)
        if machine is None:
            raise NotFoundError("Machine not found.")
        return machine

    def detail(self, machine_id: int) -> tuple[Machine, dict[str, Any]]:
        machine = self.get(machine_id)
        return machine, self.machines.summary(machine_id)

    def search(self, params: PageParams, **filters: Any) -> tuple[Sequence[Machine], int]:
        return self.machines.search(params, **filters)

    def create(self, data: MachineCreate, actor: User) -> Machine:
        if self.machines.get_type(data.machine_type_id) is None:
            raise InvalidInputError(f"Machine type {data.machine_type_id} does not exist.")
        if self.machines.get_by_asset_tag(data.asset_tag) is not None:
            raise ConflictError(f"A machine with asset tag '{data.asset_tag}' already exists.")
        machine = Machine(**data.model_dump(), created_by_id=actor.id)
        try:
            self.machines.add(machine)
        except IntegrityError as exc:  # concurrent registration of the same tag
            self.session.rollback()
            raise ConflictError(
                f"A machine with asset tag '{data.asset_tag}' already exists."
            ) from exc
        self.audit.record(
            actor=actor,
            action="machine.created",
            entity_type="machine",
            entity_id=machine.id,
            changes={"asset_tag": machine.asset_tag, "machine_type_id": machine.machine_type_id},
        )
        self.session.commit()
        return machine

    def update(self, machine_id: int, data: MachineUpdate, actor: User) -> Machine:
        machine = self.get(machine_id)
        changes = data.model_dump(exclude_unset=True)
        for required in ("name", "criticality"):
            if required in changes and changes[required] is None:
                raise InvalidInputError(f"{required} cannot be null.")
        before = {key: getattr(machine, key) for key in changes}
        for key, value in changes.items():
            setattr(machine, key, value)
        changed = diff(before, changes)
        if changed:
            self.audit.record(
                actor=actor,
                action="machine.updated",
                entity_type="machine",
                entity_id=machine.id,
                changes=changed,
            )
            self.session.commit()
        return machine

    def set_active(self, machine_id: int, active: bool, actor: User) -> Machine:
        """Deactivate or reactivate a machine.

        Deactivation is a soft delete: history is kept, and the machine stops
        accepting readings and predictions.
        """
        machine = self.get(machine_id)
        if machine.is_active == active:
            state = "active" if active else "inactive"
            raise ConflictError(f"The machine is already {state}.")
        machine.is_active = active
        machine.deactivated_at = None if active else utcnow()
        self.audit.record(
            actor=actor,
            action="machine.activated" if active else "machine.deactivated",
            entity_type="machine",
            entity_id=machine.id,
        )
        self.session.commit()
        return machine

    # --- sensor readings ---

    def ingest(self, machine_id: int, data: SensorReadingsIn, actor: User) -> list[SensorReading]:
        """Store readings for a machine; they must match the machine's type."""
        machine = self.get(machine_id)
        if data.snapshots is not None:
            rows = [self.add_snapshot(machine, snapshot, actor) for snapshot in data.snapshots]
        else:
            assert data.cycles is not None
            rows = self.add_cycles(machine, data.cycles, actor)
        self.session.commit()
        return rows

    def add_snapshot(
        self,
        machine: Machine,
        snapshot: SnapshotReading,
        actor: User,
        context: dict[str, Any] | None = None,
    ) -> SensorReading:
        """Queue one snapshot reading. Does not commit."""
        require_profile(machine, MonitoringProfile.AI4I_SNAPSHOT, "Snapshot readings")
        require_active(machine)
        row = SensorReading(
            machine_id=machine.id,
            recorded_at=snapshot.recorded_at or utcnow(),
            values=snapshot.sensor_values(),
            source=snapshot.source,
            context=context,
            submitted_by_id=actor.id,
        )
        stored = self.readings.add_all([row])[0]
        READINGS_STORED.labels(MonitoringProfile.AI4I_SNAPSHOT.value, snapshot.source.value).inc()
        return stored

    def add_cycles(
        self,
        machine: Machine,
        cycles: list[EngineCycle],
        actor: User,
        context: dict[str, Any] | None = None,
    ) -> list[SensorReading]:
        """Append engine cycles to a machine's history. Does not commit.

        The history must stay gap-free: new cycles have to continue directly
        after the last stored one. The models read the history as a time
        series, so a gap or a rewritten cycle would silently distort every
        rolling and trend feature.
        """
        require_profile(machine, MonitoringProfile.CMAPSS_ENGINE, "Engine cycles")
        require_active(machine)
        numbers = [cycle.cycle for cycle in cycles]
        if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
            raise InvalidInputError("Cycles in one request must be consecutive (no gaps).")
        last = self.readings.max_cycle(machine.id)
        expected = 1 if last is None else last + 1
        if numbers[0] != expected:
            if last is not None and numbers[0] <= last:
                raise ConflictError(
                    f"Cycle {numbers[0]} is already stored; stored cycles cannot be changed.",
                    details={"last_stored_cycle": last, "next_expected_cycle": expected},
                )
            raise ConflictError(
                f"Cycle history must be continuous: expected cycle {expected} next, "
                f"got {numbers[0]}.",
                details={"last_stored_cycle": last, "next_expected_cycle": expected},
            )
        now = utcnow()
        rows = [
            SensorReading(
                machine_id=machine.id,
                recorded_at=cycle.recorded_at or now,
                cycle=cycle.cycle,
                values=cycle.sensor_values(),
                source=cycle.source,
                context=context,
                submitted_by_id=actor.id,
            )
            for cycle in cycles
        ]
        try:
            stored = self.readings.add_all(rows)
        except IntegrityError as exc:  # a concurrent request stored the same cycle first
            self.session.rollback()
            raise ConflictError("These cycles were stored by another request.") from exc
        for row in rows:
            READINGS_STORED.labels(MonitoringProfile.CMAPSS_ENGINE.value, row.source.value).inc()
        return stored

    def list_readings(
        self, machine_id: int, params: PageParams, **filters: Any
    ) -> tuple[Sequence[SensorReading], int]:
        self.get(machine_id)
        return self.readings.search(params, machine_id=machine_id, **filters)


def require_profile(machine: Machine, profile: MonitoringProfile, what: str) -> None:
    actual = machine.machine_type.monitoring_profile
    if actual is not profile:
        raise ConflictError(
            f"{what} are not supported for machine type '{machine.machine_type.code}' "
            f"(monitoring profile '{actual.value}').",
            details={"required_profile": profile.value, "machine_profile": actual.value},
        )


def require_active(machine: Machine) -> None:
    if not machine.is_active:
        raise ConflictError(
            f"Machine '{machine.asset_tag}' is deactivated. Reactivate it to submit data."
        )
