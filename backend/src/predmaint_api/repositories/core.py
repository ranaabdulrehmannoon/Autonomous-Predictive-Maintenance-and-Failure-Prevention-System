"""Repositories for users, machines, sensor readings and model versions."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, ClassVar

from sqlalchemy import func, or_, select, update

from predmaint_api.db.enums import MonitoringProfile, RiskLevel, UserRole
from predmaint_api.db.models import (
    ACTIVE_TICKET_SQL,
    Machine,
    MachineType,
    MaintenanceTicket,
    ModelVersion,
    SensorReading,
    User,
)
from predmaint_api.repositories.base import Repository, SortColumns, apply_sort, paginate
from predmaint_api.schemas.common import PageParams


def _like(term: str) -> str:
    """Escape LIKE wildcards in user input and wrap it for a contains-match."""
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


class UserRepository(Repository):
    SORTABLE: ClassVar[SortColumns] = {
        "email": User.email,
        "full_name": User.full_name,
        "created_at": User.created_at,
        "last_login_at": User.last_login_at,
    }

    def get(self, user_id: int) -> User | None:
        return self.session.get(User, user_id)

    def get_by_email(self, email: str) -> User | None:
        return self.session.scalar(select(User).where(User.email == email.lower()))

    def add(self, user: User) -> User:
        self.session.add(user)
        self.session.flush()
        return user

    def count(self) -> int:
        return int(self.session.scalar(select(func.count()).select_from(User)) or 0)

    def count_active_admins(self) -> int:
        statement = (
            select(func.count())
            .select_from(User)
            .where(User.role == UserRole.ADMIN, User.is_active)
        )
        return int(self.session.scalar(statement) or 0)

    def active_with_roles(self, roles: Sequence[UserRole]) -> Sequence[User]:
        statement = select(User).where(User.is_active, User.role.in_(roles)).order_by(User.id)
        return self.session.scalars(statement).all()

    def search(
        self,
        params: PageParams,
        *,
        role: UserRole | None = None,
        is_active: bool | None = None,
        search: str | None = None,
        sort: str | None = None,
    ) -> tuple[Sequence[User], int]:
        statement = select(User)
        if role is not None:
            statement = statement.where(User.role == role)
        if is_active is not None:
            statement = statement.where(User.is_active == is_active)
        if search:
            pattern = _like(search)
            statement = statement.where(
                or_(
                    User.email.ilike(pattern, escape="\\"),
                    User.full_name.ilike(pattern, escape="\\"),
                )
            )
        statement = apply_sort(statement, sort, self.SORTABLE, default="email", tiebreak=User.id)
        return paginate(self.session, statement, params)


class MachineRepository(Repository):
    SORTABLE: ClassVar[SortColumns] = {
        "asset_tag": Machine.asset_tag,
        "name": Machine.name,
        "created_at": Machine.created_at,
        "last_assessed_at": Machine.last_assessed_at,
        "location": Machine.location,
    }

    # --- machine types ---

    def get_type(self, type_id: int) -> MachineType | None:
        return self.session.get(MachineType, type_id)

    def get_type_by_code(self, code: str) -> MachineType | None:
        return self.session.scalar(select(MachineType).where(MachineType.code == code))

    def list_types(self) -> Sequence[MachineType]:
        return self.session.scalars(select(MachineType).order_by(MachineType.code)).all()

    def add_type(self, machine_type: MachineType) -> MachineType:
        self.session.add(machine_type)
        self.session.flush()
        return machine_type

    # --- machines ---

    def get(self, machine_id: int, *, for_update: bool = False) -> Machine | None:
        statement = select(Machine).where(Machine.id == machine_id)
        if for_update:
            # Serialises concurrent assessments of one machine, so two requests
            # cannot both decide to open an automatic ticket.
            statement = statement.with_for_update(of=Machine)
        return self.session.scalar(statement)

    def get_by_asset_tag(self, asset_tag: str) -> Machine | None:
        return self.session.scalar(select(Machine).where(Machine.asset_tag == asset_tag))

    def add(self, machine: Machine) -> Machine:
        self.session.add(machine)
        self.session.flush()
        return machine

    def search(
        self,
        params: PageParams,
        *,
        machine_type_id: int | None = None,
        monitoring_profile: MonitoringProfile | None = None,
        is_active: bool | None = None,
        risk_level: RiskLevel | None = None,
        search: str | None = None,
        sort: str | None = None,
    ) -> tuple[Sequence[Machine], int]:
        statement = select(Machine).join(Machine.machine_type)
        if machine_type_id is not None:
            statement = statement.where(Machine.machine_type_id == machine_type_id)
        if monitoring_profile is not None:
            statement = statement.where(MachineType.monitoring_profile == monitoring_profile)
        if is_active is not None:
            statement = statement.where(Machine.is_active == is_active)
        if risk_level is not None:
            statement = statement.where(Machine.current_risk_level == risk_level)
        if search:
            pattern = _like(search)
            statement = statement.where(
                or_(
                    Machine.asset_tag.ilike(pattern, escape="\\"),
                    Machine.name.ilike(pattern, escape="\\"),
                    Machine.location.ilike(pattern, escape="\\"),
                )
            )
        statement = apply_sort(
            statement, sort, self.SORTABLE, default="asset_tag", tiebreak=Machine.id
        )
        return paginate(self.session, statement, params)

    def summary(self, machine_id: int) -> dict[str, Any]:
        """Counts shown on the machine detail view, in one round trip."""
        open_tickets = (
            select(func.count())
            .select_from(MaintenanceTicket)
            .where(MaintenanceTicket.machine_id == machine_id)
            .where(MaintenanceTicket.status.in_(("open", "in_progress", "on_hold")))
            .scalar_subquery()
        )
        readings = (
            select(func.count(), func.max(SensorReading.recorded_at))
            .where(SensorReading.machine_id == machine_id)
            .subquery()
        )
        row = self.session.execute(select(open_tickets, readings.c[0], readings.c[1])).one()
        return {"open_tickets": row[0], "sensor_readings": row[1], "latest_reading_at": row[2]}


assert "open" in ACTIVE_TICKET_SQL  # the literal above mirrors the index predicate


class ReadingRepository(Repository):
    SORTABLE: ClassVar[SortColumns] = {
        "recorded_at": SensorReading.recorded_at,
        "cycle": SensorReading.cycle,
    }

    def add_all(self, readings: list[SensorReading]) -> list[SensorReading]:
        self.session.add_all(readings)
        self.session.flush()
        return readings

    def existing_cycles(self, machine_id: int, cycles: Sequence[int]) -> list[int]:
        statement = (
            select(SensorReading.cycle)
            .where(SensorReading.machine_id == machine_id, SensorReading.cycle.in_(cycles))
            .order_by(SensorReading.cycle)
        )
        return [int(c) for c in self.session.scalars(statement).all() if c is not None]

    def max_cycle(self, machine_id: int) -> int | None:
        return self.session.scalar(
            select(func.max(SensorReading.cycle)).where(SensorReading.machine_id == machine_id)
        )

    def cycle_history(self, machine_id: int) -> Sequence[SensorReading]:
        """Every stored engine cycle of a machine, oldest first."""
        statement = (
            select(SensorReading)
            .where(SensorReading.machine_id == machine_id, SensorReading.cycle.is_not(None))
            .order_by(SensorReading.cycle)
        )
        return self.session.scalars(statement).all()

    def search(
        self,
        params: PageParams,
        *,
        machine_id: int,
        recorded_from: datetime | None = None,
        recorded_to: datetime | None = None,
        sort: str | None = None,
    ) -> tuple[Sequence[SensorReading], int]:
        statement = select(SensorReading).where(SensorReading.machine_id == machine_id)
        if recorded_from is not None:
            statement = statement.where(SensorReading.recorded_at >= recorded_from)
        if recorded_to is not None:
            statement = statement.where(SensorReading.recorded_at <= recorded_to)
        statement = apply_sort(
            statement, sort, self.SORTABLE, default="-recorded_at", tiebreak=SensorReading.id
        )
        return paginate(self.session, statement, params)


class ModelVersionRepository(Repository):
    def get(self, model_id: int) -> ModelVersion | None:
        return self.session.get(ModelVersion, model_id)

    def find(self, task: str, version: str) -> ModelVersion | None:
        return self.session.scalar(
            select(ModelVersion).where(ModelVersion.task == task, ModelVersion.version == version)
        )

    def active(self, task: str) -> ModelVersion | None:
        return self.session.scalar(
            select(ModelVersion).where(ModelVersion.task == task, ModelVersion.is_active)
        )

    def list(self, *, task: str | None = None, active_only: bool = False) -> Sequence[ModelVersion]:
        statement = select(ModelVersion)
        if task:
            statement = statement.where(ModelVersion.task == task)
        if active_only:
            statement = statement.where(ModelVersion.is_active)
        statement = statement.order_by(ModelVersion.task, ModelVersion.trained_at.desc())
        return self.session.scalars(statement).all()

    def add(self, model: ModelVersion) -> ModelVersion:
        self.session.add(model)
        self.session.flush()
        return model

    def deactivate_others(self, task: str, keep_version: str) -> None:
        self.session.execute(
            update(ModelVersion)
            .where(ModelVersion.task == task, ModelVersion.version != keep_version)
            .where(ModelVersion.is_active)
            .values(is_active=False)
        )
