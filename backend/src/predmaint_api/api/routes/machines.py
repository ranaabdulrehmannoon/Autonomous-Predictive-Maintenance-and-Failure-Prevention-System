"""Machine type, machine and sensor reading endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, status

from predmaint_api.api.deps import Admin, CurrentUser, Engineer, Machines, Paging, Predictions
from predmaint_api.db.enums import MonitoringProfile, RiskLevel
from predmaint_api.schemas.common import Page, UtcDatetime
from predmaint_api.schemas.predictions import (
    HealthAssessmentOut,
    ReadingsIngestOut,
    SensorReadingOut,
    SensorReadingsIn,
)
from predmaint_api.schemas.resources import (
    MachineCreate,
    MachineDetail,
    MachineOut,
    MachineTypeCreate,
    MachineTypeOut,
    MachineUpdate,
)

types_router = APIRouter(prefix="/machine-types", tags=["Machine types"])
router = APIRouter(prefix="/machines", tags=["Machines"])


@types_router.get("", response_model=list[MachineTypeOut], summary="List machine types")
def list_machine_types(_: CurrentUser, machines: Machines) -> object:
    return machines.list_types()


@types_router.post(
    "",
    response_model=MachineTypeOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create a machine type (admin)",
)
def create_machine_type(data: MachineTypeCreate, admin: Admin, machines: Machines) -> object:
    return machines.create_type(data, admin)


@types_router.get("/{type_id}", response_model=MachineTypeOut, summary="Get a machine type")
def get_machine_type(type_id: int, _: CurrentUser, machines: Machines) -> object:
    return machines.get_type(type_id)


@router.post(
    "", response_model=MachineOut, status_code=status.HTTP_201_CREATED, summary="Register a machine"
)
def register_machine(data: MachineCreate, engineer: Engineer, machines: Machines) -> object:
    return machines.create(data, engineer)


@router.get("", response_model=Page[MachineOut], summary="List machines")
def list_machines(
    _: CurrentUser,
    machines: Machines,
    paging: Paging,
    machine_type_id: int | None = None,
    monitoring_profile: MonitoringProfile | None = None,
    is_active: bool | None = None,
    risk_level: RiskLevel | None = None,
    search: Annotated[
        str | None, Query(max_length=100, description="Asset tag, name or location contains")
    ] = None,
    sort: Annotated[
        str | None,
        Query(
            description="asset_tag, name, location, created_at, last_assessed_at; '-' = descending"
        ),
    ] = None,
) -> object:
    items, total = machines.search(
        paging,
        machine_type_id=machine_type_id,
        monitoring_profile=monitoring_profile,
        is_active=is_active,
        risk_level=risk_level,
        search=search,
        sort=sort,
    )
    return Page[MachineOut].build(list(items), total, paging)


@router.get("/{machine_id}", response_model=MachineDetail, summary="Machine details")
def get_machine(machine_id: int, _: CurrentUser, machines: Machines) -> object:
    machine, summary = machines.detail(machine_id)
    return MachineDetail.model_validate(
        {**MachineOut.model_validate(machine).model_dump(), **summary}
    )


@router.patch("/{machine_id}", response_model=MachineOut, summary="Update machine information")
def update_machine(
    machine_id: int, data: MachineUpdate, engineer: Engineer, machines: Machines
) -> object:
    return machines.update(machine_id, data, engineer)


@router.post(
    "/{machine_id}/deactivate",
    response_model=MachineOut,
    summary="Deactivate a machine (admin); history is kept",
)
def deactivate_machine(machine_id: int, admin: Admin, machines: Machines) -> object:
    return machines.set_active(machine_id, False, admin)


@router.post(
    "/{machine_id}/activate", response_model=MachineOut, summary="Reactivate a machine (admin)"
)
def activate_machine(machine_id: int, admin: Admin, machines: Machines) -> object:
    return machines.set_active(machine_id, True, admin)


@router.get(
    "/{machine_id}/health-history",
    response_model=Page[HealthAssessmentOut],
    summary="Health assessments of a machine, newest first",
)
def machine_health_history(
    machine_id: int,
    _: CurrentUser,
    predictions: Predictions,
    paging: Paging,
    risk_level: RiskLevel | None = None,
    assessed_from: UtcDatetime | None = None,
    assessed_to: UtcDatetime | None = None,
    sort: Annotated[str | None, Query(description="assessed_at or -assessed_at")] = None,
) -> object:
    items, total = predictions.health_history(
        machine_id,
        paging,
        risk_level=risk_level,
        assessed_from=assessed_from,
        assessed_to=assessed_to,
        sort=sort,
    )
    return Page[HealthAssessmentOut].build(list(items), total, paging)


@router.post(
    "/{machine_id}/sensor-readings",
    response_model=ReadingsIngestOut,
    status_code=status.HTTP_201_CREATED,
    summary="Store sensor readings without running a model",
)
def ingest_readings(
    machine_id: int, data: SensorReadingsIn, engineer: Engineer, machines: Machines
) -> object:
    rows = machines.ingest(machine_id, data, engineer)
    return ReadingsIngestOut(stored=len(rows), first_id=rows[0].id, last_id=rows[-1].id)


@router.get(
    "/{machine_id}/sensor-readings",
    response_model=Page[SensorReadingOut],
    summary="Stored sensor readings of a machine",
)
def list_readings(
    machine_id: int,
    _: CurrentUser,
    machines: Machines,
    paging: Paging,
    recorded_from: UtcDatetime | None = None,
    recorded_to: UtcDatetime | None = None,
    sort: Annotated[str | None, Query(description="recorded_at, cycle; '-' = descending")] = None,
) -> object:
    items, total = machines.list_readings(
        machine_id, paging, recorded_from=recorded_from, recorded_to=recorded_to, sort=sort
    )
    return Page[SensorReadingOut].build(list(items), total, paging)
