"""Dashboard, analytics and chart-data endpoints (read-only)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from predmaint_api.api.deps import CurrentUser, DbSession
from predmaint_api.schemas.insights import AnalyticsOverview, DashboardSummary, RulAccuracy
from predmaint_api.schemas.predictions import SensorReadingOut
from predmaint_api.services.insights import InsightsService

router = APIRouter(tags=["Dashboard and analytics"])


@router.get(
    "/dashboard/summary",
    response_model=DashboardSummary,
    summary="Fleet totals for the overview dashboard",
)
def dashboard_summary(_: CurrentUser, db: DbSession) -> object:
    return InsightsService(db).dashboard_summary()


@router.get(
    "/analytics/overview",
    response_model=AnalyticsOverview,
    summary="Daily trends, maintenance statistics and per-machine performance",
)
def analytics_overview(
    _: CurrentUser,
    db: DbSession,
    days: Annotated[int, Query(ge=1, le=365, description="Period length in days")] = 30,
) -> object:
    return InsightsService(db).analytics(days)


@router.get(
    "/predictions/rul/accuracy",
    response_model=RulAccuracy,
    summary="RUL predictions against the true RUL, where it is known",
)
def rul_accuracy(
    _: CurrentUser,
    db: DbSession,
    machine_id: int | None = None,
    limit: Annotated[int, Query(ge=1, le=5000)] = 1000,
) -> object:
    return InsightsService(db).rul_accuracy(machine_id, limit)


@router.get(
    "/machines/{machine_id}/sensor-readings/series",
    response_model=list[SensorReadingOut],
    summary="The latest readings of a machine, oldest first, for charts",
)
def readings_series(
    machine_id: int,
    _: CurrentUser,
    db: DbSession,
    limit: Annotated[int, Query(ge=1, le=2000)] = 300,
) -> object:
    return InsightsService(db).readings_series(machine_id, limit)
