"""Model inference, prediction history and model information endpoints."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, status

from predmaint_api.api.deps import (
    Admin,
    CurrentUser,
    Engineer,
    Paging,
    Predictions,
    Registry,
    limit_predictions,
)
from predmaint_api.db.enums import RiskLevel
from predmaint_api.schemas.common import ApiModel, Page, UtcDatetime
from predmaint_api.schemas.predictions import (
    AnomalyEventOut,
    AnomalyEventResponse,
    FailurePredictionOut,
    FailurePredictionResponse,
    HealthAssessmentOut,
    HealthAssessmentRequest,
    HealthAssessmentResponse,
    RulPredictionOut,
    RulPredictionResponse,
    RulRequest,
    SnapshotReading,
)
from predmaint_api.schemas.resources import ModelSyncOut, ModelVersionDetail, ModelVersionOut

inference_router = APIRouter(
    prefix="/machines/{machine_id}",
    tags=["Predictions"],
    dependencies=[Depends(limit_predictions)],
)
history_router = APIRouter(prefix="/predictions", tags=["Prediction history"])
assessments_router = APIRouter(prefix="/health-assessments", tags=["Prediction history"])
models_router = APIRouter(prefix="/models", tags=["Models"])

SORT_HELP = "created_at or the score field; prefix '-' for descending"


def _with_notes(
    out: type[ApiModel], response: type[ApiModel], row: object, **extra: Any
) -> ApiModel:
    return response.model_validate({**out.model_validate(row).model_dump(), **extra})


# --- inference ---------------------------------------------------------------------


@inference_router.post(
    "/predictions/failure",
    response_model=FailurePredictionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Predict the probability of machine failure from a snapshot",
)
def predict_failure(
    machine_id: int, snapshot: SnapshotReading, engineer: Engineer, predictions: Predictions
) -> object:
    row, note, warnings = predictions.predict_failure(machine_id, snapshot, engineer)
    return _with_notes(
        FailurePredictionOut, FailurePredictionResponse, row, note=note, input_warnings=warnings
    )


@inference_router.post(
    "/predictions/anomaly",
    response_model=AnomalyEventResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Score how unusual a snapshot is compared with normal operation",
)
def detect_anomaly(
    machine_id: int, snapshot: SnapshotReading, engineer: Engineer, predictions: Predictions
) -> object:
    row, note, warnings = predictions.detect_anomaly(machine_id, snapshot, engineer)
    return _with_notes(
        AnomalyEventOut, AnomalyEventResponse, row, note=note, input_warnings=warnings
    )


@inference_router.post(
    "/predictions/rul",
    response_model=RulPredictionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Estimate an engine's remaining useful life in cycles",
)
def predict_rul(
    machine_id: int, request: RulRequest, engineer: Engineer, predictions: Predictions
) -> object:
    row, note = predictions.predict_rul(machine_id, request.cycles, engineer)
    return _with_notes(RulPredictionOut, RulPredictionResponse, row, note=note)


@inference_router.post(
    "/health-assessments",
    response_model=HealthAssessmentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Assess machine health; opens a maintenance ticket when risk is high",
)
def assess_health(
    machine_id: int,
    request: HealthAssessmentRequest,
    engineer: Engineer,
    predictions: Predictions,
) -> object:
    assessment, warnings, ticket = predictions.assess_health(machine_id, request, engineer)
    return _with_notes(
        HealthAssessmentOut,
        HealthAssessmentResponse,
        assessment,
        input_warnings=warnings,
        ticket=ticket,
    )


# --- history -----------------------------------------------------------------------


@history_router.get(
    "/failure", response_model=Page[FailurePredictionOut], summary="Failure prediction history"
)
def failure_history(
    _: CurrentUser,
    predictions: Predictions,
    paging: Paging,
    machine_id: int | None = None,
    risk_level: RiskLevel | None = None,
    is_failure_predicted: bool | None = None,
    created_from: UtcDatetime | None = None,
    created_to: UtcDatetime | None = None,
    sort: Annotated[str | None, Query(description=SORT_HELP)] = None,
) -> object:
    items, total = predictions.failure_history(
        paging,
        machine_id=machine_id,
        risk_level=risk_level,
        is_failure_predicted=is_failure_predicted,
        created_from=created_from,
        created_to=created_to,
        sort=sort,
    )
    return Page[FailurePredictionOut].build(list(items), total, paging)


@history_router.get(
    "/anomaly", response_model=Page[AnomalyEventOut], summary="Anomaly detection history"
)
def anomaly_history(
    _: CurrentUser,
    predictions: Predictions,
    paging: Paging,
    machine_id: int | None = None,
    is_anomaly: Annotated[bool | None, Query(description="true = only actual anomalies")] = None,
    created_from: UtcDatetime | None = None,
    created_to: UtcDatetime | None = None,
    sort: Annotated[str | None, Query(description=SORT_HELP)] = None,
) -> object:
    items, total = predictions.anomaly_history(
        paging,
        machine_id=machine_id,
        is_anomaly=is_anomaly,
        created_from=created_from,
        created_to=created_to,
        sort=sort,
    )
    return Page[AnomalyEventOut].build(list(items), total, paging)


@history_router.get("/rul", response_model=Page[RulPredictionOut], summary="RUL prediction history")
def rul_history(
    _: CurrentUser,
    predictions: Predictions,
    paging: Paging,
    machine_id: int | None = None,
    risk_level: RiskLevel | None = None,
    created_from: UtcDatetime | None = None,
    created_to: UtcDatetime | None = None,
    sort: Annotated[str | None, Query(description=SORT_HELP)] = None,
) -> object:
    items, total = predictions.rul_history(
        paging,
        machine_id=machine_id,
        risk_level=risk_level,
        created_from=created_from,
        created_to=created_to,
        sort=sort,
    )
    return Page[RulPredictionOut].build(list(items), total, paging)


@assessments_router.get(
    "/{assessment_id}", response_model=HealthAssessmentOut, summary="Get one health assessment"
)
def get_assessment(assessment_id: int, _: CurrentUser, predictions: Predictions) -> object:
    return predictions.get_assessment(assessment_id)


# --- models ------------------------------------------------------------------------


@models_router.get("", response_model=list[ModelVersionOut], summary="Registered model versions")
def list_models(
    _: CurrentUser,
    registry: Registry,
    task: Annotated[str | None, Query(description="For example ai4i or cmapss_fd001")] = None,
    active_only: bool = False,
) -> object:
    return registry.list(task=task, active_only=active_only)


@models_router.post(
    "/sync",
    response_model=ModelSyncOut,
    summary="Re-read the model registry after training (admin)",
)
def sync_models(_: Admin, registry: Registry) -> object:
    return registry.sync()


@models_router.get(
    "/{model_id}", response_model=ModelVersionDetail, summary="Model version with metrics"
)
def get_model(model_id: int, _: CurrentUser, registry: Registry) -> object:
    return registry.get(model_id)
