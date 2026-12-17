"""MLOps endpoints: model lifecycle, MLflow experiments, drift, performance, retraining.

Authorisation:
- ``viewer`` can inspect the overview, lifecycle state, evaluations, MLflow
  experiment history, drift reports, ground-truth outcomes, live performance,
  and retraining history.
- ``engineer`` can run candidate evaluations, trigger drift checks, and record
  ground-truth prediction outcomes.
- ``admin`` can promote a verified candidate to production, roll back to a
  prior production version, capture production baselines for auxiliary channels,
  and request or execute retraining runs.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, status

from predmaint_api.api.deps import (
    Admin,
    CurrentUser,
    Engineer,
    Mlops,
    MlopsRunnerDep,
    Paging,
)
from predmaint_api.schemas.common import Page
from predmaint_api.schemas.mlops import (
    BaselineIn,
    BaselineOut,
    DriftCheckIn,
    DriftReportBrief,
    DriftReportOut,
    EvaluateIn,
    EvaluationOut,
    ExperimentRunOut,
    LifecycleChangeOut,
    MlflowStatusOut,
    MlopsOverviewOut,
    OutcomeIn,
    OutcomeOut,
    PerformanceOut,
    PromoteIn,
    RetrainingIn,
    RetrainingRunOut,
    RollbackIn,
    TaskLifecycleOut,
)

router = APIRouter(prefix="/mlops", tags=["MLOps"])


# --- overview and MLflow -------------------------------------------------------------


@router.get(
    "/overview",
    response_model=MlopsOverviewOut,
    summary="Summary of all model tasks, lifecycle state, drift, MLflow, and retraining",
)
def overview(_: CurrentUser, mlops: Mlops) -> object:
    return mlops.overview()


@router.get(
    "/mlflow",
    response_model=MlflowStatusOut,
    summary="Whether the self-hosted MLflow server is configured and reachable",
)
def mlflow_status(_: CurrentUser, mlops: Mlops) -> object:
    return mlops.mlflow_status()


@router.get(
    "/experiments",
    response_model=list[ExperimentRunOut],
    summary="Recent experiment runs from the MLflow tracking server",
)
def experiments(
    _: CurrentUser,
    mlops: Mlops,
    task: Annotated[str | None, Query(description="Filter by model task")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> object:
    return mlops.experiments(task=task, limit=limit)


# --- model lifecycle -----------------------------------------------------------------


@router.get(
    "/tasks/{task}/lifecycle",
    response_model=TaskLifecycleOut,
    summary="Production version, candidates, rollback target, and history for a task",
)
def task_lifecycle(task: str, _: CurrentUser, mlops: Mlops) -> object:
    return mlops.task_lifecycle(task)


@router.get(
    "/tasks/{task}/evaluations/{evaluation_id}",
    response_model=EvaluationOut,
    summary="Full acceptance evaluation report of a candidate model",
)
def get_evaluation(task: str, evaluation_id: str, _: CurrentUser, mlops: Mlops) -> object:
    return mlops.evaluation(task, evaluation_id)


@router.post(
    "/tasks/{task}/evaluate",
    response_model=EvaluationOut,
    summary="Evaluate a candidate model against the current production model",
)
def evaluate_candidate(task: str, body: EvaluateIn, engineer: Engineer, mlops: Mlops) -> object:
    return mlops.evaluate(task, body.version, engineer)


@router.post(
    "/tasks/{task}/promote",
    response_model=LifecycleChangeOut,
    summary="Promote a candidate that passed its acceptance evaluation to production (admin)",
)
def promote_model(task: str, body: PromoteIn, admin: Admin, mlops: Mlops) -> object:
    return mlops.promote(
        task,
        body.version,
        reason=body.reason,
        evaluation_id=body.evaluation_id,
        actor=admin,
    )


@router.post(
    "/tasks/{task}/rollback",
    response_model=LifecycleChangeOut,
    summary="Roll back production to an earlier verified production version (admin)",
)
def rollback_model(task: str, body: RollbackIn, admin: Admin, mlops: Mlops) -> object:
    return mlops.rollback(task, to=body.to, reason=body.reason, actor=admin)


# --- data drift ----------------------------------------------------------------------


@router.get(
    "/drift",
    response_model=Page[DriftReportBrief],
    summary="Paginated history of data drift reports",
)
def drift_history(
    _: CurrentUser,
    mlops: Mlops,
    paging: Paging,
    scope: Annotated[str | None, Query(description="Filter by model task")] = None,
) -> object:
    items, total = mlops.drift_history(scope, paging)
    return Page[DriftReportBrief].build([mlops.brief(item) for item in items], total, paging)


@router.get(
    "/drift/latest",
    response_model=list[DriftReportBrief],
    summary="Latest fleet-wide drift report per model task",
)
def latest_drift(_: CurrentUser, mlops: Mlops) -> object:
    return [mlops.brief(item) for item in mlops.latest_drift_reports()]


@router.get(
    "/drift/{report_id}",
    response_model=DriftReportOut,
    summary="One drift report with per-feature PSI, KS, and mean-shift statistics",
)
def get_drift_report(report_id: int, _: CurrentUser, mlops: Mlops) -> object:
    return mlops.detail(mlops.drift_report(report_id))


@router.post(
    "/drift/check",
    response_model=list[DriftReportOut],
    status_code=status.HTTP_201_CREATED,
    summary="Compare recent sensor readings against training reference distributions",
)
def check_drift(body: DriftCheckIn, engineer: Engineer, mlops: Mlops) -> object:
    reports = mlops.check_drift(
        scope=body.scope,
        machine_ids=body.machine_ids,
        window_hours=body.window_hours,
        triggered_by=f"user:{engineer.id}",
    )
    return [mlops.detail(report) for report in reports]


@router.post(
    "/drift/baseline",
    response_model=BaselineOut,
    status_code=status.HTTP_201_CREATED,
    summary="Capture a production baseline for auxiliary channels (vibration, pressure)",
)
def capture_baseline(body: BaselineIn, admin: Admin, mlops: Mlops) -> object:
    baseline = mlops.capture_baseline(
        actor=admin,
        window_hours=body.window_hours,
        machine_ids=body.machine_ids,
    )
    return {
        "id": baseline.id,
        "created_at": baseline.created_at,
        "scope": baseline.scope,
        "window_start": baseline.window_start,
        "window_end": baseline.window_end,
        "samples": baseline.samples,
        "channels": sorted((baseline.reference.get("features") or {}).keys()),
    }


# --- ground-truth outcomes and model performance -------------------------------------


@router.get(
    "/performance",
    response_model=PerformanceOut,
    summary="Live model performance measured strictly on ground-truth outcomes",
)
def performance(
    _: CurrentUser,
    mlops: Mlops,
    window_days: Annotated[float | None, Query(gt=0, le=3650)] = None,
) -> object:
    return mlops.performance(window_days)


@router.get(
    "/outcomes",
    response_model=Page[OutcomeOut],
    summary="Recorded ground-truth outcomes for failure predictions",
)
def list_outcomes(
    _: CurrentUser,
    mlops: Mlops,
    paging: Paging,
    machine_id: Annotated[int | None, Query(gt=0)] = None,
) -> object:
    items, total = mlops.list_outcomes(paging, machine_id)
    return Page[OutcomeOut].build([mlops.outcome_view(item) for item in items], total, paging)


@router.post(
    "/outcomes",
    response_model=OutcomeOut,
    status_code=status.HTTP_201_CREATED,
    summary="Record the observed ground-truth outcome of a failure prediction",
)
def record_outcome(body: OutcomeIn, engineer: Engineer, mlops: Mlops) -> object:
    outcome = mlops.record_outcome(
        failure_prediction_id=body.failure_prediction_id,
        failure_occurred=body.failure_occurred,
        failure_mode=body.failure_mode,
        observed_at=body.observed_at,
        notes=body.notes,
        actor=engineer,
    )
    return mlops.outcome_view(outcome)


# --- retraining pipeline -------------------------------------------------------------


@router.get(
    "/retraining",
    response_model=Page[RetrainingRunOut],
    summary="Paginated history of model retraining runs",
)
def list_retraining(
    _: CurrentUser,
    mlops: Mlops,
    paging: Paging,
    task: Annotated[str | None, Query(description="Filter by model task")] = None,
) -> object:
    items, total = mlops.list_retraining(paging, task)
    return Page[RetrainingRunOut].build(list(items), total, paging)


@router.get(
    "/retraining/{run_id}",
    response_model=RetrainingRunOut,
    summary="Details, validation report, evaluation checks, and logs of a retraining run",
)
def get_retraining(run_id: int, _: CurrentUser, mlops: Mlops) -> object:
    return mlops.retraining_run(run_id)


@router.post(
    "/retraining",
    response_model=RetrainingRunOut,
    status_code=status.HTTP_201_CREATED,
    summary="Queue (or immediately run) a candidate retraining and acceptance evaluation (admin)",
)
def request_retraining(
    body: RetrainingIn, admin: Admin, mlops: Mlops, runner: MlopsRunnerDep
) -> object:
    run = mlops.request_retraining(
        task=body.task,
        reason=body.reason,
        include_labels=body.include_labels,
        overrides=body.overrides,
        actor=admin,
    )
    if body.run_now:
        return mlops.execute_retraining(run.id)
    runner.wake()
    return run


@router.post(
    "/retraining/{run_id}/run",
    response_model=RetrainingRunOut,
    summary="Execute a queued retraining run synchronously (admin)",
)
def execute_retraining(run_id: int, _: Admin, mlops: Mlops) -> object:
    return mlops.execute_retraining(run_id)
