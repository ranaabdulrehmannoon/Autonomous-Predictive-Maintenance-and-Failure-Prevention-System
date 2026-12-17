"""Application factory.

Run with::

    uv run predmaint-api serve
    # or: uvicorn predmaint_api.main:create_app --factory
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from predmaint_api import __version__
from predmaint_api.api.deps import API_PREFIX
from predmaint_api.api.routes import (
    auth,
    automation,
    insights,
    machines,
    maintenance,
    mlops,
    predictions,
    streaming,
    system,
)
from predmaint_api.config import ApiSettings, get_api_settings
from predmaint_api.db.session import build_engine, build_session_factory
from predmaint_api.errors import install_error_handlers
from predmaint_api.metrics import install_database_collector
from predmaint_api.metrics import render as render_metrics
from predmaint_api.ml.gateway import InferenceGateway
from predmaint_api.observability import (
    REQUEST_ID_HEADER,
    RateLimiter,
    RequestContextMiddleware,
    configure_logging,
)
from predmaint_api.schemas.common import ErrorResponse
from predmaint_api.services.automation import (
    OutboxDispatcher,
    attach_automation_outbox,
    run_dispatcher,
)
from predmaint_api.services.base import RequestContext
from predmaint_api.services.events import EventHub, attach_event_publishing
from predmaint_api.services.machines import MachineService
from predmaint_api.services.mlops import MlopsRunner, run_mlops_monitor
from predmaint_api.services.predictions import ModelRegistryService

logger = logging.getLogger(__name__)

DESCRIPTION = """
REST API of the Predictive Maintenance system.

**Authentication.** Call `POST /api/v1/auth/login` with your email (as `username`) and
password to get a bearer token, or use the **Authorize** button here.

**Roles.** `viewer` can read; `engineer` can also run predictions and manage machines and
tickets; `admin` can also manage users, deactivate machines and read the audit log.

**What the models are.** Failure probability and anomaly scores come from models trained on
the synthetic AI4I 2020 dataset; remaining useful life comes from models trained on the
simulated NASA C-MAPSS dataset. Predictions are model outputs, not measurements.

**Errors** always have the shape `{"error": {"code", "message", "details", "request_id"}}`.
"""

ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    401: {"model": ErrorResponse, "description": "Missing or invalid access token"},
    403: {"model": ErrorResponse, "description": "The role does not allow this action"},
    404: {"model": ErrorResponse, "description": "The resource does not exist"},
    409: {"model": ErrorResponse, "description": "Conflicts with the current state"},
    422: {"model": ErrorResponse, "description": "The request is invalid"},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
}


def bootstrap(session_factory: sessionmaker[Session], gateway: InferenceGateway) -> None:
    """Idempotent start-up data: default machine types and the model registry mirror."""
    with session_factory() as session:
        created = MachineService(session, RequestContext()).ensure_default_types()
        synced = ModelRegistryService(session, gateway).sync()
    logger.info(
        "Bootstrap complete",
        extra={
            "machine_types_created": created,
            "models_registered": synced.registered,
            "active_models": synced.active,
        },
    )
    for problem in synced.problems:
        logger.error("Model artifact problem: %s", problem)


def create_app(
    settings: ApiSettings | None = None,
    *,
    engine: Engine | None = None,
    gateway: InferenceGateway | None = None,
    run_bootstrap: bool = True,
) -> FastAPI:
    """Build the application.

    Args:
        settings: Configuration; loaded from the environment when omitted.
        engine: Database engine to use instead of creating one (tests).
        gateway: ML gateway to use instead of the default.
        run_bootstrap: Create default machine types and sync models at start-up.
    """
    settings = settings or get_api_settings()
    configure_logging(settings.log_level, json_output=settings.log_json)
    owns_engine = engine is None
    engine = engine or build_engine(settings)
    session_factory = build_session_factory(engine)
    event_hub = EventHub(queue_size=settings.stream_subscriber_queue_size)
    attach_event_publishing(session_factory, event_hub)
    dispatcher = OutboxDispatcher(session_factory, settings)
    attach_automation_outbox(session_factory, settings, on_committed=dispatcher.wake)
    gateway = gateway or InferenceGateway()
    mlops_runner = MlopsRunner(session_factory, settings, gateway)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if run_bootstrap:
            bootstrap(session_factory, gateway)
        if settings.warm_models_on_startup:
            gateway.warm()
        # Events are created in worker threads and delivered on this loop.
        event_hub.bind(asyncio.get_running_loop())
        stop = asyncio.Event()
        delivery: asyncio.Task[None] | None = None
        if settings.automation_delivery_configured and settings.automation_dispatch_in_process:
            delivery = asyncio.create_task(
                run_dispatcher(dispatcher, settings.automation_dispatch_interval_seconds, stop)
            )
            logger.info(
                "Automation delivery started", extra={"url": settings.automation_webhook_url}
            )
        elif settings.automation_enabled and not settings.automation_delivery_configured:
            logger.warning(
                "Automation is enabled but delivery is not configured: events are queued "
                "in the outbox until PDM_API_AUTOMATION_WEBHOOK_URL and "
                "AUTOMATION_WEBHOOK_SECRET are set."
            )
        mlops_task: asyncio.Task[None] | None = None
        if settings.mlops_monitor_enabled:
            mlops_task = asyncio.create_task(
                run_mlops_monitor(
                    mlops_runner,
                    drift_enabled=True,
                    interval_seconds=settings.mlops_drift_interval_minutes * 60.0,
                    stop=stop,
                )
            )
            logger.info(
                "MLOps drift & retraining monitor started",
                extra={"interval_minutes": settings.mlops_drift_interval_minutes},
            )
        yield
        stop.set()
        if delivery is not None:
            await delivery
        if mlops_task is not None:
            await mlops_task
        dispatcher.close()
        event_hub.bind(None)
        if owns_engine:
            engine.dispose()

    app = FastAPI(
        title="Predictive Maintenance API",
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        responses=ERROR_RESPONSES,
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.gateway = gateway
    app.state.rate_limiter = RateLimiter(enabled=settings.rate_limit_enabled)
    app.state.event_hub = event_hub
    app.state.stream_stats = streaming.StreamStats()
    app.state.automation_dispatcher = dispatcher
    app.state.mlops_runner = mlops_runner

    # Added last so it is outermost: every response, including CORS preflight
    # and errors, gets a request id and an access-log line.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,  # bearer tokens in headers; no cookies
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER, "Retry-After"],
        max_age=600,
    )
    app.add_middleware(RequestContextMiddleware, max_body_bytes=settings.max_request_bytes)
    install_error_handlers(app)

    if settings.metrics_enabled:
        install_database_collector(session_factory)

        @app.get("/metrics", include_in_schema=False)
        def prometheus_metrics() -> Response:
            body, content_type = render_metrics()
            return Response(body, media_type=content_type)

    for router in (
        system.health_router,
        auth.auth_router,
        auth.users_router,
        machines.types_router,
        machines.router,
        predictions.inference_router,
        predictions.history_router,
        predictions.assessments_router,
        predictions.models_router,
        maintenance.tickets_router,
        maintenance.schedules_router,
        system.notifications_router,
        system.audit_router,
        streaming.router,
        insights.router,
        automation.engine_router,
        automation.router,
        mlops.router,
        streaming.ws_router,
    ):
        app.include_router(router, prefix=API_PREFIX)
    return app
