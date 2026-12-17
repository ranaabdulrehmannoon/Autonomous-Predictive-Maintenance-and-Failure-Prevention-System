"""Real-time endpoints: WebSocket ingestion, WebSocket event feed, event history.

Protocol of ``/ws/ingest`` (JSON text frames)
----------------------------------------------
client -> server
    ``{"type": "reading", "machine": "CNC-001", "seq": 1, "source": "simulated",
       "snapshot": {...}}``         one reading (see ``ReadingMessage``)
    ``{"type": "ping"}``            keep-alive
server -> client
    ``{"type": "ready", ...}``      sent once after authentication
    ``{"type": "ack", "seq": 1, "reading_id": 10, "inference": ..., "events": [...]}``
    ``{"type": "error", "seq": 1, "code": "validation_error", "message": ...}``
    ``{"type": "pong"}``

A bad message gets an ``error`` reply and the connection stays open; only
repeated errors, or a failed login, close it. Messages are answered in order,
which also gives back-pressure: a sender cannot outrun the server.

The handlers are ``async`` and only do I/O on the event loop. Database work
and model inference are blocking, so each message is processed in the thread
pool; the loop stays free to serve other connections meanwhile.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from predmaint_api.api.deps import CurrentUser, DbSession, Engineer, Paging, Settings
from predmaint_api.db.enums import EventType, NotificationSeverity, UserRole
from predmaint_api.db.models import User
from predmaint_api.errors import AppError, AuthenticationError, PermissionDeniedError
from predmaint_api.schemas.common import Page, UtcDatetime
from predmaint_api.schemas.streaming import EventOut, ReadingMessage, StreamStatusOut
from predmaint_api.security import decode_access_token
from predmaint_api.services.base import RequestContext, require_role
from predmaint_api.services.events import EventHub, EventService
from predmaint_api.services.streaming import StreamIngestionService

logger = logging.getLogger(__name__)

ws_router = APIRouter(prefix="/ws", tags=["Streaming"])
router = APIRouter(tags=["Streaming"])

CLOSE_UNAUTHENTICATED = 4401
CLOSE_FORBIDDEN = 4403
CLOSE_TOO_MANY_ERRORS = 1008
MAX_REPLAY = 200


@dataclass
class StreamStats:
    """Counters of this process. Updated on the event loop only, so no locking."""

    ingest_connections: int = 0
    event_subscribers: int = 0
    messages_received: int = 0
    readings_stored: int = 0
    duplicates_ignored: int = 0
    messages_rejected: int = 0
    inference_runs: int = 0

    def reset(self) -> None:
        """Reset all in-memory counters (used between isolated tests)."""
        self.ingest_connections = 0
        self.event_subscribers = 0
        self.messages_received = 0
        self.readings_stored = 0
        self.duplicates_ignored = 0
        self.messages_rejected = 0
        self.inference_runs = 0


def _error(code: str, message: str, *, seq: Any = None, details: Any = None) -> dict[str, Any]:
    return {"type": "error", "seq": seq, "code": code, "message": message, "details": details}


def _token(websocket: WebSocket) -> str | None:
    """Bearer token from the ``Authorization`` header, or the ``token`` query
    parameter (browsers cannot set headers on a WebSocket)."""
    header = websocket.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return websocket.query_params.get("token")


def _authenticate(app_state: Any, token: str | None, minimum: UserRole) -> int:
    """Validate the token and role; return the user id. Blocking: run in a thread."""
    if not token:
        raise AuthenticationError("Authentication is required.")
    payload = decode_access_token(token, app_state.settings)
    with app_state.session_factory() as session:
        user = session.get(User, payload.user_id)
        if user is None or not user.is_active:
            raise AuthenticationError("The account is inactive or no longer exists.")
        require_role(user, minimum)
        return int(user.id)


async def _accept_authenticated(websocket: WebSocket, minimum: UserRole) -> int | None:
    """Accept the socket, then authenticate. On failure explain and close.

    The socket is accepted first so the client receives a readable error and a
    specific close code rather than a bare handshake rejection.
    """
    await websocket.accept()
    try:
        return await run_in_threadpool(
            _authenticate, websocket.app.state, _token(websocket), minimum
        )
    except (AuthenticationError, PermissionDeniedError) as exc:
        code = CLOSE_FORBIDDEN if isinstance(exc, PermissionDeniedError) else CLOSE_UNAUTHENTICATED
        with contextlib.suppress(Exception):
            await websocket.send_json(_error(exc.code, exc.message))
            await websocket.close(code=code, reason=exc.code)
        return None


def _process(
    app_state: Any, user_id: int, message: ReadingMessage, context: RequestContext
) -> dict[str, Any]:
    """Process one reading in its own database session. Blocking: run in a thread."""
    with app_state.session_factory() as session:
        try:
            actor = session.get(User, user_id)
            if actor is None or not actor.is_active:
                # Deactivated while connected: stop accepting data from them.
                raise AuthenticationError("The account is inactive or no longer exists.")
            require_role(actor, UserRole.ENGINEER)
            service = StreamIngestionService(
                session, app_state.settings, app_state.gateway, context
            )
            return service.process(message, actor).ack(message.seq)
        except AppError as exc:
            session.rollback()
            return _error(exc.code, exc.message, seq=message.seq, details=exc.details)
        except Exception:
            session.rollback()
            logger.exception("Unexpected error while processing a stream message")
            return _error("internal_error", "An unexpected error occurred.", seq=message.seq)


async def _handle(
    websocket: WebSocket, user_id: int, text: str | None, stats: StreamStats
) -> dict[str, Any]:
    """Turn one incoming frame into one reply. Never raises for bad input."""
    settings = websocket.app.state.settings
    if text is None:
        return _error("unsupported_frame", "Send JSON text frames, not binary frames.")
    if len(text) > settings.max_request_bytes:
        return _error(
            "payload_too_large", f"Messages are limited to {settings.max_request_bytes} bytes."
        )
    try:
        data = json.loads(text)
    except ValueError:
        return _error("invalid_json", "The message is not valid JSON.")
    if not isinstance(data, dict):
        return _error("invalid_message", "The message must be a JSON object.")
    kind, seq = data.get("type"), data.get("seq")
    if kind == "ping":
        return {"type": "pong"}
    if kind != "reading":
        return _error(
            "unknown_type", f"Unknown message type {kind!r}; expected 'reading' or 'ping'.", seq=seq
        )
    try:
        message = ReadingMessage.model_validate(data)
    except ValidationError as exc:
        details = [
            {
                "field": ".".join(str(part) for part in e["loc"]),
                "message": e["msg"],
                "type": e["type"],
            }
            for e in exc.errors(include_url=False, include_context=False, include_input=False)
        ]
        return _error("validation_error", "The reading is invalid.", seq=seq, details=details)
    context = RequestContext(
        request_id=websocket.scope.get("state", {}).get("request_id"),
        ip_address=websocket.client.host if websocket.client else None,
    )
    reply = await run_in_threadpool(_process, websocket.app.state, user_id, message, context)
    if reply["type"] == "ack":
        if reply["duplicate"]:
            stats.duplicates_ignored += 1
        else:
            stats.readings_stored += 1
        if reply["inference"] is not None:
            stats.inference_runs += 1
    return reply


@ws_router.websocket("/ingest")
async def ingest(websocket: WebSocket) -> None:
    """Receive sensor readings (engineer role)."""
    user_id = await _accept_authenticated(websocket, UserRole.ENGINEER)
    if user_id is None:
        return
    state = websocket.app.state
    stats: StreamStats = state.stream_stats
    stats.ingest_connections += 1
    consecutive_errors = 0
    try:
        await websocket.send_json(
            {"type": "ready", "inference_policy": state.settings.inference_policy.model_dump()}
        )
        while True:
            frame = await websocket.receive()
            if frame["type"] == "websocket.disconnect":
                break
            stats.messages_received += 1
            reply = await _handle(websocket, user_id, frame.get("text"), stats)
            await websocket.send_json(reply)
            if reply["type"] != "error":
                consecutive_errors = 0
                continue
            stats.messages_rejected += 1
            consecutive_errors += 1
            if reply["code"] == "not_authenticated":
                await websocket.close(code=CLOSE_UNAUTHENTICATED, reason="not_authenticated")
                break
            if consecutive_errors >= state.settings.stream_max_consecutive_errors:
                await websocket.close(code=CLOSE_TOO_MANY_ERRORS, reason="too_many_errors")
                break
    except (WebSocketDisconnect, RuntimeError):
        # The client went away mid-send. Everything acknowledged is committed;
        # an unacknowledged reading is resent by the client and deduplicated.
        logger.info("Ingestion client disconnected")
    finally:
        stats.ingest_connections -= 1


@ws_router.websocket("/events")
async def events(websocket: WebSocket) -> None:
    """Live feed of machine events (viewer role).

    Query parameters: ``machine_id`` (repeatable) limits the feed to some
    machines; ``replay=N`` first sends the N most recent events this process
    published, which covers a short reconnection gap; ``readings=true`` also
    streams every stored sensor reading (``{"type": "reading", ...}``) for live
    charts.
    """
    user_id = await _accept_authenticated(websocket, UserRole.VIEWER)
    if user_id is None:
        return
    state = websocket.app.state
    hub: EventHub = state.event_hub
    stats: StreamStats = state.stream_stats
    try:
        machine_ids = [int(value) for value in websocket.query_params.getlist("machine_id")]
        replay = min(int(websocket.query_params.get("replay", 0)), MAX_REPLAY)
        readings = websocket.query_params.get("readings", "false").lower() in ("1", "true")
    except ValueError:
        await websocket.send_json(
            _error("validation_error", "machine_id and replay must be integers.")
        )
        await websocket.close(code=CLOSE_TOO_MANY_ERRORS, reason="validation_error")
        return

    queue = hub.subscribe(machine_ids or None, readings=readings)
    stats.event_subscribers += 1

    async def send_events() -> None:
        while True:
            await websocket.send_json(await queue.get())

    async def watch_client() -> None:
        # Reading is the only way to notice that the client has gone.
        while True:
            frame = await websocket.receive()
            if frame["type"] == "websocket.disconnect":
                return
            if frame.get("text") and '"ping"' in frame["text"]:
                await websocket.send_json({"type": "pong"})

    tasks: list[asyncio.Task[None]] = []
    try:
        await websocket.send_json(
            {"type": "ready", "machine_ids": machine_ids or None, "readings": readings}
        )
        if replay > 0:
            wanted = set(machine_ids)
            recent = [e for e in list(hub.recent) if not wanted or e.get("machine_id") in wanted]
            for payload in recent[-replay:]:
                await websocket.send_json({**payload, "replayed": True})
        tasks = [asyncio.create_task(send_events()), asyncio.create_task(watch_client())]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                await task
        hub.unsubscribe(queue)
        stats.event_subscribers -= 1


@router.get("/events", response_model=Page[EventOut], summary="Machine events, newest first")
def list_events(
    _: CurrentUser,
    db: DbSession,
    paging: Paging,
    machine_id: int | None = None,
    event_type: EventType | None = None,
    severity: NotificationSeverity | None = None,
    created_from: UtcDatetime | None = None,
    created_to: UtcDatetime | None = None,
    sort: Annotated[str | None, Query(description="created_at or -created_at")] = None,
) -> object:
    items, total = EventService(db).search(
        paging,
        machine_id=machine_id,
        event_type=event_type,
        severity=severity,
        created_from=created_from,
        created_to=created_to,
        sort=sort,
    )
    return Page[EventOut].build(list(items), total, paging)


@router.get(
    "/stream/status",
    response_model=StreamStatusOut,
    summary="Live streaming counters and the active inference policy",
)
def stream_status(_: Engineer, request: Request, settings: Settings) -> object:
    stats: StreamStats = request.app.state.stream_stats
    hub: EventHub = request.app.state.event_hub
    return StreamStatusOut(
        ingest_connections=stats.ingest_connections,
        event_subscribers=stats.event_subscribers,
        messages_received=stats.messages_received,
        readings_stored=stats.readings_stored,
        duplicates_ignored=stats.duplicates_ignored,
        messages_rejected=stats.messages_rejected,
        inference_runs=stats.inference_runs,
        events_published=hub.published,
        events_dropped_for_slow_subscribers=hub.dropped,
        inference_policy=settings.inference_policy.model_dump(),
        sensor_limits=[limit.model_dump() for limit in settings.sensor_limits],
    )
