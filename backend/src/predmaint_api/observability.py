"""Structured logging, request ids, and rate limiting."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import defaultdict, deque
from contextvars import ContextVar
from datetime import UTC, datetime
from uuid import uuid4

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from predmaint_api.errors import RateLimitedError
from predmaint_api.metrics import observe_request

REQUEST_ID_HEADER = "X-Request-ID"
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

access_logger = logging.getLogger("predmaint_api.access")
error_logger = logging.getLogger("predmaint_api.errors")

_STANDARD_ATTRIBUTES = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """One JSON object per line: timestamp, level, logger, message, request id, extras."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = request_id_var.get()
        if request_id:
            payload["request_id"] = request_id
        payload.update(
            {
                key: value
                for key, value in record.__dict__.items()
                if key not in _STANDARD_ATTRIBUTES
            }
        )
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


_SECRET_PARAMETER = re.compile(
    r"(?i)\b(token|access_token|refresh_token|password|secret|api_key|key)=([^&\s\"']+)"
)
_BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}")


def redact(text: str) -> str:
    """Mask credentials that can appear in URLs or headers quoted in a log message.

    The dashboard's live feed authenticates with ``?token=`` (browsers cannot
    set headers on a WebSocket), and Uvicorn logs WebSocket requests with
    their query string, so without this every live connection would write a
    valid access token to the logs.
    """
    return _BEARER.sub(r"\1 [redacted]", _SECRET_PARAMETER.sub(r"\1=[redacted]", text))


class RedactSecretsFilter(logging.Filter):
    """Applies :func:`redact` to every record before any handler formats it."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        cleaned = redact(message)
        if cleaned != message:
            record.msg, record.args = cleaned, None
        return True


def configure_logging(level: str, *, json_output: bool) -> None:
    handler = logging.StreamHandler()
    handler.addFilter(RedactSecretsFilter())
    handler.setFormatter(
        JsonFormatter()
        if json_output
        else logging.Formatter("%(asctime)s %(levelname)-7s %(name)s %(message)s")
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    # The access middleware below logs every request with more context.
    logging.getLogger("uvicorn.access").disabled = True


class RequestContextMiddleware:
    """Assign a request id, expose it on the response, and log one line per request.

    Implemented as plain ASGI middleware (not ``BaseHTTPMiddleware``) so it adds
    no extra task per request and keeps context variables intact.
    """

    def __init__(self, app: ASGIApp, *, max_body_bytes: int | None = None) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {key.decode("latin-1").lower(): value for key, value in scope["headers"]}
        supplied = headers.get(REQUEST_ID_HEADER.lower(), b"").decode("latin-1").strip()
        # Accept a caller-provided id only if it is short and harmless to log.
        request_id = supplied if 0 < len(supplied) <= 64 and supplied.isprintable() else uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                nonlocal response_started
                response_started = True
                status_code = message["status"]
                message.setdefault("headers", []).append(
                    (REQUEST_ID_HEADER.lower().encode(), request_id.encode())
                )
            await send(message)

        try:
            declared = headers.get("content-length", b"").decode("latin-1")
            if self.max_body_bytes and declared.isdigit() and int(declared) > self.max_body_bytes:
                # Refused before the body is read, so an oversized upload costs
                # the server nothing.
                too_large = {
                    "error": {
                        "code": "payload_too_large",
                        "message": f"Request bodies are limited to {self.max_body_bytes} bytes.",
                        "details": None,
                        "request_id": request_id,
                    }
                }
                await JSONResponse(too_large, status_code=413)(scope, receive, send_with_request_id)
                return
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            # Handled here rather than by Starlette's outermost error middleware,
            # which would answer without the request id header: the id is what
            # lets someone match this response to the traceback in the logs.
            error_logger.exception("Unhandled error on %s %s", scope["method"], scope["path"])
            if response_started:
                raise  # too late to send a clean error; let the server close the connection
            body = {
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected error occurred.",
                    "details": None,
                    "request_id": request_id,
                }
            }
            await JSONResponse(body, status_code=500)(scope, receive, send_with_request_id)
        finally:
            elapsed = time.perf_counter() - started
            observe_request(scope, status_code, elapsed)
            client = scope.get("client")
            access_logger.info(
                "%s %s -> %d",
                scope["method"],
                scope["path"],
                status_code,
                extra={
                    "method": scope["method"],
                    "path": scope["path"],
                    "status_code": status_code,
                    "duration_ms": round(elapsed * 1000, 2),
                    "client_ip": client[0] if client else None,
                },
            )
            request_id_var.reset(token)


class RateLimiter:
    """Sliding-window request limiter held in process memory.

    Good for a single API process. With several workers or hosts each keeps its
    own counters, so the effective limit multiplies; a shared store (Redis)
    would be needed for a strict global limit.
    """

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, *, limit: int, window_seconds: float = 60.0) -> None:
        """Record a hit for ``key``.

        Raises:
            RateLimitedError: More than ``limit`` hits in the last ``window_seconds``.
        """
        if not self.enabled:
            return
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= window_seconds:
                hits.popleft()
            if len(hits) >= limit:
                retry_after = max(1, int(window_seconds - (now - hits[0])) + 1)
                raise RateLimitedError(
                    "Too many requests. Please retry later.", retry_after_seconds=retry_after
                )
            hits.append(now)
            if len(self._hits) > 10_000:  # bound memory under many distinct keys
                for stale in [
                    k for k, v in self._hits.items() if not v or now - v[-1] >= window_seconds
                ]:
                    del self._hits[stale]

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
