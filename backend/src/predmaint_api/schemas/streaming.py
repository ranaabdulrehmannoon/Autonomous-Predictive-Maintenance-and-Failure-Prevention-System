"""Messages of the real-time ingestion and event WebSockets."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Literal

from pydantic import Field, model_validator

from predmaint_api.db.enums import EventType, NotificationSeverity, ReadingSource
from predmaint_api.schemas.common import ApiModel, InputModel, UtcDatetime
from predmaint_api.schemas.predictions import EngineCycle, SnapshotReading
from predmaint_api.schemas.resources import MachineBrief

MAX_CONTEXT_CHARS = 8_000


class ReadingMessage(InputModel):
    """One sensor reading sent over the ingestion WebSocket.

    Identify the machine by ``machine`` (asset tag) or ``machine_id``, and send
    either a ``snapshot`` (machining equipment) or a ``cycle`` (engines).
    ``source`` is required: every streamed reading must say whether it is a
    real measurement, simulated, or replayed from a dataset.
    """

    type: Literal["reading"] = "reading"
    machine: str | None = Field(default=None, min_length=1, max_length=64)
    machine_id: int | None = Field(default=None, ge=1)
    seq: int | None = Field(default=None, ge=0, description="Sender's sequence number")
    stream_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Identifies one sender run; with seq it lets resends be recognised",
    )
    source: ReadingSource
    recorded_at: UtcDatetime | None = None
    snapshot: SnapshotReading | None = None
    cycle: EngineCycle | None = None
    context: dict[str, Any] | None = Field(
        default=None, description="Provenance details stored with the reading (not model input)"
    )

    @model_validator(mode="after")
    def _consistent(self) -> ReadingMessage:
        if (self.machine is None) == (self.machine_id is None):
            raise ValueError("identify the machine with exactly one of 'machine' or 'machine_id'")
        if (self.snapshot is None) == (self.cycle is None):
            raise ValueError("send exactly one of 'snapshot' or 'cycle'")
        if self.context is not None and len(json.dumps(self.context)) > MAX_CONTEXT_CHARS:
            raise ValueError(f"context is limited to {MAX_CONTEXT_CHARS} characters of JSON")
        return self


class EventOut(ApiModel):
    id: int
    machine: MachineBrief
    event_type: EventType
    severity: NotificationSeverity
    title: str
    message: str
    payload: dict[str, Any]
    health_assessment_id: int | None
    sensor_reading_id: int | None
    created_at: datetime


class StreamStatusOut(ApiModel):
    """Live counters of this API process, and the policy it applies to streams."""

    ingest_connections: int
    event_subscribers: int
    messages_received: int
    readings_stored: int
    duplicates_ignored: int
    messages_rejected: int
    inference_runs: int
    events_published: int
    events_dropped_for_slow_subscribers: int
    inference_policy: dict[str, Any]
    sensor_limits: list[dict[str, Any]]
