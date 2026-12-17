"""Prometheus metrics of the API process, served at ``GET /metrics``.

Two kinds:

* **Event metrics** (counters and histograms) are recorded where the work
  happens: every HTTP request (by route template, method and status), every
  stored reading, every model inference and every automation delivery
  attempt. They describe this process since it started; Prometheus turns
  them into rates.
* **State metrics** are read from PostgreSQL when Prometheus scrapes (the
  :class:`DatabaseCollector`): whether the database answers, the automation
  outbox backlog, open tickets, stored machine events and automation runs,
  the latest drift status per model and retraining outcomes. They are true
  across restarts and across processes because they come from the database.

Only quantities the system actually records are exported.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Mapping
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.registry import Collector
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger(__name__)

REGISTRY = CollectorRegistry(auto_describe=True)
API_PREFIX = "/api/v1"

HTTP_REQUESTS = Counter(
    "predmaint_http_requests_total",
    "HTTP requests handled, by route template, method and status code.",
    ["method", "route", "status"],
    registry=REGISTRY,
)
HTTP_LATENCY = Histogram(
    "predmaint_http_request_duration_seconds",
    "Time to answer an HTTP request, by route template and method.",
    ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
    registry=REGISTRY,
)
READINGS_STORED = Counter(
    "predmaint_readings_stored_total",
    "Sensor readings queued for storage, by machine profile and declared source.",
    ["profile", "source"],
    registry=REGISTRY,
)
INFERENCES = Counter(
    "predmaint_inferences_total",
    "Model inference calls, by kind and result (ok, invalid_input, model_unavailable).",
    ["kind", "result"],
    registry=REGISTRY,
)
INFERENCE_LATENCY = Histogram(
    "predmaint_inference_duration_seconds",
    "Time spent in the ML inference engine per call, by kind.",
    ["kind"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    registry=REGISTRY,
)
AUTOMATION_DELIVERIES = Counter(
    "predmaint_automation_deliveries_total",
    "Signed event deliveries to the workflow engine, by result (delivered, retry, dead).",
    ["result"],
    registry=REGISTRY,
)


def route_label(scope: Mapping[str, Any]) -> str:
    """The matched route template (``/api/v1/machines/{machine_id}``), never the raw path.

    Raw paths would create one time series per machine id; unmatched paths
    (404s from scanners) are grouped under one label.
    """
    route = scope.get("route")
    path = getattr(route, "path", None)
    if not path:
        return "unmatched"
    template = str(path)
    # Routers included with a prefix report their own (relative) template.
    request_path = str(scope.get("path", ""))
    if request_path.startswith(API_PREFIX + "/") and not template.startswith(API_PREFIX):
        template = API_PREFIX + template
    return template


def observe_request(scope: Mapping[str, Any], status_code: int, seconds: float) -> None:
    method = str(scope.get("method", "GET"))
    route = route_label(scope)
    HTTP_REQUESTS.labels(method, route, str(status_code)).inc()
    HTTP_LATENCY.labels(method, route).observe(seconds)


class DatabaseCollector(Collector):
    """State metrics queried from PostgreSQL at scrape time (bounded, indexed queries)."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._factory = session_factory

    def collect(self) -> Iterator[Any]:
        up = GaugeMetricFamily(
            "predmaint_database_up", "1 when PostgreSQL answered the scrape-time query."
        )
        latency = GaugeMetricFamily(
            "predmaint_database_query_seconds", "Duration of the scrape-time database queries."
        )
        started = time.perf_counter()
        try:
            with self._factory() as session:
                session.execute(text("SET LOCAL statement_timeout = 2000"))
                families = list(self._state(session))
        except Exception as exc:
            logger.warning("Metrics: database query failed: %s", exc)
            up.add_metric([], 0)
            yield up
            return
        up.add_metric([], 1)
        latency.add_metric([], time.perf_counter() - started)
        yield up
        yield latency
        yield from families

    @staticmethod
    def _rows(session: Session, sql: str) -> list[Any]:
        return list(session.execute(text(sql)))

    def _state(self, session: Session) -> Iterator[Any]:
        outbox = GaugeMetricFamily(
            "predmaint_automation_outbox", "Automation outbox rows by status.", labels=["status"]
        )
        for status, count in self._rows(
            session, "SELECT status, count(*) FROM automation_outbox GROUP BY status"
        ):
            outbox.add_metric([status], count)
        yield outbox

        runs = CounterMetricFamily(
            "predmaint_automation_runs",
            "Automation runs recorded by the workflows, by workflow and status.",
            labels=["workflow", "status"],
        )
        for workflow, status, count in self._rows(
            session, "SELECT workflow, status, count(*) FROM automation_runs GROUP BY 1, 2"
        ):
            runs.add_metric([workflow, status], count)
        yield runs

        tickets = GaugeMetricFamily(
            "predmaint_open_tickets",
            "Unresolved maintenance tickets by priority.",
            labels=["priority"],
        )
        for priority, count in self._rows(
            session,
            "SELECT priority, count(*) FROM maintenance_tickets "
            "WHERE status IN ('open', 'in_progress', 'on_hold') GROUP BY priority",
        ):
            tickets.add_metric([priority], count)
        yield tickets

        events = CounterMetricFamily(
            "predmaint_machine_events",
            "Machine events stored (risk changes, anomalies, limit crossings), by type.",
            labels=["type"],
        )
        for event_type, count in self._rows(
            session, "SELECT event_type, count(*) FROM machine_events GROUP BY event_type"
        ):
            events.add_metric([event_type], count)
        yield events

        health = GaugeMetricFamily(
            "predmaint_machines_by_risk",
            "Active machines by their latest overall risk level (none: never assessed).",
            labels=["risk"],
        )
        for risk, count in self._rows(
            session,
            "SELECT COALESCE(current_risk_level, 'none'), count(*) FROM machines "
            "WHERE is_active GROUP BY 1",
        ):
            health.add_metric([risk], count)
        yield health

        drift = GaugeMetricFamily(
            "predmaint_drift_status",
            "Latest fleet-wide drift check per model task (0 ok, 1 warning, 2 drift, "
            "-1 insufficient data).",
            labels=["scope"],
        )
        codes = {"ok": 0, "warning": 1, "drift": 2, "insufficient_data": -1}
        for scope, status in self._rows(
            session,
            "SELECT DISTINCT ON (scope) scope, status FROM drift_reports "
            "WHERE machine_filter IS NULL ORDER BY scope, created_at DESC",
        ):
            drift.add_metric([scope], codes.get(status, -1))
        yield drift

        retraining = CounterMetricFamily(
            "predmaint_retraining_runs",
            "Retraining runs by task, status and outcome.",
            labels=["task", "status", "outcome"],
        )
        for task, status, outcome, count in self._rows(
            session,
            "SELECT task, status, COALESCE(outcome, 'none'), count(*) FROM retraining_runs "
            "GROUP BY 1, 2, 3",
        ):
            retraining.add_metric([task, status, outcome], count)
        yield retraining


_installed: DatabaseCollector | None = None


def install_database_collector(session_factory: sessionmaker[Session]) -> None:
    """Register the collector for this app's database (replacing an earlier app's)."""
    global _installed
    if _installed is not None:
        REGISTRY.unregister(_installed)
    _installed = DatabaseCollector(session_factory)
    REGISTRY.register(_installed)


def render(registry: CollectorRegistry = REGISTRY) -> tuple[bytes, str]:
    return generate_latest(registry), CONTENT_TYPE_LATEST
