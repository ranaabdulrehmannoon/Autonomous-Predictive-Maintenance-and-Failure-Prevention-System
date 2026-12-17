# Testing and measurements

## Test suites

| Suite | Location | Tests | Needs | What it covers |
|---|---|---|---|---|
| ML | `tests/ml` | 276 | nothing (generated data); a few use the real datasets when present | download and checksum verification, extraction safety, validators, data quality, features, splits, model training and evaluation, registry integrity and the checksum cache, inference input validation, simulation, MLOps lifecycle, acceptance gate, drift statistics on controlled distributions, labelled snapshots, retraining (accept / reject / unchanged), reproducibility, MLflow tracking (local store) |
| Backend | `tests/backend` | 257 | PostgreSQL (a throw-away test database is created) | authentication and roles, rate limits, input validation, machines, predictions with the real models, maintenance workflow, concurrency, WebSocket ingestion and event feed, insights, automation API (outbox, signatures, idempotency, planner), MLOps API, Prometheus metrics, log redaction, API contract (every route, auth requirement and error shape), database schema and migrations (up/down round trip, drift check against the models) |
| Integration | `tests/integration` | 84 | Docker CLI; real datasets for some | repository hygiene (no secrets or data committed, `.env.example` documents every variable and its JSON settings parse), compose model (start-up order, health checks, internal-only services, memory limits, non-root images, volumes, service-name networking), PostgreSQL connectivity, real-dataset checks |
| Automation (live) | `tests/automation` | 17 | running API + n8n + mock sink; `--automation-live` | every risk level against n8n, duplicate and redelivery handling, forged/stale webhooks, notification retries, permanent errors, scheduling, reminders, report accuracy, error workflow, persistence across n8n restarts |
| Frontend unit | `frontend/src/**/*.test.*` | 34 | Node | API client and errors, formatting, live-update store, components |
| Frontend end-to-end | `frontend/e2e` | 30 | running API and dashboard, Microsoft Edge | login and route protection, every page against API figures, maintenance workflow, roles, live updates and reconnection, responsive layouts |
| Stack end-to-end | `scripts/e2e_stack.py` | 26 checks | the Docker Compose stack | health of every service, Prometheus targets, Grafana dashboard, migrations, internal networking, simulator → WebSocket → database → inference → events → n8n → ticket exactly once → notification → live feed → metrics |

The Python suites are run together by `scripts/check.py` (format, lint, types,
tests with coverage). Last full run: **612 passed, 17 skipped, 91 % line
coverage** (the 17 skipped are the live automation tests, which need the
`--automation-live` flag and a running n8n).

## Running the tests (Windows PowerShell)

```powershell
# Python: publish PostgreSQL for host-side tests, then run everything.
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --wait postgres
uv run python scripts/check.py          # ruff format + lint, mypy, pytest + coverage
uv run python scripts/check.py --strict # fail, not skip, tests whose services or data are missing

# One area:
uv run pytest tests/backend -q
uv run pytest tests/ml/test_mlops.py -q

# Live automation suite (API on the host or in Docker, n8n, mock sink running):
uv run pytest tests/automation --automation-live -v

# Frontend:
cd frontend; npm run typecheck; npm run lint; npm test; npm run build; cd ..
$env:E2E_ADMIN_EMAIL="you@example.com"; $env:E2E_ADMIN_PASSWORD="..."; cd frontend; npm run test:e2e; cd ..

# Whole system in Docker:
docker compose up -d --wait
uv run python scripts/e2e_stack.py
```

## Failure scenarios covered

| Scenario | Where | Expected behaviour (verified) |
|---|---|---|
| Database stopped | running stack | readiness 503 "degraded", liveness 200; recovers when PostgreSQL returns |
| API process stops | stack | Docker restarts it (`unless-stopped`), healthy again |
| n8n down while events happen | stack, `tests/automation` | events wait in the outbox with the error recorded; delivered after n8n returns; one ticket |
| Forged, stale or malformed webhook | `tests/automation`, `tests/backend/test_automation.py` | rejected |
| Concurrent duplicate deliveries | `tests/backend/test_automation.py` | exactly one ticket |
| Telegram 5xx, permanent 4xx | `tests/automation` | retried inside n8n / acknowledged and recorded |
| Corrupted model file | `tests/ml/test_registry_*` | refused before unpickling (checksum mismatch), also after a cached check |
| Promotion without a passing evaluation, stale evaluation, changed bundle | `tests/ml/test_mlops.py` | refused; production unchanged |
| Worse retrained candidate | `tests/ml/test_mlops.py`, live API run | rejected; production unchanged; predictions keep being served |
| Missing secrets in `.env` | `tests/integration`, stack | compose still starts the database; n8n and Grafana refuse to start with a clear message |
| Token in a WebSocket URL | `tests/backend/test_log_redaction.py` | redacted from logs |

## Performance measurements

Measured with `scripts/benchmark.py` and `frontend/scripts/capture.mjs`
against the Docker Compose stack on the development laptop (Windows 11,
12 logical CPUs, Docker Desktop with WSL 2, backend limited to 4 GB and a
single process). Requests are sequential from the same host over a reused
connection; the database held about 2,200 readings, 260 predictions and 15
machines. These are single-machine development measurements, not a load
test.

**API latency (client-side, 50 requests each, warm):**

| Endpoint | p50 | p95 |
|---|---|---|
| `GET /health` (liveness) | 1.5 ms | 2.8 ms |
| `GET /health/ready` (database + models) | 2.9 ms | 4.8 ms |
| `GET /machines` (page of 20) | 7.0 ms | 8.8 ms |
| `GET /machines/{id}` | 6.4 ms | 7.9 ms |
| `GET /dashboard/summary` | 9.5 ms | 17.2 ms |
| `GET /events` (page of 20) | 6.9 ms | 9.2 ms |
| `GET /predictions/failure` (page of 20) | 8.7 ms | 10.3 ms |
| `POST .../predictions/failure` (model + SHAP explanation + stored) | 87.3 ms | 104.4 ms |
| `POST .../predictions/anomaly` (stored) | 28.9 ms | 46.0 ms |
| `POST .../health-assessments` (failure + anomaly + risk, stored; 10 requests) | 156.3 ms | 249.7 ms |

Before two caching changes the readiness check took 116 ms (p50) and the
failure prediction 112 ms: both re-read model files on the Windows bind mount
on every call. A 5-second readiness cache and a 2-second cache of the serving
version (cleared at once by promotions and rollbacks in the same process)
removed that.

**Ingestion:** the simulator container streamed 3 machines × 300 readings with
no delay over the WebSocket path; all 900 were stored, with 90 model runs, in
20-29 s wall time *including the container start*, i.e. at least 31-44
readings per second end to end. The figure is a lower bound for this laptop,
not a capacity limit.

**Database:** the hottest queries use their indexes (`EXPLAIN ANALYZE`):
latest 200 readings of a machine 0.17 ms (`ix_sensor_readings_machine_recorded`),
events page 0.30 ms (`ix_events_created`), predictions of a machine 0.10 ms
(`ix_failure_predictions_machine_created`); open tickets of a machine use a
sequential scan only because the table is tiny (0.02 ms).

**Dashboard (production build, Edge, 1440×900, first visit of each page):**
first contentful paint 116-352 ms; the page's data requests settle in 1.0-3.4 s
for most pages and 6.5 s for the MLOps page. On this Windows host each *new*
connection to the published port costs about 0.6 s (Docker Desktop port
forwarding) and resolving `localhost` adds about 2 s when IPv6 is tried first;
the server-side times in the access log are milliseconds except for the MLOps
registry views, which verify every model bundle (several seconds on the first
call after a restart, mostly file `stat` calls on the bind mount; the result is
cached per file afterwards).

**Containers at idle** (`docker stats`): backend ≈ 0.4-0.5 GB, n8n ≈ 0.5-0.6 GB,
MLflow ≈ 0.4 GB, Grafana ≈ 0.35 GB, frontend ≈ 0.1 GB, PostgreSQL, Prometheus
and the mock sink below 0.1 GB each, about 2.2 GB in total.
