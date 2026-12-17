# Backend API

The backend is a FastAPI service (`predmaint_api`, in `backend/`) that stores
machines, sensor readings and maintenance work in PostgreSQL and serves
predictions from the trained models through the ML package's inference engine.

Interactive documentation is generated from the code and is always current:

| What | Where (server running on port 8000) |
|---|---|
| Swagger UI (try requests in the browser) | http://127.0.0.1:8000/docs |
| ReDoc (reference layout) | http://127.0.0.1:8000/redoc |
| OpenAPI document (JSON) | http://127.0.0.1:8000/openapi.json |

All endpoints are under `/api/v1`.

## Running it

```bash
# once
uv sync
cp .env.example .env                      # then set POSTGRES_PASSWORD and PDM_API_JWT_SECRET
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --wait postgres
uv run predmaint-api migrate              # create or upgrade the schema
uv run predmaint-api create-admin --email you@example.com --name "Your Name"

# every time
uv run predmaint-api serve                # http://127.0.0.1:8000
uv run predmaint-api serve --reload       # restart on code changes
```

Or run the API in its container with the rest of the system:
`docker compose up -d --wait` (see [DOCKER_SETUP.md](DOCKER_SETUP.md)).

`create-admin` asks for the password (or reads `PDM_API_ADMIN_PASSWORD`); it is
never passed as a command-line argument. The models must exist first
(`uv run predmaint-train`); `GET /api/v1/health/ready` reports which are
present.

| Command | Purpose |
|---|---|
| `predmaint-api serve [--host H] [--port P] [--reload]` | Run the server |
| `predmaint-api migrate` | Upgrade the database to the latest schema |
| `predmaint-api migrate current` / `history` | Show the applied / all revisions |
| `predmaint-api migrate downgrade -1` | Undo the last migration |
| `predmaint-api create-admin --email E --name N` | Create an administrator |
| `predmaint-api sync-models` | Re-read the model registry after training |
| `predmaint-api simulate [--machines N] [--engines M]` | Stream simulated machines over WebSockets ([docs/STREAMING.md](STREAMING.md)) |

A new migration after changing a model:
`cd backend && uv run alembic revision --autogenerate -m "describe the change"`.

## Authentication and roles

1. `POST /api/v1/auth/login` with form fields `username` (the email) and
   `password` returns `{"access_token", "token_type": "bearer", "expires_in", "user"}`.
2. Send the token on every request: `Authorization: Bearer <token>`.

| Aspect | Implementation |
|---|---|
| Password storage | Argon2id (salted, memory-hard). Plain passwords are never stored or logged. |
| Password rules | 10 to 128 characters, mixing letters with digits or symbols |
| Token | JWT signed with HS256 using `PDM_API_JWT_SECRET`; 30-minute lifetime (configurable) |
| Token contents | The user id only. Role and active status are read from the database on every request, so demoting or deactivating a user takes effect immediately. |
| Login errors | Unknown email, wrong password and deactivated account return the same 401, and a password hash is verified in every case, so responses do not reveal which accounts exist |
| Throttling | Login and registration: 10 attempts per minute per client address |

There is no refresh token: when a token expires, log in again.

| Role | Can do |
|---|---|
| `viewer` | Read machines, predictions, tickets, schedules, models; own notifications |
| `engineer` | Everything a viewer can, plus: register and edit machines, submit readings, run predictions and assessments, manage tickets and schedules |
| `admin` | Everything an engineer can, plus: manage users, create machine types, deactivate machines, sync models, read the audit log |

Self-registration (`POST /auth/register`) always creates a `viewer`; only an
administrator can grant a higher role. Set `PDM_API_ALLOW_REGISTRATION=false` to
disable it. The last active administrator cannot be demoted or deactivated.

## Endpoints

94 HTTP operations on 79 paths (the authoritative list is `/openapi.json`), two
WebSockets, and `GET /metrics` (Prometheus, outside `/api/v1`).
"Role" is the minimum role required.

### Health and authentication

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/health` | none | Liveness |
| GET | `/health/ready` | none | Database reachable and every model present (503 otherwise) |
| POST | `/auth/register` | none | Create a viewer account |
| POST | `/auth/login` | none | Get an access token |
| GET | `/auth/me` | viewer | The authenticated user |
| PATCH | `/auth/me` | viewer | Change your own display name |
| POST | `/auth/me/password` | viewer | Change your own password (current password required; rate-limited; 204) |

### Users

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/users` | admin | List; filter `role`, `is_active`, `search`; sort |
| POST | `/users` | admin | Create a user with a role |
| GET | `/users/assignable` | engineer | Users a ticket can be assigned to |
| GET | `/users/{id}` | admin | Get one |
| PATCH | `/users/{id}` | admin | Change name, role, active status |

### Machines

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/machine-types` | viewer | List machine types |
| POST | `/machine-types` | admin | Create a machine type |
| GET | `/machine-types/{id}` | viewer | Get one |
| POST | `/machines` | engineer | Register a machine |
| GET | `/machines` | viewer | List; filter `machine_type_id`, `monitoring_profile`, `is_active`, `risk_level`, `search`; sort |
| GET | `/machines/{id}` | viewer | Details with open tickets and reading counts |
| PATCH | `/machines/{id}` | engineer | Update name, location, description, install date |
| POST | `/machines/{id}/deactivate` | admin | Soft delete: history kept, new data refused |
| POST | `/machines/{id}/activate` | admin | Reactivate |
| GET | `/machines/{id}/health-history` | viewer | Health assessments, newest first |
| POST | `/machines/{id}/sensor-readings` | engineer | Store readings without running a model |
| GET | `/machines/{id}/sensor-readings` | viewer | Stored readings |
| GET | `/machines/{id}/sensor-readings/series` | viewer | Up to `limit` (≤2000) most recent readings, oldest first, for charts |

### Predictions (real model inference)

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | `/machines/{id}/predictions/failure` | engineer | Failure probability from a snapshot |
| POST | `/machines/{id}/predictions/anomaly` | engineer | Anomaly score for a snapshot |
| POST | `/machines/{id}/predictions/rul` | engineer | Remaining useful life of an engine, in cycles |
| POST | `/machines/{id}/health-assessments` | engineer | Combined assessment; opens a ticket when risk is high |
| GET | `/predictions/failure` | viewer | History; filter `machine_id`, `risk_level`, `is_failure_predicted`, dates |
| GET | `/predictions/anomaly` | viewer | History; filter `machine_id`, `is_anomaly`, dates |
| GET | `/predictions/rul` | viewer | History; filter `machine_id`, `risk_level`, dates |
| GET | `/predictions/rul/accuracy` | viewer | RUL estimates paired with the true RUL of replayed C-MAPSS engines; MAE, RMSE, mean error |
| GET | `/health-assessments/{id}` | viewer | One assessment with its predictions |
| GET | `/models` | viewer | Registered model versions; filter `task`, `active_only` |
| GET | `/models/{id}` | viewer | One version with metrics |
| POST | `/models/sync` | admin | Re-read the model registry |

### Dashboard and analytics (aggregates of stored data)

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/dashboard/summary` | viewer | Machines by latest risk level, fleet health index, active anomalies, ticket counts, events in the last 24 hours |
| GET | `/analytics/overview` | viewer | `days` (1–365): daily assessments by risk, failure predictions, anomaly checks, events by severity, tickets opened and resolved; maintenance statistics; per-machine performance |

Everything here is computed from rows in the database at request time. The
**fleet health index** is a weighted mean of each assessed machine's latest risk
tier (healthy 100, warning 67, high 33, critical 0); the response carries this
formula and states that it is derived from risk tiers, not a model output.
RUL accuracy is only available where ground truth exists: readings replayed from
the C-MAPSS test set carry `context.replay.true_rul`. The truth is capped at the
model's target cap before comparison, as during training.

### Automation

Called by n8n with `X-Automation-Key` (not a user token), or by people for
monitoring. Full reference, payload schemas, retry and deduplication rules:
[docs/AUTOMATION.md](AUTOMATION.md).

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/automation/policy` | key | Ticket mode, event types, risk rules, planning rules |
| GET | `/automation/machines/{id}/context` | key | Machine, stored assessment, open tickets, schedules, runs of an event |
| POST | `/automation/tickets` | key | Open, escalate or confirm the automatic ticket (idempotent) |
| POST | `/automation/inspections` | key | Recommend an inspection once (idempotent) |
| POST | `/automation/runs` | key | Record or merge a workflow step |
| POST | `/automation/reminders/claim` | key | Items due soon, each claimed once per due date |
| POST | `/automation/reminders/confirm` | key | Mark claimed reminders sent or failed |
| GET | `/automation/reports/maintenance` | key | Report figures for the last `hours` |
| POST | `/automation/maintenance-plan` | key | Risk-based scheduling (`dry_run` by default) |
| GET | `/automation/status` | engineer | Enabled, ticket mode, outbox counts |
| GET | `/automation/runs` | engineer | Recorded runs |
| POST | `/automation/maintenance-plan/preview` | engineer | The plan, never saved |
| GET | `/automation/outbox` | admin | Event deliveries to n8n |
| POST | `/automation/outbox/{id}/retry` | admin | Queue an undelivered event again |

Machines have a `criticality` (`low`, `medium` (default), `high`, `critical`)
that the planner uses. Schedules report their `origin` (`manual`,
`risk_inspection`, `risk_plan`) and `assigned_to`.

### Maintenance

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | `/maintenance/tickets` | engineer | Create a ticket |
| GET | `/maintenance/tickets` | viewer | List; filter `status`, `priority`, `source`, `machine_id`, `assigned_to_id`, `unassigned`, `overdue`, `active`; sort |
| GET | `/maintenance/tickets/{id}` | viewer | Ticket with its activities |
| PATCH | `/maintenance/tickets/{id}` | engineer | Edit title, description, priority, due date |
| POST | `/maintenance/tickets/{id}/status` | engineer | Change status |
| POST | `/maintenance/tickets/{id}/assign` | engineer | Assign or unassign an engineer |
| POST | `/maintenance/tickets/{id}/activities` | engineer | Record work done or a note |
| GET | `/maintenance/tickets/{id}/activities` | viewer | Activities, in order performed |
| GET | `/maintenance/tickets/{id}/audit-trail` | engineer | Every recorded change, oldest first |
| POST | `/maintenance/schedules` | engineer | Plan one-off or recurring maintenance |
| GET | `/maintenance/schedules` | viewer | List; filter `machine_id`, `is_active`, `due_before` |
| GET | `/maintenance/schedules/{id}` | viewer | Get one |
| PATCH | `/maintenance/schedules/{id}` | engineer | Edit |
| POST | `/maintenance/schedules/{id}/complete` | engineer | Record completion; recurring ones move forward |

### Notifications, events, and streaming

Full WebSocket protocol and simulation guide: [docs/STREAMING.md](STREAMING.md).

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/notifications` | viewer | Own notifications; `unread_only` |
| GET | `/notifications/unread-count` | viewer | Own unread count |
| POST | `/notifications/{id}/read` | viewer | Mark one read |
| POST | `/notifications/read-all` | viewer | Mark all read |
| GET | `/audit-logs` | admin | Filter `entity_type`, `entity_id`, `actor_id`, `action`, dates |
| GET | `/events` | viewer | Machine events; filter `machine_id`, `event_type`, `severity`, dates |
| GET | `/stream/status` | engineer | Live streaming counters, active inference policy, sensor limits |
| WS | `/ws/ingest` | engineer | Real-time sensor reading ingestion, policy inference, and acknowledgements |
| WS | `/ws/events` | viewer | Live fan-out of committed machine events (`machine_id`, `replay`, `readings`) |

### MLOps (model lifecycle, drift, ground truth, retraining)

Concepts and rules: [ML_METHODOLOGY.md](ML_METHODOLOGY.md) and [MLOPS.md](MLOPS.md).

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/mlops/overview` | viewer | Every model task: production version, candidates, latest evaluation, drift, retraining |
| GET | `/mlops/mlflow` | viewer | Whether the MLflow tracking server is configured and reachable |
| GET | `/mlops/experiments` | viewer | Recent MLflow runs (cached for 30 s) |
| GET | `/mlops/tasks/{task}/lifecycle` | viewer | Production version, candidates and their stages, rollback target, history |
| GET | `/mlops/tasks/{task}/evaluations/{evaluation_id}` | viewer | Full acceptance evaluation report |
| POST | `/mlops/tasks/{task}/evaluate` | engineer | Evaluate a candidate against production on the shared benchmark |
| POST | `/mlops/tasks/{task}/promote` | admin | Promote a candidate whose stored evaluation passed (refused otherwise) |
| POST | `/mlops/tasks/{task}/rollback` | admin | Return to an earlier production version (re-verified first) |
| GET | `/mlops/drift` | viewer | Drift report history |
| GET | `/mlops/drift/latest` | viewer | Latest fleet-wide drift report per model task |
| GET | `/mlops/drift/{report_id}` | viewer | One report with per-feature PSI, KS and mean shift |
| POST | `/mlops/drift/check` | engineer | Compare recent readings with the training reference (optional machine filter) |
| POST | `/mlops/drift/baseline` | admin | Capture a production baseline for vibration and pressure |
| GET | `/mlops/performance` | viewer | Live precision/recall/F1 and RUL error, only where ground truth exists |
| GET | `/mlops/outcomes` | viewer | Recorded ground-truth outcomes |
| POST | `/mlops/outcomes` | engineer | Record the observed outcome of a failure prediction |
| GET | `/mlops/retraining` | viewer | Retraining run history |
| GET | `/mlops/retraining/{run_id}` | viewer | One run: data validation, evaluation checks, log |
| POST | `/mlops/retraining` | admin | Queue (or run now) a retraining with optional labelled data and overrides |
| POST | `/mlops/retraining/{run_id}/run` | admin | Execute a queued run synchronously |

### Observability

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/metrics` | none (loopback-published) | Prometheus metrics: HTTP traffic by route template, readings stored, inferences, automation deliveries, database-derived state. Disable with `PDM_API_METRICS_ENABLED=false` |

## Conventions

**Lists** accept `page` (from 1) and `page_size` (1 to 100, default 20) and return
`{"items": [...], "total", "page", "page_size", "pages"}`.

**Sorting** uses `sort=<field>`; prefix `-` for descending (`sort=-created_at`).
Only the fields listed in each endpoint's documentation are sortable; anything
else is a 422 that lists the allowed fields.

**Timestamps** are UTC, ISO 8601. Timestamps you send must include a time zone
(`2026-01-01T10:00:00Z` or `+05:00`); they are converted to UTC.

**Errors** always have the same shape:

```json
{"error": {"code": "conflict", "message": "...", "details": null, "request_id": "..."}}
```

| Status | `code` | Meaning |
|---|---|---|
| 401 | `not_authenticated` | Missing, invalid or expired token |
| 403 | `permission_denied` | The role does not allow the action |
| 404 | `not_found` | No such resource |
| 409 | `conflict` | Valid request that contradicts current state (duplicate asset tag, illegal status change, deactivated machine) |
| 422 | `validation_error` | Invalid input; `details` lists each field |
| 413 | `payload_too_large` | Request body over 2 MB (`PDM_API_MAX_REQUEST_BYTES`) |
| 429 | `rate_limited` | Too many requests; see the `Retry-After` header |
| 503 | `service_unavailable` | Database unreachable or a model is missing |
| 500 | `internal_error` | Unexpected failure; details are in the server log only |

**Request ids.** Every response carries `X-Request-ID`. Send your own to trace a
call across systems; otherwise one is generated. The same id is in every log line
and audit entry for that request.

## Machines, sensor data and models

A machine's **type** decides which data it accepts and which models serve it.

| Machine type | Monitoring profile | Data | Models |
|---|---|---|---|
| `cnc_milling_machine` | `ai4i_snapshot` | Snapshots: `type` (L/M/H), air and process temperature (K), speed (rpm), torque (Nm), tool wear (min) | Failure classifier, anomaly detector (AI4I 2020) |
| `turbofan_fd001` to `fd004` | `cmapss_engine` | Operating cycles: `cycle`, `op_setting_1..3`, `sensors` (`sensor_1` to `sensor_21`) | RUL model of that C-MAPSS subset |

Sending the wrong kind of data for a machine's type is a 409.

**Snapshots** are independent. Each prediction request stores its snapshot as a
sensor reading and links the prediction to it.

**Engine cycles** form a history that must stay continuous: the first cycle is 1
and each new cycle must directly follow the last stored one. Stored cycles cannot
be changed. `POST .../predictions/rul` appends any `cycles` you send and then
predicts from the **complete** stored history; send `{}` to predict from what is
already stored.

**Provenance.** Every reading has a `source`: `sensor`, `simulated`,
`dataset_replay` or `manual` (the default). Set it honestly; it is how real
measurements stay distinguishable from simulated ones.

**What a prediction response contains.** The stored result (probability or RUL,
risk level, model version, the factors that drove it), a `note` on how to read
it, and `input_warnings` when a snapshot value lies outside the range the model
was trained on (the result is then an extrapolation).

**The models are trained on synthetic (AI4I) and simulated (C-MAPSS) data.**
Their outputs are model predictions, not measurements, and have not been
validated on physical equipment.

### Health assessments and automatic tickets

`POST /machines/{id}/health-assessments` runs every model that applies to the
machine, stores one assessment with its predictions, updates the machine's
current risk level, and then decides about maintenance:

| Assessed risk | What happens |
|---|---|
| Below `PDM_API_AUTO_TICKET_MIN_RISK` (default `high`) | Nothing |
| At or above it, no live automatic ticket for the machine | A ticket is opened (priority from the risk, due in 24 h for critical or 72 h for high) and engineers and admins are notified |
| At or above it, a live automatic ticket exists | The ticket is reused; if the risk is now worse its priority is raised and staff are notified; the assessment is recorded on it |

A machine therefore has at most one live automatic ticket, however often it is
assessed. This is enforced three ways: the service checks, the machine row is
locked for the duration of the assessment, and a partial unique index in the
database refuses a second one.

The assessment, its predictions, the reading, the ticket, notifications and audit
entries are saved in one transaction: either all of it is stored or none.

## Ticket workflow

```
open ──► in_progress ──► resolved ──► closed
  │  ▲        │  ▲           │
  │  └────────┘  └───────────┘ (reopen)
  ▼           ▼
on_hold    cancelled
```

| From | To |
|---|---|
| `open` | `in_progress`, `on_hold`, `resolved`, `cancelled` |
| `in_progress` | `on_hold`, `resolved`, `cancelled` |
| `on_hold` | `in_progress`, `cancelled` |
| `resolved` | `closed`, `in_progress` (reopen) |
| `closed`, `cancelled` | none (final) |

Any other change is a 409 listing the allowed targets. Every status change,
assignment, edit and recorded activity is written to the ticket's audit trail
with who did it and when.

## Database schema

PostgreSQL 17, managed by Alembic (`backend/migrations/`). Current revision:
`0004` (MLOps lifecycle stages, drift reports & baselines, prediction outcomes,
and retraining runs). 22 tables:

| Table | Holds | Key constraints |
|---|---|---|
| `users` | Accounts | Unique lower-case `email`; `role` in admin/engineer/viewer |
| `machine_types` | Kinds of machine and their monitoring profile | Unique `code`; C-MAPSS subset required exactly for engine types |
| `machines` | Monitored assets | Unique `asset_tag`; FK to type (type in use cannot be deleted); inactive machines must have `deactivated_at` |
| `sensor_readings` | Snapshots and engine cycles (`values` JSONB, `context` JSONB) | Unique `(machine_id, cycle)` for engine cycles; `cycle >= 1` |
| `model_versions` | Mirror of the ML model registry | Unique `(task, version)`; at most one active version per task |
| `machine_health_assessments` | One overall assessment per request | Risk level and mode restricted to known values |
| `failure_predictions` | Failure classifier outputs | Probability and threshold in [0, 1]; FK to model version |
| `anomaly_events` | Anomaly detector outputs (`is_anomaly` marks real anomalies) | Score in [0, 1] |
| `rul_predictions` | RUL model outputs | `predicted_rul_cycles >= 0` |
| `maintenance_tickets` | Work to do | Resolved/closed tickets must have `resolved_at`; one live automatic ticket per machine |
| `maintenance_activities` | Work done and notes on a ticket | Append-only |
| `maintenance_schedules` | Planned maintenance | `interval_days >= 1` when recurring |
| `notifications` | Per-user messages | Read notifications must have `read_at` |
| `audit_logs` | Who changed what and when | Append-only; no API can edit or delete entries |
| `machine_events` | State-transition events (health, risk, anomaly, sensor limits) | Indexed by `(machine_id, created_at)` and `event_type` |
| `machine_monitor_states` | Per-machine streaming state (cadence counters, EWMA baselines, limit states, last `(stream_id, seq)`) | Primary key `machine_id` (1-to-1 with `machines`) |

```
users ◄─────────────┬───────────────┬──────────────┬────────────┐
                    │ created_by    │ assigned_to  │ actor      │ user
machine_types ◄── machines ◄──┬── maintenance_tickets ◄── maintenance_activities
                    ▲         │        ▲   ▲
                    │         │        │   └── notifications
              sensor_readings │        │ health_assessment_id
                    ▲         ├── maintenance_schedules
                    │ reading │
   failure_predictions ──┐    │
   anomaly_events ───────┼──► machine_health_assessments
   rul_predictions ──────┘
        │
        └──► model_versions                       audit_logs (entity_type, entity_id)
```

Design choices:

- **Every timestamp is `timestamptz` and stored in UTC**; connections run with
  `timezone=utc`.
- **Enumerations are strings with CHECK constraints**, not native enum types, so
  adding a value is an ordinary migration.
- **Deleting a machine removes its data** (readings, predictions, tickets) but
  never audit entries. **Deleting a user keeps their work** and sets the
  reference to NULL. A model version that produced predictions cannot be deleted.
- **Sensor values are JSONB** because the sensor set differs by machine type
  (5 values for a milling machine, 24 for an engine). Model outputs keep their
  scalar results in typed columns so they can be filtered, sorted and indexed.
- **Indexes** cover every foreign key used for filtering or joining and the
  common list orders (`machine_id, created_at`). Partial indexes serve the hot
  filtered queries: unread notifications, live tickets by due date, actual
  anomalies.

## Limitations

- **Rate limits are per process.** They are held in memory, so with several
  workers or hosts each has its own counters. A strict global limit needs a
  shared store such as Redis.
- **Login throttling is keyed by the client address the server sees.** Behind a
  reverse proxy every user shares the proxy's address unless the server is told
  to trust forwarded headers (`uvicorn --proxy-headers`).
- **The body size limit checks the declared `Content-Length`.** A reverse proxy
  should also cap body size for chunked uploads.
- **Tokens cannot be revoked individually** before they expire, other than by
  deactivating the user. There is no refresh token.
- **Notifications are stored, not pushed.** Clients poll `/notifications`; email
  or chat delivery is not implemented.
- **Schedules do not open tickets on their own.** Nothing runs in the background
  yet; that belongs to the automation phase.
- **Inference runs in the request.** It takes roughly 0.1 to 0.2 s once models
  are loaded; the first request after start-up loads them (a few seconds) unless
  `PDM_API_WARM_MODELS_ON_STARTUP=true`.
- **No container image for the API yet.** It runs locally with `uv`.
