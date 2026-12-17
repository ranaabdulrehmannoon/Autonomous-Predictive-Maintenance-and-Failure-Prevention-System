# Architecture

How the system is put together and why. Component details follow the
overview; operational instructions are in [DOCKER_SETUP.md](DOCKER_SETUP.md).

## System overview

Five parts, all running locally:

1. **ML core** (`ml/`, package `predmaint`): datasets, preprocessing, model
   training and evaluation, the verified model registry, inference, and MLOps
   (lifecycle, acceptance gate, drift, retraining, MLflow tracking).
2. **Backend** (`backend/`, package `predmaint_api`): FastAPI on PostgreSQL;
   REST and WebSocket APIs, real-time ingestion and monitoring, predictions,
   maintenance workflow, automation outbox, MLOps endpoints, Prometheus metrics.
3. **Dashboard** (`frontend/`): Next.js monitoring UI with live updates.
4. **Automation** (`automation/`): n8n workflows that turn risk into tickets,
   inspections, schedules, reminders, reports and notifications.
5. **Infrastructure**: Docker Compose with PostgreSQL, n8n, MLflow,
   Prometheus and Grafana.

```mermaid
flowchart LR
    subgraph Browser
        UI["Dashboard<br/>(Next.js)"]
    end
    subgraph Sources
        SIM["Simulator<br/>(CNC + C-MAPSS replay)"]
        SENS["Sensors / scripts<br/>(REST)"]
    end
    subgraph Backend["Backend container (FastAPI, single process)"]
        API["REST API<br/>/api/v1"]
        WSI["WebSocket ingest"]
        WSE["WebSocket events"]
        MON["Monitoring<br/>(limits, change detection)"]
        ML["Inference engine<br/>(predmaint)"]
        OUT["Outbox dispatcher<br/>(HMAC-signed)"]
        MLOPS["MLOps service<br/>(drift, lifecycle, retraining)"]
        MET["/metrics"]
    end
    REG[("Model registry<br/>ml/artifacts (bind mount)")]
    PG[("PostgreSQL")]
    N8N["n8n workflows"]
    SINK["Telegram / SMTP<br/>(mock in development)"]
    MLF["MLflow<br/>(tracking + registry)"]
    PROM["Prometheus"]
    GRAF["Grafana"]

    SIM -->|WebSocket| WSI
    SENS -->|HTTP| API
    UI -->|HTTP| API
    WSE -->|live events + readings| UI
    WSI --> MON --> ML
    API --> ML
    ML --> REG
    API & WSI & MON & OUT & MLOPS --> PG
    OUT -->|signed webhook| N8N
    N8N -->|automation API + key| API
    N8N --> SINK
    MLOPS --> MLF
    MLOPS --> REG
    PROM -->|scrape| MET
    PROM -->|scrape| N8N
    GRAF --> PROM
```

### A critical reading, end to end

```mermaid
sequenceDiagram
    participant S as Simulator
    participant B as Backend
    participant DB as PostgreSQL
    participant N as n8n
    participant T as Telegram/SMTP
    participant D as Dashboard
    S->>B: reading over /ws/ingest
    B->>DB: store reading (+ monitor state)
    B->>B: every Nth reading or on change: failure + anomaly + RUL models
    B->>DB: assessment, predictions, event "critical_failure_predicted", outbox row (one transaction)
    B-->>D: event + reading over /ws/events (after commit)
    B->>N: signed webhook (HMAC, timestamp, delivery id)
    N->>B: context, then POST /automation/tickets (idempotency key)
    B->>DB: ticket created once (repeats return the stored result)
    N->>T: critical alert + new-ticket notice
    N->>B: run recorded (notified)
```

### Model lifecycle

```mermaid
stateDiagram-v2
    [*] --> candidate: trained (new bundle)
    candidate --> rejected: acceptance evaluation failed
    candidate --> production: evaluation passed + promoted
    production --> retired: another version promoted
    retired --> production: rollback (re-verified)
    rejected --> [*]: pruned
```

## The dependency rule

**The ML package depends on nothing else in the repository.** The backend may
import `predmaint`; `predmaint` must never import the backend, the frontend, or
a web framework.

This keeps the ML code usable from notebooks, batch jobs, and CI without the web
stack, and lets models be tested in isolation. The rule is enforced by a test
(`tests/integration/test_repository.py`) that parses every import in `ml/src`.

## Repository structure

### A uv workspace with one lockfile

The root `pyproject.toml` defines a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/).
Each Python component is a separate installable package (`ml` today, `backend`
later) with its own dependency list, but they share one `uv.lock` and one
virtual environment.

The benefit is that every component is developed against the same resolved
versions, so "works in the ML package, breaks in the API" version drift cannot
happen, while each package still declares only what it needs.

### `ml/` uses a `src` layout and a real package name

The ML code lives in `ml/src/predmaint/` rather than directly in `ml/`. Two
reasons:

- A top-level Python package named `ml` is easy to collide with and cannot be
  installed cleanly. `predmaint` is importable anywhere once installed.
- With a `src` layout, tests run against the *installed* package, so packaging
  mistakes (a missing module, a missing data file) fail in tests instead of in
  deployment.

Sub-packages follow the pipeline order: `data` → `preprocessing` → `features` →
`models` → `evaluation` → `inference`, with `pipelines` orchestrating them and
`eda` generating exploratory analysis reports. `models`, `evaluation`, and
`inference` are introduced in later phases.

### Tests live at the root

`tests/ml/` holds unit tests for the ML package and `tests/integration/` holds
tests that need something real: the downloaded datasets, the running database,
or the repository itself. When the backend arrives it gets `tests/backend/`.

## The dataset layer (`predmaint.data`)

| Module | Responsibility |
|---|---|
| `registry.py` | What each dataset is: source, license, pinned checksums, layout |
| `schemas.py` | Column names, targets, and expected counts for each dataset |
| `download.py` | Resumable HTTP download verified against a pinned SHA-256 |
| `extract.py` | Safe ZIP extraction, including nested archives |
| `validators.py` | Content checks: columns, row counts, value domains |
| `integrity.py` | Hashing, the provenance manifest, read-only handling |
| `verify.py` | Read-only verification of a dataset on disk |
| `acquire.py` | Orchestrates download → extract → verify → record |
| `inventory.py` | Inventory report (terminal, JSON, Markdown) |
| `loaders.py` | Typed pandas DataFrame loaders for raw AI4I and C-MAPSS files |
| `cli.py` | The `predmaint-data` command |

## Preprocessing, features, and pipelines (`predmaint.preprocessing`, `features`, `pipelines`, `eda`)

Full details on the feature formulas, normalization, and split strategies are in
[docs/FEATURES.md](FEATURES.md).

| Sub-package / Module | Responsibility |
|---|---|
| `preprocessing/quality.py` | Automated data-quality checks (missing, finite, dtypes, duplicates, ranges, target consistency, engine-cycle order, RUL alignment, leakage) |
| `preprocessing/outliers.py` | Non-destructive Tukey IQR outlier analysis quantifying failure rates in vs. out of fences |
| `preprocessing/splits.py` | Stratified 3-way row split (`ai4i`) and engine-level unit split (`nasa_cmapss`) |
| `preprocessing/transformers.py` | Train-fitted `CorrelationFilter`, `OperatingConditionEncoder`, `select_informative_columns`, `ConditionScaler` |
| `features/ai4i.py` | Physical feature engineering, one-hot `type` encoding, `Ai4iPreprocessor` |
| `features/cmapss.py` | Run-to-failure and truncated RUL calculation, RUL clipping, causal rolling statistics and closed-form linear slopes |
| `features/sequences.py` | Stride-1 per-engine sliding-window generator (`SequenceSet`) with left-padding for short test engines |
| `pipelines/config.py` | Immutable Pydantic configurations (`Ai4iConfig`, `CmapssConfig`) |
| `pipelines/artifacts.py` | Content-addressed versioning (`compute_version`), atomic `ArtifactWriter`, SHA-256 verification |
| `pipelines/ai4i.py` | End-to-end AI4I pipeline and `ProcessedAi4i` loader |
| `pipelines/cmapss.py` | End-to-end C-MAPSS pipeline (tabular Parquet + `sequences.npz`) and `ProcessedCmapss` loader |
| `pipelines/cli.py` | The `predmaint-pipeline` command (`eda`, `prepare`, `status`) |
| `eda/style.py`, `ai4i.py`, `cmapss.py` | Validated CVD-safe palette and reproducible EDA chart + summary generators |
| `models/classification.py` | AI4I failure classifiers (`LogisticRegression`, `RandomForestClassifier`, `XGBoostClassifier`) and class-imbalance strategy comparison |
| `models/anomaly.py` | Unsupervised `IsolationForest` anomaly scoring, threshold calibration, and false-positive / false-negative physical analysis |
| `models/regression.py` | Tabular NASA C-MAPSS RUL regressors (`RandomForestRegressor`, `XGBRegressor`) |
| `models/lstm.py` | Sequential PyTorch `RulLstmNetwork` with length masking, validation early stopping, `weights_only=True` checkpointing, and GPU/CPU auto-detection |
| `models/registry.py` | Content-versioned `ModelArtifactWriter`, `load_verified_entry`, and SHA-256 integrity checks |
| `evaluation/metrics.py` | PR-curve threshold optimization, minority-class metrics, asymmetric NASA PHM08 score, and validation-only model selection |
| `evaluation/explainability.py` | Native importance, permutation importance, and `shap` global/local attributions |
| `evaluation/plots.py` | Reproducible evaluation figures under `reports/models/` |
| `inference/schemas.py`, `engine.py` | Validated inference API (`predict_failure_probability`, `detect_anomaly`, `predict_remaining_useful_life`, `predict_machine_health`) |
| `pipelines/training.py`, `train_cli.py` | End-to-end training orchestration and the `predmaint-train` CLI |
| `mlops/criteria.py`, `lifecycle.py`, `gate.py`, `drift.py`, `labels.py`, `retrain.py`, `tracking.py`, `cli.py` | Self-hosted MLflow tracking, model lifecycle stages (`production`, `candidate`, `retired`, `rejected`), candidate acceptance gate, rollback verification, PSI/KS data drift, supplementary label validation, retraining pipeline, and `predmaint-mlops` CLI ([docs/MLOPS.md](MLOPS.md)) |

Full details on the models, evaluation methodology, and measured results are in
[docs/MODELS.md](MODELS.md).

### Design decisions

**Datasets are data, not code.** A dataset is one `DatasetSpec` entry in the
registry plus a validator function. Downloading, extracting, verifying, and
reporting are generic. Adding a fourth dataset does not touch that machinery.

**Checksums are pinned in the repository.** The registry records the SHA-256 of
every archive, and of every extracted file for AI4I and C-MAPSS. A download is
accepted only if it matches. This makes results reproducible: everyone who runs
the project trains on byte-identical data, and a silent upstream change becomes
a loud error instead of a mysterious metric shift.

FEMTO has about 43,600 files, too many to pin in source code. Its archive
checksum is pinned, and its per-file checksums are recorded in the local
manifest when it is extracted from that verified archive.

**A file under its final name is always complete.** Downloads are written to
`<name>.part` and renamed only after the checksum matches. Extraction goes to
`extracted.tmp/` and replaces `extracted/` only after the files pass
verification. An interrupted or failed run therefore never leaves something
that looks finished but is not.

**Raw files are immutable.** Extracted files are marked read-only, so an
accidental in-place edit fails immediately. Verification detects any change
through checksums, and `download` restores the original from the kept archive.
Derived data belongs in `datasets/processed/`.

**Two layers of verification.** Checksums prove the bytes are the published
ones. Validators prove the content has the shape the rest of the system relies
on (26 columns, contiguous engine cycles, binary labels). The second layer is
what catches a schema assumption going wrong, and it documents those
assumptions as executable checks.

**Verification never changes anything.** `verify` and `inventory` are read-only.
Only `download` writes.

**Validators use the standard library only.** Verification has no dependency on
pandas or NumPy, so it is cheap to run in CI and cannot be broken by a data
library upgrade. Those libraries arrive with preprocessing in a later phase.

**Untrusted archives are handled defensively.** Extraction rejects path
traversal, absolute paths, and symlink members, and checks free disk space
before writing.

### On-disk layout of a dataset

```
datasets/raw/<key>/
├── archive/<file>.zip     the download, exactly as published
├── extracted/             the original data files, read-only
└── MANIFEST.json          source URL, license, UTC acquisition time,
                           archive checksum, per-file sizes and checksums
```

## The backend (`predmaint_api`)

A FastAPI service in `backend/`, the second member of the uv workspace. The API
reference, endpoint list and database schema are in [API.md](API.md); this section
explains how the code is organised and why.

### Layers

```
HTTP request
    │
api/routes      validate input, call one service method, shape the response
    │
services        business rules; one public method = one use case = one transaction
    │   └── ml/gateway   the only code that calls predmaint.inference
repositories    every SQL query; pagination and sorting; never commit
    │
db/models       tables, constraints, relationships
```

| Module | Responsibility |
|---|---|
| `api/deps.py` | Session per request, current user, role checks, rate limits, service wiring |
| `api/routes/` | Thin handlers; no business logic, no SQL |
| `services/` | Accounts, machines, predictions, maintenance, notifications, audit |
| `repositories/` | Queries with filtering, allow-listed sorting, pagination |
| `ml/gateway.py` | Adapts API input to the inference engine; translates its errors |
| `db/` | SQLAlchemy 2 models, enumerations, engine and session factory |
| `schemas/` | Pydantic request and response models |
| `security.py` | Argon2id password hashing, JWT creation and validation |
| `errors.py` | Domain exceptions and their mapping to one error envelope |
| `observability.py` | JSON logging, request ids, access log, rate limiter |
| `config.py` | Settings from the environment |

### Design decisions

**Routes contain no logic.** A handler validates input, calls one service method
and returns its result. Everything a route can do is therefore callable, and
testable, without HTTP.

**A use case is a transaction.** Each public service method does all its work in
the request's session and commits once, at the end. Helpers that add to an open
transaction (audit entries, notifications, the automatic-ticket step) are
documented as "does not commit". A health assessment therefore stores its
reading, predictions, ticket, notifications and audit entries together or not at
all; a test injects a failure after the predictions are written and verifies that
nothing remains.

**Model logic stays in the ML package.** The API calls `predmaint.inference`
through one gateway class and never re-implements preprocessing, thresholds or
risk rules. Tests assert that an API prediction equals the engine's output for
the same input.

**Every prediction is traceable.** A stored prediction references the model
version that produced it (the `model_versions` table mirrors the file-based model
registry), the sensor reading it was made from, and the user who requested it.

**Authorisation is checked against the database on every request.** A token
carries only the user id. Role and active status are loaded per request, so a
demotion or deactivation takes effect immediately rather than when the token
expires.

**Concurrency is handled in the database.** Assessing a machine locks its row,
so simultaneous assessments apply one after another and cannot both open an
automatic ticket; a partial unique index refuses a second one even if the lock
were bypassed. Ticket status changes lock the ticket row. Unique constraints
turn registration and asset-tag races into clean 409 responses. Tests run these
races with real threads.

**The database enforces what it can.** Value ranges, allowed states, uniqueness
and consistency rules (a resolved ticket has a resolution time) are CHECK and
unique constraints, not only application code, and are tested directly with raw
inserts.

**Sorting is allow-listed.** Clients choose a sort field by name from a fixed
list per resource; anything else is rejected. User input never reaches an
`ORDER BY` clause, and search terms are escaped before `LIKE`.

**Errors have one shape.** Services raise domain exceptions; one place converts
them, validation errors, HTTP errors and unexpected failures into the same JSON
envelope with a request id. Unexpected failures are logged with a traceback and
answered with a generic message.

**Synchronous by design.** Endpoints are plain functions that FastAPI runs in a
thread pool. Model inference is CPU-bound and the database driver is used in
blocking mode, so `async` handlers would add complexity without throughput.

### Test database

API tests run against `<POSTGRES_DB>_test`, created at the start of the test
session by running the real Alembic migrations, and dropped at the end. Each test
starts from empty tables. Requests go through the complete application with real
commits and the real trained models; nothing is mocked except where a test
deliberately injects a failure.

## The dashboard (`frontend/`)

A Next.js App Router application rendered in the browser. Page shells are
prerendered, and all data is fetched from the API on the client with the user's
token. There is no server-side data access and no backend-for-frontend: the
dashboard is one more API client and has exactly the permissions of the signed-in
user.

| Layer | Location | Responsibility |
|---|---|---|
| Pages | `src/app/(dashboard)/*`, `src/app/login` | Layout and composition; one file per route |
| Components | `src/components/` | Charts, status badges, states (loading, empty, error), forms, shell |
| Data | `src/lib/api/` | Typed client, error model, TanStack Query hooks and cache keys |
| Session | `src/lib/auth.tsx` | Token lifecycle, role checks, route guard input |
| Live | `src/lib/live.tsx`, `src/lib/live-store.ts` | WebSocket connection, reading store, event feed, cache invalidation |

### Design decisions

- **Types come from the API.** `scripts/export_openapi.py` writes the OpenAPI
  schema without a database, and `openapi-typescript` generates
  `schema.d.ts`. Changing a response shape in the backend therefore breaks the
  dashboard's type check, not the running page.
- **One WebSocket, two kinds of message.** `/ws/events?readings=true` carries
  events and (opt-in) every accepted reading. Readings go to an external store
  read through `useSyncExternalStore`, one subscription per machine, so a fleet
  of streaming machines does not re-render pages that do not show them. Events
  mark the affected query keys stale, batched to at most one refetch per key
  every 1.5 seconds. The dashboard never polls for data the socket delivers.
- **Reconnection assumes messages were lost.** After any reconnect every query
  is refetched, because the API does not replay readings. Backoff is
  exponential with jitter, capped at 30 seconds. A ping every 20 seconds and a
  45-second silence limit detect half-open connections that the browser would
  otherwise report as open.
- **The route guard is the only place that navigates on sign-out.** Session end
  reasons (`logout`, `expired`, `unauthorized`) are state, and the guard turns
  them into one redirect. Two components racing to navigate would lose the
  reason or the return path.
- **Honesty is enforced in the UI too.** Empty states never show zeros that
  imply measurement. The fleet health index is labelled as derived from risk
  tiers. Model metrics are labelled as test-split metrics. Simulated readings
  carry a source tag.
- **Accessibility.** Charts are `figure` elements with text labels, status is
  never shown by colour alone, every control has an accessible name, and motion
  respects `prefers-reduced-motion`. The end-to-end tests locate elements by
  role and name, so a regression in labelling fails a test.

## Maintenance automation (`automation/`, `services/automation.py`)

n8n Community Edition runs the workflows, and the API remains the system of
record. The API decides *what happened* (events, from model results and sensor
limits). n8n decides *what to do about it*, following a policy the API serves.
Every change goes back through the API, so the audit trail, permissions and
constraints that protect manual changes also protect automatic ones. Full
guide: [AUTOMATION.md](AUTOMATION.md).

| Piece | Location | Responsibility |
|---|---|---|
| Outbox | `automation_outbox` table, `before_flush` hook | Queue configured events in the transaction that stores them |
| Dispatcher | `OutboxDispatcher`, an asyncio task in the API lifespan | Signed delivery to n8n; backoff, dead-lettering, wake on commit |
| Automation API | `api/routes/automation.py` | Key-authenticated, idempotent use cases for n8n; monitoring for people |
| Runs | `automation_runs` table | One row per idempotency key: outcome, attempts, notified flag |
| Planner | `AutomationService.plan_maintenance` | Risk-based scheduling from risk, RUL, criticality, existing work, workload |
| Workflows | `automation/n8n/workflows/*.json` (generated by `build_workflows.py`) | Verify, validate, decide, act, notify; scheduled reminders, summaries, reports, planning |

### Design decisions

- **Transactional outbox instead of calling n8n from the request.** A
  webhook call inside the request would either slow it down or be lost when
  n8n is down. Written in the same transaction, an event exists exactly when
  its outbox row exists, and delivery is retried until it succeeds.
- **Idempotency in the API, not in n8n.** Delivery is at least once, and n8n
  retries its own steps. The API keys every write and stores its result, and
  it locks the machine row before inserting the run so concurrent redeliveries
  serialise instead of deadlocking. Partial unique indexes (one live automatic
  ticket, one active automated schedule of each kind per machine) are the
  last line of defence.
- **n8n re-reads the stored results.** The event names the assessment, and
  n8n fetches it. The decision cannot be steered by a forged or stale risk
  level in the body, and the signature is not the only safeguard.
- **Ticket ownership is a setting.** In `api` mode the API opens tickets as
  before. In `n8n` mode it opens none, so the two never compete.
- **Workflows are generated.** Hand-maintaining seven n8n JSON files would let
  the shared parts drift (signature checks, retry settings, error routing). A
  small generator keeps them identical, and a `--check` keeps the committed
  JSON honest.
- **Planning logic lives in the API.** It is deterministic, unit-tested and
  uses the same data as everything else. n8n schedules it and announces the
  result.

## Infrastructure

`docker-compose.yml` defines PostgreSQL 17. The `automation` profile adds n8n
Community Edition and the local notification sink. Services are added when a
phase needs them, not before.

- **No default credentials.** User, password, and database name must be set in
  `.env`; Compose stops with a clear message if they are not.
- **Loopback only.** The port is published on `127.0.0.1`, so the database is
  not reachable from the local network.
- **Health check over TCP.** The check uses `pg_isready -h 127.0.0.1`. During
  first start the image runs a temporary server on a Unix socket for
  initialisation; checking over TCP keeps the container "starting" until the
  real server accepts connections, so `--wait` does not return early.
- **Named volume** `postgres_data` keeps data across restarts.
- **`no-new-privileges`** is set on the container.
- **n8n** (`automation` profile): an official image pinned to a version. It
  stores SQLite data in the `n8n_data` volume and is published on loopback.
  The owner account comes from `.env` and the public API is disabled. It
  imports the repository's workflows at start. A health check waits for
  `/healthz/readiness`.

This is a development configuration. A production deployment additionally needs
TLS, secrets management, backups, and a non-superuser application role.

## Configuration

Configuration comes from environment variables, optionally via the root `.env`
file. `.env` is git-ignored; `.env.example` documents every variable and is the
only configuration file committed. A test fails if `docker-compose.yml` uses a
variable that `.env.example` does not document.

ML tooling settings use the `PDM_` prefix and API settings the `PDM_API_` prefix.
Both are validated on load (`predmaint.config.Settings`,
`predmaint_api.config.ApiSettings`), so a bad value fails at startup with a clear
message. The API reads its database connection from the same `POSTGRES_*`
variables as Docker Compose, and refuses to start without a signing key of at
least 32 characters. Tests fail if either service uses a variable that
`.env.example` does not document.

## Quality gates

`scripts/check.py` runs, in order: `ruff format --check`, `ruff check`,
`mypy --strict`, and `pytest` with coverage. All four must pass before a phase
is considered complete.

| Kind | Location | Needs |
|---|---|---|
| Unit | `tests/ml/` | Nothing external; no network |
| Real datasets | `tests/integration/test_real_datasets.py` | Downloaded datasets |
| Database | `tests/integration/test_postgres.py` | Running PostgreSQL |
| API | `tests/backend/` | Running PostgreSQL; trained models for inference tests |
| Repository | `tests/integration/test_repository.py` | Git and Docker CLIs |

Download behaviour (resume, retries, dropped connections, checksum failures) is
tested against a scripted in-process HTTP server, which exercises the real
client code without depending on the network.

## Open items

- Turning due maintenance schedules into tickets automatically (they are
  reminded about).
- A shared store for rate limits and token revocation, and an external
  broker for live events, needed once the API runs as more than one process.
- CI configuration (no Git remote is configured yet).
- Authentication for MLflow and the metrics endpoint beyond loopback-only
  publishing (both have none of their own).

## Deployment and observability

The whole system runs from `docker-compose.yml` (details and commands in
[DOCKER_SETUP.md](DOCKER_SETUP.md)): locally built images for the backend
(Python 3.11, CPU PyTorch, non-root) and the frontend (Next.js standalone,
non-root), the official PostgreSQL, n8n, MLflow (plus a PostgreSQL driver),
Prometheus and Grafana images. Start-up order is enforced by health checks: a
one-shot `migrate` container applies Alembic migrations before the API starts.
PostgreSQL and Prometheus are internal; browser-facing ports are published on
127.0.0.1 only.

Decisions:

* **No Redis.** The API is a single process; its event hub, rate limiter and
  outbox dispatcher are in-process and the outbox is in PostgreSQL. A broker or
  shared cache only becomes necessary with several API replicas.
* **Models on the host.** `ml/artifacts`, `datasets` and `reports` are bind
  mounts, so the CLI and the containerised API share one registry and one
  `lifecycle.json`; images stay free of data.
* **Metrics from where the work happens.** `GET /metrics` exports request,
  ingestion, inference and delivery counters recorded in the code paths that do
  the work, plus state read from PostgreSQL at scrape time (database
  availability, outbox backlog, open tickets, events, drift status, retraining
  runs). Route labels are templates to keep cardinality bounded.
