# Autonomous Predictive Maintenance & Failure Prevention System

An end-to-end predictive maintenance platform that runs on one machine: it
ingests sensor readings in real time, predicts machine failures and the
remaining useful life of engines with trained models, detects abnormal
operation, opens and schedules maintenance work automatically, notifies the
team, and manages its own models (experiment tracking, acceptance-gated
promotion, rollback, drift monitoring and retraining).

Everything is open source and runs locally with Docker Compose. The models are
trained on public **synthetic and simulated** datasets and the live machines
are **simulated**; this is a complete, tested reference implementation, not a
system validated on real plant equipment (see [Limitations](#18-limitations)).

![Overview dashboard](docs/screenshots/overview.png)

## Contents

1. [Project overview](#1-project-overview) · 2. [Problem statement](#2-problem-statement) · 3. [Features](#3-features) · 4. [Architecture](#4-system-architecture) · 5. [Technology stack](#5-technology-stack) · 6. [Datasets](#6-datasets-and-licenses) · 7. [ML methodology](#7-ml-models-and-evaluation-methodology) · 8. [Results](#8-model-evaluation-results) · 9. [Database](#9-database-architecture) · 10. [API](#10-api) · 11. [Automation](#11-automation-workflows) · 12. [MLOps](#12-mlops-architecture) · 13. [Installation](#13-installation) · 14. [Docker](#14-docker-setup) · 15. [Configuration](#15-environment-configuration) · 16. [Testing](#16-testing) · 17. [Screenshots](#17-screenshots) · 18. [Limitations](#18-limitations) · 19. [Future improvements](#19-future-improvements)

## 1. Project overview

| Layer | What it does |
|---|---|
| Data | Downloads and checksum-verifies AI4I 2020 and NASA C-MAPSS, validates them, and builds versioned, leakage-checked training datasets |
| Models | Failure classifier (random forest / XGBoost / logistic regression compared), Isolation Forest anomaly detector, RUL models (random forest / XGBoost / PyTorch LSTM per C-MAPSS subset), with SHAP explanations |
| Backend | FastAPI + PostgreSQL: auth and roles, machines, real-time WebSocket ingestion, inference, health assessments, events, maintenance tickets and schedules, audit log, automation and MLOps APIs, Prometheus metrics |
| Dashboard | Next.js: fleet overview, machine detail with live charts, predictions, RUL, anomalies, maintenance, analytics, MLOps, settings |
| Automation | n8n workflows: risk-based tickets and inspections, notifications (Telegram, e-mail), reminders, daily and weekly reports, risk-based scheduling |
| MLOps | MLflow tracking and model registry, lifecycle with acceptance gate and rollback, data drift (PSI + KS), ground-truth performance, retraining pipeline |
| Operations | Docker Compose stack with health-checked start-up, Prometheus and Grafana, end-to-end test of the running system |

## 2. Problem statement

Unplanned machine failures stop production, and fixed maintenance intervals
either replace parts too early or too late. Predictive maintenance uses
sensor data to estimate how likely a failure is and how much useful life is
left, so that work is planned before a breakdown. Doing that reliably needs
more than a model: data has to arrive and be checked continuously, predictions
must be explainable and turned into concrete work without duplicates, people
have to be told, and models must be monitored and replaced safely when the
data changes. This project implements that whole loop.

## 3. Features

* **Real-time ingestion** over WebSocket (and REST) with validation,
  idempotent sequence numbers, sensor-limit monitoring and change detection
  that triggers inference only when it is useful.
* **Failure prediction** with probability, risk level and top contributing
  factors; **anomaly detection** of unusual operating states; **remaining
  useful life** in cycles for engines, with training-range warnings.
* **Health assessments** combining the models into one risk level; events on
  every change of state (risk crossings, anomalies, limit alarms).
* **Maintenance workflow**: tickets with status, priority, assignment, due
  dates, activity log and audit trail; schedules, including recurring ones.
* **Automation (n8n)**: risk policy (monitor / inspect / ticket / critical
  ticket), exactly-once tickets per event, notifications, reminders, reports,
  scheduling that respects engineer workload; signed webhooks and retries.
* **Live dashboard** with charts updated without reloading, role-aware UI,
  light and dark themes, responsive layouts.
* **MLOps**: every training logged to MLflow; promotion only after passing a
  candidate-versus-production evaluation; rollback; drift reports; live
  performance only where ground truth exists; retraining from validated
  labelled data, never from unlabelled readings.
* **Operations**: one `docker compose up`, health-checked start-up, Grafana
  dashboard on real metrics, secrets only in `.env`, log redaction of tokens.

## 4. System architecture

```mermaid
flowchart LR
    SIM["Simulator / sensors"] -->|WebSocket, REST| API["Backend<br/>FastAPI + ML engine"]
    UI["Dashboard<br/>Next.js"] <-->|REST + live WebSocket| API
    API <--> PG[("PostgreSQL")]
    API -->|signed webhooks| N8N["n8n"]
    N8N -->|automation API| API
    N8N --> NOTIFY["Telegram / e-mail<br/>(mock sink in dev)"]
    API --> REG[("Model registry<br/>checksummed bundles")]
    API --> MLF["MLflow"]
    PROM["Prometheus"] -->|scrape /metrics| API
    GRAF["Grafana"] --> PROM
```

The backend is a single process: one in-process event hub, rate limiter and
outbox dispatcher, with the outbox in PostgreSQL (so no Redis or broker is
needed). Models are loaded from a local, checksum-verified registry, so
inference never depends on MLflow being up. Full description with sequence
and lifecycle diagrams: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## 5. Technology stack

| Area | Technology (version used) |
|---|---|
| ML | Python 3.11, scikit-learn 1.9, XGBoost 3.2, PyTorch 2.14, SHAP 0.51, pandas 3.1, NumPy 2.4 |
| Backend | FastAPI 0.162, Uvicorn 0.54, SQLAlchemy 2.1, Alembic 1.20, Pydantic 2.14, psycopg 3.3, Argon2id, PyJWT |
| Database | PostgreSQL 17 |
| Frontend | Next.js 16.4, React 19.3, TypeScript 5, Tailwind CSS 4, TanStack Query 5, Recharts 3, React Hook Form + Zod |
| Automation | n8n Community Edition 2.47 (self-hosted) |
| MLOps | MLflow 3.17 (PostgreSQL backend, artifact volume) |
| Observability | Prometheus 3.15, Grafana 13.2, prometheus-client |
| Tooling | uv workspace, Ruff, mypy (strict), pytest, Vitest, Playwright, Docker Compose |

## 6. Datasets and licenses

| Dataset | Content | License | Used for |
|---|---|---|---|
| [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601) (UCI) | 10,000 synthetic milling observations, 5 sensors, failure label and 5 failure modes | CC BY 4.0 | failure classification, anomaly detection |
| [NASA C-MAPSS](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) (NASA PCoE) | simulated turbofan run-to-failure trajectories, 4 subsets, 21 sensors, 3 settings | no license file; NASA public data | remaining useful life |
| FEMTO-ST PRONOSTIA bearings (optional) | accelerated bearing degradation | no license file | inventoried, not used by the models |

Downloads are verified against pinned SHA-256 checksums and recorded in a
manifest. Data files are not committed. Details, columns and caveats:
[docs/DATASETS.md](docs/DATASETS.md).

## 7. ML models and evaluation methodology

* **Splits**: AI4I stratified by failure × product type (70/15/15); C-MAPSS by
  engine (80/20 of the training engines) with the official test set held out.
  Preprocessing is fitted on training data only; identifiers and labels are
  blocked from the features by a check that fails the build.
* **Selection on validation, reporting on test**: PR-AUC for the rare failure
  class (accuracy is never used: the majority baseline is already 96.6 %), RMSE
  for RUL. Decision thresholds are tuned on validation.
* **Versioning**: every dataset and model bundle is content-addressed (hash of
  raw-file checksums and configuration) and every file is SHA-256 verified
  before it is loaded.

Full methodology, leakage controls and their recorded evidence:
[docs/ML_METHODOLOGY.md](docs/ML_METHODOLOGY.md).

## 8. Model evaluation results

Production models, measured on held-out data and recorded in each bundle.

**Failure classification** (AI4I test split: 1,500 observations, 51 failures; bundle `a68f9aa2a4f1`):

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.4727 | 0.5938 | 0.9574 | 0.4366 | 0.6078 | 0.5082 |
| **Random forest (served)** | **0.9226** | **0.8577** | 0.9708 | **0.9268** | **0.7451** | **0.8261** |
| XGBoost | 0.9125 | 0.8333 | 0.9736 | 0.8043 | 0.7255 | 0.7629 |

Served model: 38 of 51 test failures detected, 3 false alarms among 1,449
healthy observations. Anomaly detector: AUROC 0.857 against failure labels,
failure rate 6.4 × higher among flagged observations.

**Remaining useful life** (official C-MAPSS test engines, last observed cycle, true RUL capped at 125 cycles):

| Subset | Served model | RMSE (cycles) | MAE (cycles) | R² | Test engines |
|---|---|---|---|---|---|
| FD001 | LSTM | 14.63 | 10.84 | 0.867 | 100 |
| FD002 | XGBoost | 15.13 | 10.96 | 0.876 | 259 |
| FD003 | LSTM | 14.37 | 10.83 | 0.865 | 100 |
| FD004 | LSTM | 15.33 | 11.05 | 0.873 | 248 |

All results are on synthetic/simulated benchmark data. Per-family comparisons
and explainability: [docs/MODELS.md](docs/MODELS.md).

## 9. Database architecture

PostgreSQL 17, schema managed by Alembic (4 migrations, verified up/down in
tests and checked against the ORM models for drift).

```mermaid
erDiagram
    machine_types ||--o{ machines : classifies
    machines ||--o{ sensor_readings : records
    machines ||--o{ machine_health_assessments : has
    machine_health_assessments ||--o| failure_predictions : includes
    machine_health_assessments ||--o| anomaly_events : includes
    machine_health_assessments ||--o| rul_predictions : includes
    model_versions ||--o{ failure_predictions : produced
    machines ||--o{ machine_events : emits
    machine_events ||--o| automation_outbox : queued
    machines ||--o{ maintenance_tickets : needs
    maintenance_tickets ||--o{ maintenance_activities : logs
    machines ||--o{ maintenance_schedules : planned
    machines ||--o{ automation_runs : acted_on
    failure_predictions ||--o| prediction_outcomes : ground_truth
    users ||--o{ maintenance_tickets : assigned
```

Also: `machine_monitor_states` (streaming state), `notifications`,
`audit_logs`, `drift_reports`, `drift_baselines`, `retraining_runs`, `users`.
JSONB holds sensor values (the sensor set differs by machine type); partial
unique indexes enforce one active automatic ticket per machine, one active
model per task and one running retraining per task.

## 10. API

94 HTTP operations under `/api/v1`, two WebSockets (`/ws/ingest`,
`/ws/events`), and `/metrics`. Interactive docs at http://localhost:8000/docs.
Roles: viewer < engineer < admin, enforced by the API. Reference and
conventions: [docs/API.md](docs/API.md); streaming protocol:
[docs/STREAMING.md](docs/STREAMING.md).

```powershell
$token = (Invoke-RestMethod -Method Post http://localhost:8000/api/v1/auth/login `
  -Body @{ username = "you@example.com"; password = "..." }).access_token
Invoke-RestMethod http://localhost:8000/api/v1/dashboard/summary -Headers @{ Authorization = "Bearer $token" }
```

## 11. Automation workflows

| Workflow | Trigger | Does |
|---|---|---|
| Machine risk event | signed webhook from the API | applies the risk policy: monitor, inspection, ticket, or critical ticket with immediate alert; exactly once per event |
| Send notification | called by the others | Telegram and/or e-mail with retries |
| Error handler | any workflow failure | records and alerts |
| Maintenance reminders | hourly | reminds about tickets and schedules due within 24 h, once per due date |
| Daily health summary | 07:00 | fleet summary from real data |
| Weekly maintenance report | Monday 08:00 | weekly tables |
| Risk-based scheduling | every 6 h | plans inspections from risk, RUL, criticality and engineer workload, without duplicates |

Example: a simulated machine overheating → critical failure probability → the
API stores the event and an outbox row in one transaction → n8n receives the
signed event → one critical ticket is assigned to the least-loaded engineer →
Telegram and e-mail alerts (measured end to end: about 2 seconds). Details:
[docs/AUTOMATION.md](docs/AUTOMATION.md).

## 12. MLOps architecture

```mermaid
flowchart LR
    T["Train candidate<br/>(from production config<br/>+ validated labels)"] --> R["Registry bundle<br/>+ MLflow run"]
    R --> G{"Acceptance gate<br/>vs production"}
    G -->|fail| K["Rejected<br/>production kept"]
    G -->|pass| P["Promote<br/>(admin or policy)"]
    P --> S["Serving<br/>(hot swap)"]
    S --> D["Drift + ground-truth<br/>monitoring"]
    D -->|labels + drift| T
    S -->|problem| RB["Rollback to an<br/>earlier production version"]
```

Experiments in MLflow: failure classification, anomaly detection, RUL
regression, LSTM forecasting (per-epoch curves), model evaluation. Details:
[docs/MLOPS.md](docs/MLOPS.md) and [docs/ML_METHODOLOGY.md](docs/ML_METHODOLOGY.md).

## 13. Installation

Requirements: Docker Desktop (WSL 2 on Windows), [uv](https://docs.astral.sh/uv/)
0.12, Git; Node.js 24 only for frontend development. About 6 GB of RAM for
Docker and 15 GB of disk.

```powershell
git clone https://github.com/ranaabdulrehmannoon/Predictive-Maintenance-Failure-Prevention-System.git
cd Predictive-Maintenance-Failure-Prevention-System
uv sync                                         # Python tools (datasets, training, tests)
uv run predmaint-data download ai4i nasa_cmapss # verified downloads into datasets/raw
uv run predmaint-pipeline prepare all           # processed, leakage-checked datasets
uv run predmaint-train all                      # trained models (CPU or CUDA GPU)
uv run predmaint-mlops init                     # record them as the production baseline
```

## 14. Docker setup

```powershell
uv run python scripts/init_env.py      # create .env and generate missing secrets
docker compose build
docker compose up -d --wait            # everything healthy
docker compose run --rm -it backend predmaint-api create-admin --email you@example.com --name "Your Name"
docker compose --profile simulator up -d simulator   # optional: simulated machines
```

| Service | URL |
|---|---|
| Dashboard | http://localhost:3000 |
| API docs | http://localhost:8000/docs |
| Grafana | http://localhost:3001 |
| n8n | http://localhost:5678 |
| MLflow | http://localhost:5000 |
| Notifications (dev mock) | http://localhost:8025/_messages |

Stop with `docker compose down` (data kept). Everyday commands, persistence,
observability and troubleshooting: [docs/DOCKER_SETUP.md](docs/DOCKER_SETUP.md);
`.\scripts\stack.ps1` wraps them for PowerShell.

## 15. Environment configuration

All configuration is in `.env` (copy of [`.env.example`](.env.example), which
documents every variable). `scripts/init_env.py` fills empty secrets and never
overwrites existing ones. Groups: PostgreSQL credentials, API (`PDM_API_*`:
JWT secret, CORS, rate limits, streaming policy, automation, MLOps monitor),
ML package (`PDM_*`: MLflow URI, acceptance criteria, drift thresholds), n8n
owner and encryption key, notifications (Telegram/SMTP, mock by default),
Grafana admin, published ports. JSON-valued settings are validated at start-up
and a test parses every example in `.env.example`.

## 16. Testing

| Suite | Tests |
|---|---|
| ML (`tests/ml`) | 276 |
| Backend incl. WebSocket, API contract, database, metrics (`tests/backend`) | 257 |
| Integration incl. Docker Compose model (`tests/integration`) | 84 |
| Live automation against n8n (`tests/automation`, opt-in) | 17 |
| Frontend unit (Vitest) | 34 |
| Frontend end-to-end (Playwright) | 30 |
| Running-stack end-to-end (`scripts/e2e_stack.py`) | 26 checks |

```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --wait postgres
uv run python scripts/check.py      # format, lint, types, tests with coverage
uv run python scripts/e2e_stack.py  # against the running Docker stack
```

Last full Python run: 612 passed, 91 % coverage. Measured latencies,
throughput and resource use with their test conditions:
[docs/TESTING.md](docs/TESTING.md).

## 17. Screenshots

| | |
|---|---|
| ![Machines](docs/screenshots/machines.png) Machine list | ![CNC machine](docs/screenshots/machine-cnc.png) Machine detail with live charts |
| ![Engine](docs/screenshots/machine-engine.png) Engine with RUL history | ![Predictions](docs/screenshots/predictions.png) Failure predictions |
| ![Anomalies](docs/screenshots/anomalies.png) Anomalies | ![Maintenance](docs/screenshots/maintenance.png) Maintenance tickets |
| ![Analytics](docs/screenshots/analytics.png) Analytics | ![MLOps](docs/screenshots/mlops.png) MLOps |

Captured from the running Docker stack with simulated machines
(`frontend/scripts/capture.mjs`).

## 18. Limitations

* **Synthetic and simulated data.** AI4I 2020 is generated from a process
  model and C-MAPSS from an engine simulator; the live machines are simulated.
  Model metrics describe these benchmarks, not real equipment. No industrial
  validation has been done.
* **Domain gap.** The simulated CNC machines are a separate generator using
  AI4I's variables; the classifier trained on AI4I is applied to them, and its
  outputs on simulated streams demonstrate the pipeline, not accuracy.
* **Point estimates.** No calibrated uncertainty intervals; RUL error is about
  14-15 cycles RMSE on the benchmark, and the automation never treats RUL as a
  failure date.
* **Single API process.** Live events, rate limits and the outbox dispatcher
  are in-process; horizontal scaling would need a shared broker and store.
  Retraining runs inside the API process (predictions keep being served, as
  tested, but share its CPU and memory).
* **Local security posture.** Ports are published on 127.0.0.1 only; MLflow and
  `/metrics` have no authentication of their own; no TLS, SSO or secrets vault.
  A security review was done for this phase, not a formal audit or
  certification.
* **Development notifications** go to a local mock unless real Telegram/SMTP
  credentials are configured.
* **Performance figures** come from one Windows laptop under Docker Desktop;
  they are not load tests.

## 19. Future improvements

* Real sensor integration (OPC UA / MQTT) and evaluation on real failure data.
* Calibrated uncertainty for failure probability and RUL (conformal intervals).
* Multi-process deployment: Redis or NATS for live events and rate limits,
  separate worker for retraining, Kubernetes only if scale requires it.
* SSO/OIDC, TLS termination, authenticated MLflow and metrics, secret store.
* CI pipeline running the test suites and the Docker end-to-end check.
* Turning due maintenance schedules into tickets automatically; spare-parts
  and cost-aware scheduling.

## Repository structure

```
ml/                 predmaint: datasets, features, models, registry, inference, mlops
backend/            predmaint_api: FastAPI app, services, migrations, Dockerfile
frontend/           Next.js dashboard, Vitest + Playwright tests, Dockerfile
automation/         n8n workflows (generated), entrypoint, mock notification sink
infrastructure/     MLflow image, Prometheus config, Grafana provisioning + dashboard
scripts/            check, init_env, e2e_stack, benchmark, stack.ps1, OpenAPI export
tests/              ml, backend, integration, automation (live)
docs/               architecture, API, datasets, ML methodology, models, MLOps,
                    automation, streaming, Docker setup, testing, screenshots
datasets/, ml/artifacts/, reports/   data, models and generated reports (git-ignored)
```

## License and data attribution

The code in this repository is the author's portfolio project. AI4I 2020 is
© its authors under CC BY 4.0 (Matzka, 2020); C-MAPSS is NASA public data
(Saxena et al., 2008). n8n is used under its Sustainable Use License
(self-hosted, internal use).
