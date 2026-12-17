# Running the complete system with Docker Compose

Everything (dashboard, API with the ML engine, PostgreSQL, n8n, MLflow,
Prometheus and Grafana) runs from one `docker-compose.yml`. The commands below
are for **Windows PowerShell** with Docker Desktop; they work the same in any
shell (`.\scripts\stack.ps1 <command>` only wraps plain `docker compose`
commands and prints each one).

## Architecture

```
 browser ──► frontend (Next.js, :3000) ─┐ (the browser calls the API directly)
         └─► backend  (FastAPI, :8000) ◄┘
                │  ▲      │   ▲ signed webhooks / automation API
                │  │      ▼   │
                │  │     n8n (:5678) ──► mock-sink (:8025, Telegram + SMTP stand-in)
                ▼  │
           postgres (internal) ◄── mlflow (:5000, `mlflow` database + artifact volume)
                ▲
 grafana (:3001) ──► prometheus (internal) ──scrapes──► backend /metrics, n8n /metrics

 migrate: one-shot Alembic container; simulator: optional (profile "simulator")
```

| Service | Image | Port (127.0.0.1) | State | Memory limit |
|---|---|---|---|---|
| `frontend` | `predmaint/frontend:local` (built, Node 24 standalone) | 3000 | none | 512 MB |
| `backend` | `predmaint/backend:local` (built, Python 3.11, CPU PyTorch) | 8000 | bind mounts `ml/artifacts`, `datasets`, `reports` | 4 GB |
| `migrate` | same as backend, runs `predmaint-api migrate upgrade` and exits | none | none | 512 MB |
| `postgres` | `postgres:17-alpine` | **not published** | volume `postgres_data` | 1 GB |
| `n8n` | `docker.n8n.io/n8nio/n8n:2.47.7` | 5678 | volume `n8n_data` | 1 GB |
| `mock-sink` | `predmaint/mock-sink:local` | 8025 | in memory | 128 MB |
| `mlflow` | `predmaint/mlflow:3.17.2` (official image + psycopg2) | 5000 | `mlflow` database, volume `mlflow_artifacts` | 1 GB |
| `prometheus` | `prom/prometheus:v3.15.1` | **not published** | volume `prometheus_data` (15 days, ≤ 1 GB) | 512 MB |
| `grafana` | `grafana/grafana:13.2.5` | 3001 | volume `grafana_data` | 512 MB |
| `simulator` | same as backend (profile `simulator`) | none | none | 1 GB |

Why there is no Redis: the API runs as a single process. Its live event hub,
rate limiter and outbox dispatcher are in-process and the outbox lives in
PostgreSQL, so nothing needs a shared cache or broker. Redis would only be
needed to run several API replicas.

**Start-up order** is enforced with health checks and dependency conditions,
never with sleeps: `postgres` healthy → `migrate` exits 0 → `backend` healthy
(`/api/v1/health/ready`: database reachable and every production model
present) → `frontend`. `mlflow` waits for `postgres`, `n8n` for `mock-sink`,
`grafana` for `prometheus`. Only `migrate` ever runs migrations, once, before
the API starts.

**Hardening**: every image runs as an unprivileged user (`predmaint` uid 10001,
`node`, `mlflow`, `nobody`, `grafana`); `no-new-privileges`; memory limits;
log rotation (3 × 10 MB per container); only browser-facing ports are
published, on `127.0.0.1`. Images contain no secrets, models or data: the root
`.dockerignore` keeps `.env`, `datasets/`, `ml/artifacts/` and `reports/` out of
the build context, and configuration arrives through environment variables.

## First start

Prerequisites: Docker Desktop (WSL 2 backend), the trained models in
`ml/artifacts/registry` and the datasets in `datasets/` (Phases 2 and 3), and
[uv](https://docs.astral.sh/uv/) for the helper scripts.

```powershell
# 1. Configuration: create .env from the template and generate the secrets.
Copy-Item .env.example .env            # skip if you already have a .env
uv run python scripts/init_env.py      # fills empty secrets; never overwrites
#    Edit .env: set POSTGRES_PASSWORD (before the very first start), and for the
#    full automation flow: PDM_API_AUTOMATION_ENABLED=true, PDM_API_AUTOMATION_TICKET_MODE=n8n.

# 2. Build and start.
docker compose build
docker compose up -d --wait            # returns when every service is healthy

# 3. Create the first administrator (prompts for a password). Self-registration is
#    off in the Docker stack (PDM_API_ALLOW_REGISTRATION=false): admins create accounts.
docker compose run --rm -it backend predmaint-api create-admin --email you@example.com --name "Your Name"

# 4. Optional: stream simulated machines (set PDM_SIM_EMAIL / PDM_SIM_PASSWORD in .env).
docker compose --profile simulator up -d simulator
```

| What | URL | Sign in with |
|---|---|---|
| Dashboard | http://localhost:3000 | the admin you created |
| API docs | http://localhost:8000/docs | (bearer token from the dashboard login) |
| Grafana | http://localhost:3001 | `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` |
| n8n | http://localhost:5678 | `N8N_OWNER_EMAIL` / `N8N_OWNER_PASSWORD` |
| MLflow | http://localhost:5000 | none (loopback only) |
| Notifications sent (dev) | http://localhost:8025/_messages | none |

## Everyday commands (PowerShell)

| Task | Command | Helper |
|---|---|---|
| Build every image | `docker compose build` | `.\scripts\stack.ps1 build` |
| Start everything | `docker compose up -d --wait` | `.\scripts\stack.ps1 up` |
| Status and health | `docker compose ps --all` | `.\scripts\stack.ps1 status` |
| Follow logs (all / one) | `docker compose logs -f --tail 200 backend` | `.\scripts\stack.ps1 logs backend` |
| Stop (data kept) | `docker compose --profile simulator down` | `.\scripts\stack.ps1 down` |
| Run migrations | `docker compose run --rm migrate` | `.\scripts\stack.ps1 migrate` |
| Rebuild one service | `docker compose build frontend; docker compose up -d --no-deps --wait frontend` | `.\scripts\stack.ps1 rebuild frontend` |
| Start the simulator | `docker compose --profile simulator up -d simulator` | `.\scripts\stack.ps1 simulate` |
| Run the test suites | see [Testing](#testing) | `.\scripts\stack.ps1 test` |
| Reset development data | `docker compose --profile simulator down --volumes` | `.\scripts\stack.ps1 reset` (asks to type RESET) |

`reset` deletes the container volumes (database, n8n, MLflow, Prometheus,
Grafana). It never touches the trained models, datasets or reports on disk.
After a reset, start again and create the administrator again.

The dashboard's API address is compiled in at build time: after changing
`PUBLIC_API_URL`, run `docker compose build frontend`.

## Data and persistence

* **PostgreSQL** (`postgres_data`): application data, and MLflow's `mlflow`
  database (runs, metrics, registered models).
* **n8n** (`n8n_data`): owner account, encrypted credentials, workflows,
  execution history. Workflows are re-imported from `automation/n8n/workflows`
  at start (the repository is the source of truth).
* **MLflow artifacts** (`mlflow_artifacts`): logged bundles and figures.
* **Prometheus** (`prometheus_data`, 15 days) and **Grafana** (`grafana_data`).
* **Models and datasets** stay on the host (`ml/artifacts`, `datasets`,
  `reports`, bind-mounted into the backend), so the CLI on the host and the API
  in the container share one model registry and one `lifecycle.json`.

`docker compose down` (without `--volumes`) and container restarts keep all of it.

## Observability

Prometheus scrapes the API's `/metrics` and n8n's `/metrics` every 15 s.
Grafana opens on the provisioned **PredMaint - System overview** dashboard:

| Area | Metrics |
|---|---|
| Backend and database health | `up{job="predmaint-backend"}`, `predmaint_database_up` (scrape-time query) |
| API latency and errors | `predmaint_http_request_duration_seconds` (histogram by route template), `predmaint_http_requests_total` (by route, method, status) |
| Sensor ingestion | `predmaint_readings_stored_total` (by machine profile and declared source) |
| Prediction processing | `predmaint_inferences_total` (by kind and result), `predmaint_inference_duration_seconds`, `predmaint_machines_by_risk` |
| Automation | `predmaint_automation_deliveries_total` (delivered/retry/dead), `predmaint_automation_outbox` (backlog by status), `predmaint_automation_runs_total` (by workflow and status), `predmaint_open_tickets`, `predmaint_machine_events_total` |
| MLOps | `predmaint_drift_status` (per model), `predmaint_retraining_runs_total` |

Counters and histograms describe the API process since it started; the
database-derived series are read from PostgreSQL at each scrape. Route labels
are templates (`/api/v1/machines/{machine_id}`), never raw paths. Every
container's logs (JSON lines from the API, with request ids) are available with
`docker compose logs`.

## Testing

```powershell
# Python suites (unit, integration, regression) on the host, against the dev database:
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --wait postgres
uv run python scripts/check.py          # format, lint, types, tests

# Frontend:
cd frontend; npm run typecheck; npm run lint; npm test; cd ..

# End-to-end against the running containers (sensor -> prediction -> n8n -> ticket -> notification -> dashboard):
uv run python scripts/e2e_stack.py
```

`docker-compose.dev.yml` only publishes PostgreSQL on 127.0.0.1:5432 for
host-side tools; the normal stack keeps the database internal.

## Resource requirements

Measured with `docker stats` on the development laptop (Windows 11, Docker
Desktop with WSL 2) with every service idle and the models loaded: about
2.2 GB of RAM in total (backend 0.4-0.5 GB, n8n 0.5-0.6 GB, MLflow 0.4 GB,
Grafana 0.35 GB, frontend 0.1 GB, the rest below 0.1 GB each). A retraining
run inside the backend uses more (its limit is 4 GB). Allow Docker Desktop at
least **6 GB of memory** and **4 CPUs**, and about **15 GB of disk** for
images (backend ≈ 2.4 GB on disk, MLflow 1.3 GB, n8n 1.9 GB, Grafana 1.9 GB),
volumes, models and datasets. Latency and throughput measurements are in
[TESTING.md](TESTING.md#performance-measurements).

## Troubleshooting

* **`backend` stays unhealthy**: `docker compose logs backend`. The readiness
  check fails if the database is unreachable or a production model is missing
  in `ml/artifacts/registry` (train with `uv run predmaint-train all`).
* **`n8n` exits at start**: a secret is missing or too short; the log names it.
  Run `uv run python scripts/init_env.py`.
* **`grafana` exits at start**: `GRAFANA_ADMIN_PASSWORD` is empty.
* **Port already in use**: an API or `npm run dev` started on the host. Stop it,
  or change `API_PORT` / `FRONTEND_PORT` in `.env`.
