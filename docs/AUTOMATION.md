# Maintenance automation (n8n)

The automation layer turns model results into maintenance actions. When a
machine's condition changes, the API delivers a signed event to a self-hosted
**n8n Community Edition** instance. n8n reads the stored results back from the
API, applies the configured risk policy, and acts only through the API:

- it opens or escalates tickets and assigns them to an engineer
- it recommends inspections
- it plans maintenance
- it sends Telegram and e-mail notifications

On a timer, it also sends reminders, a daily health summary, a weekly
maintenance report, and runs the risk-based planner.

Everything runs locally in Docker. No paid service is needed, and for testing
no real Telegram or SMTP account is needed either.

- [How it fits together](#how-it-fits-together)
- [Setting it up](#setting-it-up)
- [The risk policy](#the-risk-policy)
- [Workflows](#workflows)
- [Reliability: retries, idempotency, deduplication](#reliability-retries-idempotency-deduplication)
- [Security](#security)
- [Automation API](#automation-api)
- [Notifications: Telegram, e-mail and the mock sink](#notifications-telegram-e-mail-and-the-mock-sink)
- [Operating it](#operating-it)
- [Testing](#testing)
- [Limitations](#limitations)

## How it fits together

```
 sensor stream / API         PredMaint API (FastAPI)                        n8n (Docker)
 ────────────────────►  model assessment ─► machine event ──┐
                                                            │ same transaction
                                         automation_outbox ◄┘
                                                │ OutboxDispatcher: signed POST,
                                                │ retries with backoff
                                                ▼
                                   POST /webhook/predmaint/machine-event ─► verify signature
                                                                           validate payload
      GET /automation/policy            ◄───────────────────────────────── load policy
      GET /automation/machines/{id}/context ◄───────────────────────────── load stored results
                                                                           decide (policy)
      POST /automation/tickets | /inspections | /runs ◄─────────────────── act (idempotent)
                                                                           notify ─► Telegram / SMTP
```

1. **Transactional outbox.** When a machine event of a configured type is
   stored (see `PDM_API_AUTOMATION_EVENT_TYPES`), an `automation_outbox` row is
   written in the same database transaction. A rolled-back request announces
   nothing. A committed event is delivered eventually, even if the API process
   stops in between.
2. **Signed delivery.** A loop inside the API (`OutboxDispatcher`) posts each
   pending row to n8n. It signs every delivery with HMAC-SHA256 and retries
   failures with exponential backoff. It wakes as soon as a transaction queues
   an event, and otherwise polls every 5 seconds for retries that have come
   due.
3. **Decisions from stored data.** n8n does not trust the risk level in the
   event body. It fetches the assessment the event refers to (failure
   probability, anomaly score, RUL estimate) from the API and acts on that.
4. **Actions only through the API.** n8n holds no database access and no user
   token. It holds a single automation key that can call only the endpoints
   below, and every write it makes is idempotent and recorded as an
   `automation_runs` row.

### Who opens tickets

`PDM_API_AUTOMATION_TICKET_MODE` decides who opens tickets for risky machines,
so they are never opened twice:

| Mode | Behaviour |
|---|---|
| `api` (default) | The API opens or escalates the automatic ticket itself when an assessment or a sensor alarm calls for it. n8n still receives events, for example for notifications. |
| `n8n` | The API opens none. The n8n workflow decides from the events and the risk policy, and creates tickets through `POST /automation/tickets`. |

## Setting it up

Prerequisites: the API running on the host (port 8000) with its database, and
Docker.

1. **Secrets.** Add to `.env`. Generate each value with
   `python -c "import secrets; print(secrets.token_urlsafe(48))"`.

   ```ini
   AUTOMATION_API_KEY=<random, 32+ characters>         # n8n -> API
   AUTOMATION_WEBHOOK_SECRET=<random, 32+ characters>  # API -> n8n signatures
   N8N_ENCRYPTION_KEY=<random>                         # encrypts n8n credentials; keep it
   N8N_OWNER_EMAIL=you@example.com                     # n8n owner account
   N8N_OWNER_PASSWORD=<12+ characters>
   ```

2. **Turn on delivery in the API** (also in `.env`), then restart the API:

   ```ini
   PDM_API_AUTOMATION_ENABLED=true
   PDM_API_AUTOMATION_TICKET_MODE=n8n
   PDM_API_AUTOMATION_WEBHOOK_URL=http://127.0.0.1:5678/webhook/predmaint/machine-event
   ```

3. **Start n8n and the local notification sink:**

   ```bash
   docker compose --profile automation up -d --wait
   ```

   On every start the n8n container does three things. It sets up the owner
   account from `N8N_OWNER_*` (the password is hashed with bcrypt inside the
   container, and there is no first-visit sign-up for anyone to claim). It
   imports the SMTP credential (encrypted with `N8N_ENCRYPTION_KEY`) and the
   workflows from `automation/n8n/workflows/`. Then it publishes them. The
   health check waits for `/healthz/readiness`.

   If a secret from step 1 is missing or too short, the n8n container exits
   at once and `docker logs predictive-maintenance-n8n-1` names the variable.
   The check sits in the container rather than in `docker-compose.yml`, so
   `docker compose up -d postgres` works without any automation settings.

4. **Check it:**
   - Open http://localhost:5678 and sign in as the owner. You should see seven
     published workflows.
   - In the dashboard, open **Settings > System > Maintenance automation**: it
     should show delivery enabled and the n8n webhook configured.
   - Run `uv run python scripts/automation_trigger.py run daily-summary` and
     look at http://127.0.0.1:8025/_messages, where the summary arrives.

n8n reaches the API at `PREDMAINT_API_URL` (default
`http://host.docker.internal:8000`; the name is mapped in `docker-compose.yml`
and also works on Linux). Data lives in the `n8n_data` volume (SQLite), so
workflows, credentials, the owner and execution history survive restarts.

**License.** n8n Community Edition is distributed under the
[Sustainable Use License](https://docs.n8n.io/sustainable-use-license/). It is
free to self-host for internal business use, which is how it is used here. It
may not be resold or offered to others as a hosted service. No enterprise
features are used.

## The risk policy

Configured with `PDM_API_AUTOMATION_POLICY` (JSON). Levels and fields you
leave out keep their defaults. n8n reads the policy from
`GET /automation/policy` on every event, so a change takes effect when the API
restarts. No workflow edits are needed.

| Risk (assessed) | Default action | Ticket priority | Due | Notify | Assign |
|---|---|---|---|---|---|
| `healthy` (low) | `monitor`: record the decision only | - | - | no | - |
| `warning` (medium) | `inspection`: one-off inspection schedule | - | 7 days | no | yes, by workload |
| `high` | `ticket`: open or escalate the automatic ticket | high | 72 h | yes | yes, by workload |
| `critical` | `ticket` | critical | 24 h | yes, marked CRITICAL | yes, by workload |

Example: notify on medium risk too, and keep critical tickets due within 8 hours.

```json
{"risk": {"warning": {"action": "inspection", "inspection_due_days": 3, "notify": true},
          "critical": {"action": "ticket", "priority": "critical", "due_hours": 8, "notify": true, "assign": true}}}
```

**Which risk level is acted on.** The higher of two levels:

- **the stored risk:** the risk of the assessment the event refers to, or the
  machine's latest risk when the event has none
- **the event's floor** (`event_risk_floor`, also configurable):
  `critical_failure_predicted` implies `critical`,
  `sensor_limit_exceeded:alarm` implies `high`, and
  `sensor_limit_exceeded:warning` and `anomaly_detected` imply `warning`

Rule-based sensor alarms therefore escalate even while the models still say
healthy. Model results are never overruled downwards.

**Planning rules** (`planning` in the same JSON):

| Field | Default | Meaning |
|---|---|---|
| `window_days` | critical 1, high 3, warning 14, healthy none | Maintain within this many days of the assessment |
| `criticality_factor` | critical 0.5, high 0.75, medium 1, low 1.5 | Machine criticality (set per machine in the dashboard) scales the window |
| `cycles_per_day` | none | Engine operating cycles per day. Only when set can a predicted RUL shorten the window. |
| `rul_safety_factor` | 0.5 | Plan within this fraction of the RUL-derived time |
| `min_lead_hours` | 4 | Earliest a job is scheduled |
| `availability_horizon_days` | 7 | Workload window used to choose an engineer |

`reminder_window_hours` (default 24) sets how far ahead reminders look.

**RUL is not a failure date.** RUL is an estimate in operating cycles. Without
`cycles_per_day` it acts only through the risk level and is reported but not
converted into a date. With it, the planner aims at a fraction of the converted
time, because an estimate is not a guarantee. Every planned schedule says in
its description that its due date is a planning target, not a predicted
failure date.

## Workflows

The definitions are in `automation/n8n/workflows/*.json`, which is what n8n
imports. They are generated by `automation/n8n/build_workflows.py`, which keeps
the shared parts identical: signature checks, backend calls, retries and error
routing. To change a workflow, edit the generator, then run
`uv run python automation/n8n/build_workflows.py` and restart n8n. CI-style
check: `--check` fails if the JSON is out of date.

All workflows have these properties:

- Their error workflow is **PredMaint - Error handler**.
- Every backend call sends `X-Automation-Key` and is retried 3 times, 2 s
  apart. A call that still fails takes its error output.
- Executions are kept for 14 days (`EXECUTIONS_DATA_MAX_AGE=336` hours).

### PredMaint - Machine risk event (`10-machine-risk-event.json`)

| | |
|---|---|
| Trigger | `POST /webhook/predmaint/machine-event`, sent by the API's outbox dispatcher |
| Purpose | Act on one machine event according to the risk policy |

**Input** (`predmaint.machine_event.v1`, signed; see [Security](#security)):

```json
{
  "schema": "predmaint.machine_event.v1",
  "delivery_id": 12,
  "attempt": 1,
  "event": {"id": 115, "type": "health_changed", "severity": "critical",
            "title": "DEMO-CRIT-001: health healthy -> critical", "message": "IMMEDIATE MAINTENANCE: ...",
            "payload": {"from": "healthy", "to": "critical"},
            "health_assessment_id": 87, "sensor_reading_id": 5120, "created_at": "2026-11-14T14:27:55.508Z"},
  "machine": {"id": 9, "asset_tag": "DEMO-CRIT-001", "name": "Simulated machine DEMO-CRIT-001",
              "criticality": "medium", "current_risk_level": "critical", "is_active": true}
}
```

**Steps:**

1. **Verify signature.** A bad or missing signature, or a timestamp more than
   5 minutes off, gets `401 {status: "rejected"}`.
2. **Validate payload.** A schema violation gets `422`, listing every problem.
3. **Load policy** and **Load machine context**:
   `GET /automation/machines/{id}/context?event_id=...&assessment_id=...`.
4. **Decide action**, which computes the risk level as described in
   [The risk policy](#the-risk-policy).
5. **Route by action:**
   - **ticket:** "Unresolved ticket already covers it?" is true when an
     automatic ticket with the same or higher priority exists *and was raised
     by another event*. Then the step is recorded as `already_open` and
     nothing else happens. Otherwise **Open or escalate ticket**
     (`POST /automation/tickets`).
   - **inspection:** **Recommend inspection** (`POST /automation/inspections`).
   - **monitor**, or **ignore** (the machine is deactivated or not assessed):
     **Record decision** (`POST /automation/runs`).
6. **Prepare notification.** A notification is sent only when the action
   changed something (created, escalated, newly assigned) and that run was not
   notified before. **Send notification** calls the notification workflow, and
   **Record notification** stores the delivery result on the run (`notified`).

**Output** (HTTP response to the API):

| Status | Meaning |
|---|---|
| `200 {status: "processed", event_id, action, risk, reason}` | Handled. The API marks the delivery done. |
| `200 {status: "rejected", error}` | The backend refused permanently (4xx other than 408/425/429), so retrying cannot help. Recorded as a failed run (`machine-event:<id>:failure`). |
| `503 {status: "retry"}` | The backend was unreachable or failing after retries, or no notification channel delivered. The API redelivers later, and idempotency makes that safe. |
| `401` / `422` | Not signed correctly, or invalid. |

Alerts sent:

- **Critical failure alert:** `[CRITICAL] CRITICAL failure risk: <tag>`
- **High-risk machine notification:** `[WARNING] High risk: <tag>`

Each alert includes the model evidence, the recommended action and the new
ticket: number, priority, due time and assignee.

### PredMaint - Send notification (`00-send-notification.json`)

| | |
|---|---|
| Trigger | Called by other workflows (Execute Workflow) |
| Input | `{notification: {kind, severity: info/warning/critical, title, lines: [...], html?}}` |
| Output | `{telegram, email: sent/failed/skipped, delivered, channels_enabled, channels_sent, errors}` |

**Compose message** builds Telegram HTML (escaped, at most 4,000 characters)
and an e-mail with plain-text and HTML parts. Each channel then runs only if it
is enabled:

- **Telegram:** `POST {TELEGRAM_API_BASE_URL}/bot{TOKEN}/sendMessage`.
- **E-mail:** the n8n Send Email node, using the `PredMaint SMTP` credential.

Each channel is retried 3 times, 3 s apart, and then reports `failed` instead
of failing the caller. `delivered` is true when any enabled channel succeeded,
or when no channel is enabled (nothing to deliver).

### PredMaint - Maintenance reminders (`20-maintenance-reminders.json`)

| | |
|---|---|
| Triggers | Every hour at minute 5, or `POST /webhook/predmaint/run/reminders` (signed) |
| Steps | `POST /automation/reminders/claim`, then compose one message, then notify, then `POST /automation/reminders/confirm` |
| Output (webhook) | `200 {status: "done", workflow, execution_id}` |

It lists open tickets and active schedules due within `reminder_window_hours`,
and overdue ones (marked `OVERDUE`). Each item is reminded **once per due
date**: the claim records a run keyed `reminder:<ticket|schedule>:<id>:<due>`.
If the notification fails, the claim is confirmed as failed and offered again
on the next run. An unconfirmed claim is offered again after 15 minutes.
Changing the due date makes a new reminder.

### PredMaint - Daily health summary (`30-daily-health-summary.json`)

| | |
|---|---|
| Triggers | Daily at 07:00 (`N8N_TIMEZONE`), or `POST /webhook/predmaint/run/daily-summary` |
| Steps | `GET /automation/reports/maintenance?hours=24`, then compose, then notify, then record the run (`daily-summary:<execution>`) |

It reports:

- monitored machines by risk level (healthy, warning, high, critical, not assessed)
- new anomalies, and anomalies active now
- critical failure alerts
- open tickets by priority, overdue, opened and resolved
- machines needing attention
- the maintenance activity count

### PredMaint - Weekly maintenance report (`40-weekly-maintenance-report.json`)

| | |
|---|---|
| Triggers | Mondays at 08:00, or `POST /webhook/predmaint/run/weekly-report` |
| Steps | `GET /automation/reports/maintenance?hours=168`, then compose (HTML tables for e-mail, a summary for Telegram), then notify, then record |

The report contains:

- total monitored machines, and healthy, warning, high and critical counts
- new anomalies
- open tickets by priority, with overdue, opened and resolved counts
- machines needing attention
- the 20 most recent maintenance activities

Every figure is computed by the API from the database at request time.

### PredMaint - Risk-based maintenance scheduling (`50-risk-based-scheduling.json`)

| | |
|---|---|
| Triggers | Every 6 hours at minute 15, or `POST /webhook/predmaint/run/maintenance-plan` |
| Steps | `POST /automation/maintenance-plan {dry_run: false}`, then summarize, then notify only if jobs were created or moved, then record |

For each active, assessed machine, the backend planner computes a target date
from the risk window, the machine's criticality, and RUL where it converts to
days. Then:

- **`covered`:** an open ticket or an active schedule is already due by that
  date. It is the same job, so nothing is added.
- **`rescheduled`:** the planner's own schedule exists but is later. It is
  moved earlier.
- **`created`:** otherwise, one schedule is created. Its type is `preventive`,
  its origin `risk_plan`, and it is assigned to the least-loaded engineer.

The most urgent machines are planned first. A partial unique index allows at
most one active planner schedule per machine. Engineers can preview the plan
without saving anything: `POST /automation/maintenance-plan/preview`.

### PredMaint - Error handler (`01-error-handler.json`)

| | |
|---|---|
| Trigger | Error Trigger: any execution of the workflows above that fails unexpectedly |
| Steps | Record a failed run (`workflow-error:<workflow>:<execution>`) through the API, then notify operators: `Automation failure: <workflow>`, with the failing node and its error |

Expected failures (backend errors, notification errors) are handled inside each
workflow and do not reach this handler.

## Reliability: retries, idempotency, deduplication

**Retry policies.**

| Where | What happens |
|---|---|
| API to n8n delivery | Each failure (non-2xx, timeout, connection error) is retried after `base x 2^(attempt-1)`, capped, with plus or minus 20 % jitter. Defaults: 5 s base, 900 s cap, 10 attempts, then `dead` (an admin can retry with `POST /automation/outbox/{id}/retry`). The HTTP timeout (60 s) is longer than n8n's internal retries, so n8n answers before the API gives up. |
| n8n to API calls | 3 tries, 2 s apart. A permanent 4xx is acknowledged as rejected (no redelivery); anything else answers 503 so the API redelivers. |
| Notifications | 3 tries per channel, 3 s apart. If none delivered, the event answers 503 and is redelivered. The retry sends only the missing notification. |

**Idempotency.** Every write from n8n carries an idempotency key. A key that
already succeeded returns the stored result (`duplicate: true`) without acting
again. A key that failed is attempted again, and its attempt count is kept.
Concurrent requests with the same key are serialised: the run row is unique,
and the machine row is locked first to avoid deadlocks. The result is that the
API can redeliver an event any number of times, at once or later, and nothing
happens twice.

| Key | Used for |
|---|---|
| `machine-event:<event>:ticket` / `:inspection` / `:decision` / `:failure` | Steps of the machine event workflow |
| `reminder:<kind>:<id>:<due>` | One reminder per item per due date |
| `daily-summary:<execution>`, `weekly-report:<execution>`, `maintenance-plan:<execution>` | Scheduled runs |
| `workflow-error:<workflow>:<execution>` | Failures caught by the error handler |

**Deduplication rules.**

- **Events** are raised only when something changes: a risk
  transition, an anomaly starting or ending, a limit level moving. A machine
  that stays critical produces one event, not one per reading.
- **Tickets:** at most one unresolved automatic ticket per machine (a partial
  unique index). A new event about an existing condition is recorded as
  `already_open`. A worse condition escalates the existing ticket instead of
  opening another.
- **Inspections and planned maintenance:** at most one active schedule of each
  automatic kind per machine (a partial unique index). The planner also treats
  open tickets and existing schedules due in time as the same job.
- **Notifications** are sent once per run that changed something. The run
  remembers `notified`, so redeliveries do not repeat the alert.
- **Reminders** go out once per item per due date.

## Security

- **Webhooks (API to n8n)** carry `X-PredMaint-Timestamp` (Unix seconds),
  `X-PredMaint-Signature: v1=<hex HMAC-SHA256 of "<timestamp>.<raw body>">`
  and `X-PredMaint-Delivery`. n8n checks the signature in constant time over
  the raw bytes and rejects timestamps more than 5 minutes off, which defeats
  replays. Unsigned or wrongly signed requests are refused before anything is
  read. The scheduled workflows' "run now" webhooks use the same signature, so
  no unauthenticated caller can start them.
- **Automation API (n8n to API)** requires `X-Automation-Key`. The key is
  compared in constant time, and failed attempts are rate-limited per address
  like logins. It cannot reach any other endpoint: user tokens and the
  automation key are separate. Every action it takes is audited with
  `actor_id = NULL` (the system) and names the workflow.
- **n8n access:**
  - The editor is published on `127.0.0.1` only.
  - The owner account comes from `.env`, so there is no open sign-up.
  - The public REST API is disabled, as are telemetry, version checks and
    templates.
  - Credentials are encrypted with `N8N_ENCRYPTION_KEY`.
  - Only the variables the workflows need are passed into the container;
    database credentials are not among them.
- **Secrets** live only in `.env` (git-ignored). The SMTP credential file that
  n8n imports is written to a private temporary directory and deleted.

## Automation API

These endpoints use `X-Automation-Key`; the full schemas are in `/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/automation/policy` | Ticket mode, event types, risk rules, planning rules, event risk floors |
| GET | `/api/v1/automation/machines/{id}/context` | Machine, stored assessment (failure, anomaly, RUL), open tickets, active schedules, and (with `event_id`) the runs already recorded for that event |
| POST | `/api/v1/automation/tickets` | Open, escalate or confirm the automatic ticket; optionally assign by workload (idempotent) |
| POST | `/api/v1/automation/inspections` | Recommend an inspection unless one is scheduled (idempotent) |
| POST | `/api/v1/automation/runs` | Record a step, or merge into the run with this key |
| POST | `/api/v1/automation/reminders/claim` and `/confirm` | Reminder bookkeeping (once per due date) |
| GET | `/api/v1/automation/reports/maintenance?hours=` | Report figures (1 to 744 hours) |
| POST | `/api/v1/automation/maintenance-plan` | Risk-based scheduling (`dry_run` defaults to true) |

These endpoints use a normal user token:

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/api/v1/automation/status` | engineer | Enabled, ticket mode, delivery configured, outbox counts, last delivery |
| GET | `/api/v1/automation/runs` | engineer | Recorded runs; filter `workflow`, `status`, `machine_id`, `action` |
| POST | `/api/v1/automation/maintenance-plan/preview` | engineer | The plan, never saved |
| GET | `/api/v1/automation/outbox` | admin | Deliveries; filter `status` |
| POST | `/api/v1/automation/outbox/{id}/retry` | admin | Queue an undelivered event again |

## Notifications: Telegram, e-mail and the mock sink

**For local testing**, the defaults deliver to the **mock sink**
(`automation/mock-sink`), started with the automation profile. It needs no
accounts and sends nothing anywhere.

| | |
|---|---|
| `POST /bot<token>/sendMessage` | Accepts Telegram Bot API requests (`chat_id`, `text`, `parse_mode`) and answers like Telegram |
| SMTP on port 1025 | Accepts e-mail from n8n |
| `GET http://127.0.0.1:8025/_messages[?channel=telegram\|email]` | Shows what was "sent" |
| `DELETE /_messages` | Clears it |
| `POST /_control/fail {"channel", "count", "status"}` | Makes the next deliveries fail (used by the retry tests) |

**Real Telegram:**

1. Create a bot with @BotFather and copy its token.
2. Send it a message, or add it to a group.
3. Get the chat id from `https://api.telegram.org/bot<token>/getUpdates`.
4. Set these in `.env`, then run
   `docker compose --profile automation up -d --force-recreate n8n`:

   ```ini
   TELEGRAM_API_BASE_URL=https://api.telegram.org
   TELEGRAM_BOT_TOKEN=<token>
   TELEGRAM_CHAT_ID=<chat id>
   ```

**Real e-mail (optional):** set `SMTP_HOST`, `SMTP_PORT`, `SMTP_SECURE` (`true`
for port 465), `SMTP_USER`, `SMTP_PASSWORD`, `NOTIFY_EMAIL_FROM` and
`NOTIFY_EMAIL_TO`, then recreate n8n. Either channel can be turned off with
`NOTIFY_TELEGRAM_ENABLED=false` or `NOTIFY_EMAIL_ENABLED=false`.

## Operating it

- **Watch it:**
  - In the dashboard: **Settings > System > Maintenance automation** shows
    delivery state, outbox counts and the latest runs.
  - In n8n: **Executions** shows each run with the data at every node.
  - Through the API: `GET /automation/runs` and `GET /automation/outbox?status=dead`.
- **Run a scheduled workflow now:**
  `uv run python scripts/automation_trigger.py run reminders|daily-summary|weekly-report|maintenance-plan`.
- **Resend a stored event** (for example after fixing a workflow):
  `uv run python scripts/automation_trigger.py redeliver <outbox id>`.
  This is safe: idempotency makes a repeat do nothing it did before.
- **Retry undeliverable events:**
  `POST /automation/outbox/{id}/retry` (admin).
- **Edit workflows:** the repository is the source of truth, and
  `N8N_IMPORT_WORKFLOWS_ON_START=true` re-imports at every start. To keep an
  edit made in the n8n editor, export it (`docker compose exec n8n n8n
  export:workflow --id=<id> --output=/tmp/x.json`) and port the change into
  `build_workflows.py`. Set `N8N_IMPORT_WORKFLOWS_ON_START=false` to stop
  re-importing.
- **Back up:** the `n8n_data` volume, together with `N8N_ENCRYPTION_KEY`.

## Testing

| Suite | What it covers | Command |
|---|---|---|
| Backend (`tests/backend/test_automation.py`, 29 tests) | Signing and verification, policy validation, the outbox in the same transaction, delivery with retries/backoff/dead-lettering/admin retry, prompt delivery on commit, idempotent tickets and inspections, escalation, failed-attempt recording, concurrent redeliveries (exactly one ticket), reminders once per due date, report figures against the database, the planner (risk, criticality, RUL conversion, coverage by tickets and schedules, workload assignment), ticket ownership by mode | `uv run pytest tests/backend/test_automation.py` |
| Live (`tests/automation`, 17 tests) | The running API + n8n + mock sink: health and published workflows, owner-only access, forged/stale/malformed requests, the low/medium/high/critical scenarios from real model assessments, duplicate and redelivered events, notification failures retried by n8n and by redelivery, permanent backend errors, the error handler, scheduling once per job, reminders, report accuracy against the database, persistence across a container recreate without re-import | `uv run pytest tests/automation --automation-live -v` |
| Workflow definitions | The committed JSON matches the generator | `uv run python automation/n8n/build_workflows.py --check` |

The live suite creates machines tagged `AUTO-...` and deletes them afterwards.
It needs the stack running as described in [Setting it up](#setting-it-up),
in `n8n` ticket mode.

## Limitations

- **Engineer availability** is approximated by workload: open tickets plus
  schedules due within 7 days. There is no shift or leave calendar.
- **One API process** delivers events. Several processes may run dispatchers
  safely (rows are claimed with `SKIP LOCKED`), but each process's dispatcher
  is woken only by its own commits.
- **n8n uses SQLite** in its volume, which is suitable for one instance. For
  queue mode or several n8n instances, configure n8n with PostgreSQL.
- **Schedules due in time are reminded about, not turned into tickets.**
  Converting due schedules into work orders is left to people.
- **Models are trained on synthetic (AI4I) and simulated (C-MAPSS) data.**
  The automation acts on their predictions, which are labelled as predictions
  in every notification.
