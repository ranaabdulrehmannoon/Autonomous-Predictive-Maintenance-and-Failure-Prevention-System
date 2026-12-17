# PredMaint dashboard

The monitoring dashboard for the PredMaint API. Built with Next.js (App Router),
React, TypeScript, Tailwind CSS, shadcn/ui, Recharts, TanStack Query, React Hook
Form and Zod.

Every figure on screen comes from the API. When there is no data, the page says
so and shows the simulator command; nothing is invented. Simulated data, model
predictions and measurements are labelled as such.

## Running it

The API must be running first (see the repository README). Then:

```bash
npm ci                 # install exact versions from package-lock.json
npm run dev            # development server on http://localhost:3000
```

For a production build:

```bash
npm run build
npm run start -- -p 3000 -H 127.0.0.1
```

Sign in with an account created by `uv run predmaint-api create-admin` (or one an
admin made in the API). To get data, stream the simulator:

```bash
uv run predmaint-api simulate --email you@example.com --machines 3 --engines 1 --interval 0.2
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://127.0.0.1:8000` | API base URL, used for REST and the WebSocket |

Copy `.env.example` to `.env.local` to change it. The value is compiled in at
build time, so rebuild after changing it. The dashboard's origin must be allowed
by the API's `PDM_API_CORS_ORIGINS` (`localhost:3000` and `127.0.0.1:3000` are
allowed by default).

## Pages

| Route | Contents |
|---|---|
| `/login` | Sign in. Returns you to the page you asked for (same-site paths only) |
| `/` | Overview: machines by risk, fleet health index, active anomalies, pending tickets, recent alerts, machines needing attention |
| `/machines` | Machine list with search, kind, risk and status filters; register a machine with its criticality (engineer) |
| `/machines/[id]` | Live sensor charts with limit lines, health and prediction history with factor explanations, stored readings, maintenance history; edit (engineer), deactivate (admin) |
| `/predictions` | Failure prediction history, filters, model card, per-prediction explanation |
| `/rul` | Remaining useful life per engine, degradation trend, true versus predicted RUL for replayed engines |
| `/anomalies` | Anomaly detections, score chart per machine, live event feed, event history |
| `/maintenance` | Tickets (filter, create, paginate) and schedules (create, complete), including schedules created by the automation and their assignees |
| `/maintenance/[id]` | Ticket detail: status workflow, assignment, priority and due date, activity log, audit trail |
| `/analytics` | Daily trends, maintenance statistics, machine performance, RUL accuracy |
| `/settings` | Profile and password, browser notification preferences, machine configuration, system status, model registry, and maintenance automation status (engineers) |

Viewers can read everything; engineers can also change machines and tickets;
admins can also deactivate machines and resynchronise the model registry. The
API enforces these rules. The UI hides actions a role cannot take.

## How it works

- **API client** (`src/lib/api/`): types are generated from the API's OpenAPI
  schema (`npm run api:types` after `uv run python scripts/export_openapi.py`),
  so a backend change that breaks the dashboard fails `npm run typecheck`.
  Errors keep the API's code, message, field issues and request id.
- **Authentication** (`src/lib/auth.tsx`): the token is held in memory and in
  `sessionStorage` (cleared when the tab closes). It is dropped when it expires,
  when any request returns 401, or when the live connection is rejected. The
  user is then sent to the login page with an explanation.
- **Live updates** (`src/lib/live.tsx`): one WebSocket to `/ws/events?readings=true`.
  Readings go to an external store that charts read per machine, so a reading
  re-renders only the views of that machine. Events update the feed, show a
  toast for the severities chosen in Settings, and mark the affected queries
  stale. Those invalidations are batched (at most one refetch per query every
  1.5 s). The client sends a ping every 20 s and treats 45 s of silence as a
  dead connection. It reconnects with exponential backoff (1 s up to 30 s, with
  jitter) and immediately when the browser comes back online. It refetches
  everything after a reconnect, because events may have been missed. Close code
  4401 ends the session and 4403 stops retrying.
- **Charts** (`src/components/charts.tsx`): one value axis per chart, status
  colours always paired with an icon and label, and a palette checked for
  contrast in both themes.

## Quality checks

```bash
npm run lint           # ESLint (Next.js and React Compiler rules)
npm run typecheck      # route types + tsc
npm test               # Vitest unit and component tests (jsdom)
npm run build          # production build
npm run test:e2e       # Playwright against the real API and database
```

The end-to-end suite runs in stages against a running API and PostgreSQL (it
starts `next start` itself if nothing is on port 3000) and uses the installed
Microsoft Edge, so no browser download is needed:

1. **empty**: needs a database with no machines. Covers login, route
   protection, redirects, expiry and honest empty states, and creates the
   test engineer and viewer accounts. It skips itself once machines exist.
2. **seed**: runs the real simulator (three CNC machines and one replayed
   engine) through the API.
3. **app, live, responsive**: every page against that data (figures compared
   with the API), the maintenance workflow, role restrictions, error and loading
   states, live readings and events arriving without a reload, reconnection
   after the server drops the socket, and layouts at tablet and phone widths.

Environment: `E2E_ADMIN_EMAIL` and `E2E_ADMIN_PASSWORD` (required: an existing
admin account), `E2E_API_URL` (default `http://127.0.0.1:8000`). Screenshots are written to
`../reports/frontend-screenshots/` (git-ignored).

On Windows, package scripts call tools as `node node_modules/...` because the
repository path contains `&`, which breaks npm's `.cmd` shims.
