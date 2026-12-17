# backend

`predmaint_api`: the REST API of the predictive maintenance system. FastAPI on
PostgreSQL (SQLAlchemy 2, Alembic), serving predictions from the trained models
through the ML package (`predmaint`).

```bash
uv run predmaint-api migrate          # create or upgrade the database schema
uv run predmaint-api create-admin --email you@example.com --name "Your Name"
uv run predmaint-api serve            # http://127.0.0.1:8000/docs
```

- Endpoints, authentication, database schema: [docs/API.md](../docs/API.md)
- Real-time streaming and sensor simulation: [docs/STREAMING.md](../docs/STREAMING.md)
- Code organisation and design decisions: [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md)
- Tests: `uv run pytest tests/backend` (needs PostgreSQL running and trained models)

The backend imports the ML package; the ML package never imports the backend.
