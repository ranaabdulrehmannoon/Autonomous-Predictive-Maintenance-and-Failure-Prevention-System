# automation

Maintenance automation with self-hosted n8n Community Edition. Full guide:
[docs/AUTOMATION.md](../docs/AUTOMATION.md).

| Path | What it is |
|---|---|
| `n8n/workflows/*.json` | The workflow definitions n8n imports (generated, committed) |
| `n8n/build_workflows.py` | Their source: `uv run python automation/n8n/build_workflows.py [--check]` |
| `n8n/entrypoint.sh` | n8n container start: owner from `.env`, import and publish, then n8n |
| `mock-sink/` | Local stand-in for Telegram and SMTP: records notifications, sends nothing |

```bash
docker compose --profile automation up -d --wait     # n8n on http://localhost:5678, sink on :8025
uv run python scripts/automation_trigger.py run daily-summary
uv run pytest tests/automation --automation-live -v  # live end-to-end suite
```
