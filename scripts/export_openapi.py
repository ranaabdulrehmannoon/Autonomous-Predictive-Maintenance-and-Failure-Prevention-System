"""Write the API's OpenAPI document to a file (default: the frontend's copy).

The frontend generates its TypeScript types from this file, so the client is
checked against the real API schema. Regenerate after changing an endpoint:

    uv run python scripts/export_openapi.py
    cd frontend && npm run api:types

No server or database is needed: the schema is built from the code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "frontend" / "src" / "lib" / "api" / "openapi.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    # Building the app needs settings, but nothing here connects or signs tokens.
    from pydantic import SecretStr

    from predmaint_api.config import ApiSettings
    from predmaint_api.main import create_app

    settings = ApiSettings(
        database_url="postgresql+psycopg://schema@localhost/export",
        jwt_secret=SecretStr("schema-export-only-" + "x" * 32),
    )
    schema = create_app(settings, run_bootstrap=False).openapi()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Wrote {args.output} ({len(schema['paths'])} paths)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
