"""Run every quality gate: formatting, linting, type checking, and tests.

Usage (from the repository root):

    uv run python scripts/check.py            # everything
    uv run python scripts/check.py --fix      # also apply formatting and safe lint fixes
    uv run python scripts/check.py --strict   # fail (not skip) tests whose external
                                              # requirements (datasets, PostgreSQL) are absent

Exits non-zero if any step fails; every step runs so all problems show at once.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(title: str, command: list[str]) -> bool:
    print(f"\n=== {title}: {' '.join(command)}", flush=True)
    return subprocess.run(command, cwd=ROOT, check=False).returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--fix", action="store_true", help="apply formatting and safe lint fixes")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail instead of skipping tests that need datasets or PostgreSQL",
    )
    args = parser.parse_args()

    python = sys.executable
    pytest = [python, "-m", "pytest", "--cov", "--cov-report=term-missing:skip-covered"]
    if args.strict:
        pytest.append("--strict-integration")
    steps = [
        (
            "format",
            [python, "-m", "ruff", "format", "."]
            if args.fix
            else [python, "-m", "ruff", "format", "--check", "."],
        ),
        ("lint", [python, "-m", "ruff", "check", ".", *(["--fix"] if args.fix else [])]),
        ("types", [python, "-m", "mypy"]),
        ("tests", pytest),
    ]
    failed = [title for title, command in steps if not run(title, command)]

    print("\n=== summary")
    for title, _ in steps:
        print(f"  {'FAIL' if title in failed else 'ok  '}  {title}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
