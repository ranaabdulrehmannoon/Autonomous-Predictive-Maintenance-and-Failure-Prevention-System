"""Test-suite wide options and helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--strict-integration",
        action="store_true",
        default=False,
        help=(
            "Fail instead of skipping tests whose external requirement (downloaded "
            "datasets, running PostgreSQL) is not available."
        ),
    )

    parser.addoption(
        "--automation-live",
        action="store_true",
        default=False,
        help=(
            "Run the live automation suite in tests/automation (needs the API, n8n and "
            "the mock sink running; see docs/AUTOMATION.md)."
        ),
    )


def require(condition: bool, reason: str, config: pytest.Config) -> None:
    """Skip the current test when an external requirement is absent.

    With ``--strict-integration`` the test fails instead, so a full
    verification run cannot silently pass by skipping.
    """
    if condition:
        return
    if config.getoption("--strict-integration"):
        pytest.fail(f"required by --strict-integration: {reason}")
    pytest.skip(reason)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT
