"""Credentials never reach the logs, even when they travel in a URL."""

from __future__ import annotations

import logging

import pytest

from predmaint_api.observability import RedactSecretsFilter, redact

TOKEN = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJlLXZhbHVl"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            f'1.2.3.4:5 - "WebSocket /api/v1/ws/events?token={TOKEN}&readings=true" [accepted]',
            '1.2.3.4:5 - "WebSocket /api/v1/ws/events?token=[redacted]&readings=true" [accepted]',
        ),
        (f"Authorization: Bearer {TOKEN}", "Authorization: Bearer [redacted]"),
        ("login password=hunter2-secret ok", "login password=[redacted] ok"),
        ("GET /api/v1/machines?page=2 -> 200", "GET /api/v1/machines?page=2 -> 200"),
    ],
)
def test_redact(raw: str, expected: str) -> None:
    assert redact(raw) == expected


def test_the_filter_cleans_formatted_records(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("test.redaction")
    logger.addFilter(RedactSecretsFilter())
    with caplog.at_level(logging.INFO, logger="test.redaction"):
        logger.info('%s - "WebSocket %s" [accepted]', "10.0.0.1:1", f"/ws?token={TOKEN}")
    assert TOKEN not in caplog.text
    assert "token=[redacted]" in caplog.text
