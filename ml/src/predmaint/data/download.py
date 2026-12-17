"""Resumable, integrity-checked HTTP downloads.

Bytes are streamed into ``<name>.part`` and only renamed to the final name
once the SHA-256 digest matches the pinned value, so a file that exists under
its final name is always complete and verified. An interrupted download is
continued with an HTTP ``Range`` request on the next attempt or the next run.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from predmaint.data.errors import ChecksumMismatchError, DownloadError
from predmaint.data.integrity import sha256_file

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_PROGRESS_STEP_BYTES = 50 * 1024 * 1024


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of :func:`download_file`."""

    path: Path
    size_bytes: int
    sha256: str
    fetched_bytes: int
    """Bytes transferred over the network during this call."""
    resumed_from_bytes: int
    """Size of the partial file this call continued from (0 for a fresh download)."""
    skipped: bool
    """True when a valid file was already present and nothing was fetched."""


class _TransientError(Exception):
    """A failure worth retrying (network error, 5xx, truncated body)."""


@dataclass
class _Transfer:
    """Running total of bytes received, kept across failed attempts."""

    fetched_bytes: int = 0


def download_file(
    url: str,
    dest: Path,
    *,
    sha256: str,
    size_bytes: int | None = None,
    client: httpx.Client,
    max_retries: int = 5,
    backoff_seconds: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> DownloadResult:
    """Download ``url`` to ``dest`` unless a verified copy is already there.

    Args:
        url: Source URL.
        dest: Final file path. Parent directories are created.
        sha256: Pinned hex digest the finished file must match.
        size_bytes: Expected size, when known. Enables early detection of
            truncated transfers and skipping the request for a complete part.
        client: HTTP client (injected so callers control timeouts and tests
            can supply a transport).
        max_retries: Retries after the first failed attempt.
        backoff_seconds: Base delay; doubles with every retry.
        sleep: Injected for tests.

    Raises:
        ChecksumMismatchError: A complete, freshly downloaded file has the
            wrong digest (the source changed or was tampered with).
        DownloadError: Permanent HTTP error, or retries exhausted.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if _is_valid(dest, sha256, size_bytes):
            logger.info("Archive already present and verified: %s", dest.name)
            return DownloadResult(dest, dest.stat().st_size, sha256, 0, 0, skipped=True)
        logger.warning("Existing archive %s failed its integrity check; re-downloading", dest)
        dest.unlink()

    part = dest.with_name(dest.name + ".part")
    initial_offset = part.stat().st_size if part.exists() else 0
    transfer = _Transfer()
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        if attempt:
            delay = backoff_seconds * 2 ** (attempt - 1)
            logger.warning(
                "Retry %d/%d for %s in %.1fs (%s)",
                attempt,
                max_retries,
                dest.name,
                delay,
                last_error,
            )
            sleep(delay)
        try:
            resumed = _fetch_into(client, url, part, size_bytes, transfer)
        except _TransientError as exc:
            last_error = exc
            # Whatever arrived before the failure is kept in the .part file.
            continue

        actual = sha256_file(part)
        if actual == sha256:
            part.replace(dest)
            size = dest.stat().st_size
            logger.info("Downloaded and verified %s (%d bytes)", dest.name, size)
            return DownloadResult(
                dest, size, sha256, transfer.fetched_bytes, initial_offset, skipped=False
            )

        part.unlink()
        if resumed:
            # The partial file may have come from an older version of the
            # source; discard it and download once more from scratch.
            last_error = ChecksumMismatchError("resumed download failed its checksum")
            continue
        raise ChecksumMismatchError(
            f"SHA-256 mismatch for {url}: expected {sha256}, got {actual}. "
            "The upstream file has changed or the transfer was corrupted."
        )

    raise DownloadError(
        f"Giving up on {url} after {max_retries + 1} attempts: {last_error}"
    ) from last_error


def _is_valid(path: Path, sha256: str, size_bytes: int | None) -> bool:
    if size_bytes is not None and path.stat().st_size != size_bytes:
        return False
    return sha256_file(path) == sha256


def _fetch_into(
    client: httpx.Client, url: str, part: Path, size_bytes: int | None, transfer: _Transfer
) -> bool:
    """Append the remaining bytes of ``url`` to ``part``.

    Returns whether an existing partial file was reused. Bytes received are
    added to ``transfer`` as they arrive, so they are counted even when the
    attempt later fails.
    """
    offset = part.stat().st_size if part.exists() else 0
    if size_bytes is not None and offset > size_bytes:
        logger.warning("Partial file %s is larger than expected; restarting", part.name)
        part.unlink()
        offset = 0
    if size_bytes is not None and offset == size_bytes:
        return True  # already complete; the caller verifies the digest

    # `identity` keeps byte offsets meaningful for Range requests.
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
        logger.info("Resuming %s from byte %d", part.name, offset)

    resumed = False
    try:
        with client.stream("GET", url, headers=headers, follow_redirects=True) as response:
            status = response.status_code
            if status == 416:
                part.unlink(missing_ok=True)
                raise _TransientError("server rejected the resume range; restarting")
            if status in _RETRYABLE_STATUS:
                raise _TransientError(f"HTTP {status}")
            if status >= 400:
                raise DownloadError(f"HTTP {status} for {url}")

            resumed = offset > 0 and status == 206
            if resumed and not _content_range_starts_at(response, offset):
                part.unlink(missing_ok=True)
                raise _TransientError("server returned an unexpected Content-Range")
            if offset and not resumed:
                logger.info("Server ignored the Range request; restarting %s", part.name)

            written = offset if resumed else 0
            next_report = written + _PROGRESS_STEP_BYTES
            with part.open("ab" if resumed else "wb") as handle:
                # No chunk size: httpx would buffer up to that many bytes and
                # drop them if the connection failed; writing data as it
                # arrives keeps everything received for the resume.
                for chunk in response.iter_bytes():
                    handle.write(chunk)
                    written += len(chunk)
                    transfer.fetched_bytes += len(chunk)
                    if written >= next_report:
                        _log_progress(part, written, size_bytes)
                        next_report += _PROGRESS_STEP_BYTES
    except httpx.TransportError as exc:
        raise _TransientError(f"{type(exc).__name__}: {exc}") from exc

    final_size = part.stat().st_size
    if size_bytes is not None and final_size < size_bytes:
        raise _TransientError(f"transfer truncated at {final_size} of {size_bytes} bytes")
    if size_bytes is not None and final_size > size_bytes:
        part.unlink()
        raise _TransientError(f"received {final_size} bytes, expected {size_bytes}")
    return resumed


def _content_range_starts_at(response: httpx.Response, offset: int) -> bool:
    value: str = response.headers.get("Content-Range", "")
    return value.startswith(f"bytes {offset}-")


def _log_progress(part: Path, done: int, total: int | None) -> None:
    if total:
        logger.info(
            "%s: %.0f%% (%d / %d MiB)", part.name, 100 * done / total, done >> 20, total >> 20
        )
    else:
        logger.info("%s: %d MiB", part.name, done >> 20)
