"""Download behaviour: idempotency, resume, retries, integrity failures."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from predmaint.data.download import DownloadResult, download_file
from predmaint.data.errors import ChecksumMismatchError, DownloadError

from .conftest import TOY_URL, FakeServer, sha256_bytes

CONTENT = bytes(range(256)) * 40  # 10,240 bytes, position-dependent


@pytest.fixture
def server() -> FakeServer:
    return FakeServer(CONTENT)


def fetch(
    server: FakeServer, dest: Path, *, content: bytes = CONTENT, **kwargs: object
) -> DownloadResult:
    options: dict[str, object] = {
        "sha256": sha256_bytes(content),
        "size_bytes": len(content),
        "max_retries": 3,
        "sleep": lambda _seconds: None,
    }
    options.update(kwargs)
    with server.client() as client:
        return download_file(TOY_URL, dest, client=client, **options)  # type: ignore[arg-type]


def test_fresh_download_writes_verified_file(server: FakeServer, tmp_path: Path) -> None:
    dest = tmp_path / "nested" / "file.bin"

    result = fetch(server, dest)

    assert dest.read_bytes() == CONTENT
    assert not result.skipped
    assert result.fetched_bytes == len(CONTENT)
    assert result.resumed_from_bytes == 0
    assert result.sha256 == sha256_bytes(CONTENT)
    assert not dest.with_name("file.bin.part").exists()
    assert server.range_headers == [None]


def test_valid_existing_file_is_not_downloaded_again(server: FakeServer, tmp_path: Path) -> None:
    dest = tmp_path / "file.bin"
    fetch(server, dest)
    server.requests.clear()

    result = fetch(server, dest)

    assert result.skipped
    assert result.fetched_bytes == 0
    assert server.requests == []


def test_corrupt_existing_file_is_replaced(server: FakeServer, tmp_path: Path) -> None:
    dest = tmp_path / "file.bin"
    dest.write_bytes(b"x" * len(CONTENT))  # right size, wrong bytes

    result = fetch(server, dest)

    assert not result.skipped
    assert dest.read_bytes() == CONTENT


def test_partial_file_is_resumed_with_range_request(server: FakeServer, tmp_path: Path) -> None:
    dest = tmp_path / "file.bin"
    dest.with_name("file.bin.part").write_bytes(CONTENT[:4000])

    result = fetch(server, dest)

    assert dest.read_bytes() == CONTENT
    assert server.range_headers == ["bytes=4000-"]
    assert result.resumed_from_bytes == 4000
    assert result.fetched_bytes == len(CONTENT) - 4000


def test_complete_partial_file_needs_no_request(server: FakeServer, tmp_path: Path) -> None:
    dest = tmp_path / "file.bin"
    dest.with_name("file.bin.part").write_bytes(CONTENT)

    result = fetch(server, dest)

    assert dest.read_bytes() == CONTENT
    assert server.requests == []
    assert result.fetched_bytes == 0


def test_dropped_connection_is_resumed_within_one_call(server: FakeServer, tmp_path: Path) -> None:
    server.drop_after = [3000]
    dest = tmp_path / "file.bin"

    result = fetch(server, dest)

    assert dest.read_bytes() == CONTENT
    assert server.range_headers == [None, "bytes=3000-"]
    assert result.fetched_bytes == len(CONTENT)  # 3000 before the drop + the rest


def test_interrupted_run_keeps_partial_for_the_next_run(server: FakeServer, tmp_path: Path) -> None:
    server.drop_after = [3000, 0, 0, 0]
    dest = tmp_path / "file.bin"

    with pytest.raises(DownloadError, match="Giving up"):
        fetch(server, dest)

    part = dest.with_name("file.bin.part")
    assert not dest.exists()
    assert part.read_bytes() == CONTENT[:3000]

    server.requests.clear()
    fetch(server, dest)  # the next run continues where the last one stopped
    assert dest.read_bytes() == CONTENT
    assert server.range_headers == ["bytes=3000-"]


def test_server_without_range_support_restarts_cleanly(tmp_path: Path) -> None:
    server = FakeServer(CONTENT, supports_range=False)
    dest = tmp_path / "file.bin"
    dest.with_name("file.bin.part").write_bytes(CONTENT[:4000])

    result = fetch(server, dest)

    assert dest.read_bytes() == CONTENT
    assert result.fetched_bytes == len(CONTENT)


def test_range_not_satisfiable_restarts(server: FakeServer, tmp_path: Path) -> None:
    dest = tmp_path / "file.bin"
    # Size unknown to the client, partial longer than the resource -> HTTP 416.
    dest.with_name("file.bin.part").write_bytes(CONTENT + b"extra")

    fetch(server, dest, size_bytes=None)

    assert dest.read_bytes() == CONTENT
    assert server.range_headers == [f"bytes={len(CONTENT) + 5}-", None]


def test_oversized_partial_is_discarded(server: FakeServer, tmp_path: Path) -> None:
    dest = tmp_path / "file.bin"
    dest.with_name("file.bin.part").write_bytes(CONTENT + b"extra")

    fetch(server, dest)

    assert dest.read_bytes() == CONTENT
    assert server.range_headers == [None]


def test_transient_status_is_retried_with_exponential_backoff(
    server: FakeServer, tmp_path: Path
) -> None:
    server.statuses = [503, 429]
    delays: list[float] = []

    fetch(server, tmp_path / "file.bin", sleep=delays.append, backoff_seconds=0.5)

    assert len(server.requests) == 3
    assert delays == [0.5, 1.0]


def test_client_error_fails_immediately(server: FakeServer, tmp_path: Path) -> None:
    server.statuses = [404]

    with pytest.raises(DownloadError, match="HTTP 404"):
        fetch(server, tmp_path / "file.bin")

    assert len(server.requests) == 1


def test_retries_are_bounded(server: FakeServer, tmp_path: Path) -> None:
    server.statuses = [500] * 10

    with pytest.raises(DownloadError, match="after 3 attempts"):
        fetch(server, tmp_path / "file.bin", max_retries=2)

    assert len(server.requests) == 3


def test_network_error_is_retried(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("no route to host")
        return httpx.Response(200, content=CONTENT)

    dest = tmp_path / "file.bin"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        download_file(
            TOY_URL,
            dest,
            sha256=sha256_bytes(CONTENT),
            client=client,
            sleep=lambda _seconds: None,
        )

    assert calls == 2
    assert dest.read_bytes() == CONTENT


def test_checksum_mismatch_on_fresh_download_is_fatal(server: FakeServer, tmp_path: Path) -> None:
    dest = tmp_path / "file.bin"

    with pytest.raises(ChecksumMismatchError, match="SHA-256 mismatch"):
        fetch(server, dest, sha256="0" * 64)

    assert not dest.exists()
    assert not dest.with_name("file.bin.part").exists()
    assert len(server.requests) == 1  # a wrong upstream file is not worth retrying


def test_stale_partial_is_discarded_and_downloaded_again(
    server: FakeServer, tmp_path: Path
) -> None:
    dest = tmp_path / "file.bin"
    # Same length as a real prefix, but bytes from some other version of the file.
    dest.with_name("file.bin.part").write_bytes(b"\xff" * 4000)

    result = fetch(server, dest)

    assert dest.read_bytes() == CONTENT
    assert server.range_headers == ["bytes=4000-", None]
    assert not result.skipped


def test_truncated_response_is_detected_without_declared_size(tmp_path: Path) -> None:
    """Without a known size, a short body is still caught by the checksum."""
    server = FakeServer(CONTENT[:5000])

    with pytest.raises(ChecksumMismatchError):
        fetch(server, tmp_path / "file.bin", size_bytes=None)
