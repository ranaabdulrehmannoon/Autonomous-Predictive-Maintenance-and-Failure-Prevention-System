"""Shared fixtures for the ML package tests.

The download tests talk to :class:`FakeServer` through ``httpx.MockTransport``.
That exercises the real client code path (headers, status handling, streaming,
retries) against a server whose behaviour, including failures, is scripted.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pytest

from predmaint.config import Settings
from predmaint.data.integrity import FileRecord
from predmaint.data.registry import ArchiveSpec, DataOrigin, DatasetSpec
from predmaint.data.validators import ValidationOutcome

TOY_URL = "https://example.test/toy.zip"
TOY_CSV = b"a,b\n1,2\n3,4\n"
TOY_README = b"toy dataset\n"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_zip_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


class _BrokenStream(httpx.SyncByteStream):
    """Yields part of a body, then fails like a dropped connection."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def __iter__(self) -> Iterator[bytes]:
        yield self._data
        raise httpx.ReadError("connection dropped")


@dataclass
class FakeServer:
    """Scriptable HTTP server serving one resource."""

    content: bytes
    supports_range: bool = True
    statuses: list[int] = field(default_factory=list)
    """Status codes to return (without a body) before serving normally."""
    drop_after: list[int] = field(default_factory=list)
    """For each entry, one response sends only that many bytes and then drops."""
    requests: list[httpx.Request] = field(default_factory=list)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.statuses:
            return httpx.Response(self.statuses.pop(0))

        body, status, headers = self.content, 200, {}
        range_header = request.headers.get("Range")
        if range_header and self.supports_range:
            start = int(range_header.removeprefix("bytes=").rstrip("-"))
            if start >= len(self.content):
                return httpx.Response(416)
            body, status = self.content[start:], 206
            headers["Content-Range"] = f"bytes {start}-{len(self.content) - 1}/{len(self.content)}"

        if self.drop_after:
            return httpx.Response(
                status, headers=headers, stream=_BrokenStream(body[: self.drop_after.pop(0)])
            )
        return httpx.Response(status, headers=headers, content=body)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    @property
    def range_headers(self) -> list[str | None]:
        return [request.headers.get("Range") for request in self.requests]


def toy_validator(extracted_dir: Path) -> ValidationOutcome:
    """Content check for the toy dataset: data.csv must start with the header."""
    outcome = ValidationOutcome()
    path = extracted_dir / "data.csv"
    if not path.is_file():
        outcome.issues.append("data.csv: file is missing")
    elif not path.read_bytes().startswith(b"a,b\n"):
        outcome.issues.append("data.csv: unexpected header")
    else:
        outcome.stats = {"rows": path.read_bytes().count(b"\n") - 1}
    return outcome


def make_toy_spec(
    archive_bytes: bytes, *, pinned: bool = True, required: bool = True, **overrides: object
) -> DatasetSpec:
    files = (
        FileRecord(path="data.csv", size_bytes=len(TOY_CSV), sha256=sha256_bytes(TOY_CSV)),
        FileRecord(
            path="docs/readme.txt", size_bytes=len(TOY_README), sha256=sha256_bytes(TOY_README)
        ),
    )
    fields: dict[str, object] = {
        "key": "toy",
        "name": "Toy dataset",
        "origin": DataOrigin.SYNTHETIC,
        "description": "A tiny dataset used by the tests.",
        "intended_use": "Testing.",
        "landing_page": "https://example.test/toy",
        "license": "CC0",
        "license_notes": "Public domain.",
        "citation": "None.",
        "archive": ArchiveSpec(
            url=TOY_URL,
            filename="toy.zip",
            sha256=sha256_bytes(archive_bytes),
            size_bytes=len(archive_bytes),
        ),
        "validator": toy_validator,
        "files": files if pinned else (),
        "required": required,
    }
    fields.update(overrides)
    return DatasetSpec(**fields)  # type: ignore[arg-type]


@pytest.fixture
def toy_archive() -> bytes:
    return make_zip_bytes({"data.csv": TOY_CSV, "docs/readme.txt": TOY_README})


@pytest.fixture
def toy_spec(toy_archive: bytes) -> DatasetSpec:
    return make_toy_spec(toy_archive)


@pytest.fixture
def server(toy_archive: bytes) -> FakeServer:
    return FakeServer(toy_archive)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings isolated in a temporary project root (no real datasets touched)."""
    return Settings(project_root=tmp_path, datasets_dir=Path("datasets"), download_max_retries=2)


@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retry backoff must never slow the test suite down."""
    monkeypatch.setattr("predmaint.data.download.time.sleep", lambda _seconds: None)
