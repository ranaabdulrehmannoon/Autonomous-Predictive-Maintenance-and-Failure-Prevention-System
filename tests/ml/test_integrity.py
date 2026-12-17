"""Hashing, manifests, and read-only handling."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from predmaint.data.integrity import (
    ArchiveRecord,
    FileRecord,
    Manifest,
    list_relative_files,
    make_tree_read_only,
    remove_tree,
    scan_directory,
    sha256_file,
)

from .conftest import sha256_bytes


def make_manifest(files: list[FileRecord]) -> Manifest:
    return Manifest(
        dataset_key="toy",
        dataset_name="Toy",
        data_origin="synthetic",
        source_url="https://example.test/toy.zip",
        landing_page="https://example.test/toy",
        license="CC0",
        acquired_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        tool_version="0.1.0",
        archive=ArchiveRecord(filename="toy.zip", size_bytes=10, sha256="ab" * 32),
        files=files,
    )


def test_sha256_matches_hashlib_for_multi_chunk_file(tmp_path: Path) -> None:
    data = os.urandom(3 * 1024 * 1024 + 17)
    path = tmp_path / "blob"
    path.write_bytes(data)

    assert sha256_file(path) == sha256_bytes(data)


def test_scan_directory_returns_sorted_posix_records(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.txt").write_bytes(b"bb")
    (tmp_path / "sub" / "a.txt").write_bytes(b"a")

    records = scan_directory(tmp_path)

    assert [record.path for record in records] == ["b.txt", "sub/a.txt"]
    assert records[0] == FileRecord(path="b.txt", size_bytes=2, sha256=sha256_bytes(b"bb"))
    assert list_relative_files(tmp_path) == {"b.txt", "sub/a.txt"}


def test_manifest_round_trips_through_disk(tmp_path: Path) -> None:
    manifest = make_manifest([FileRecord(path="a.txt", size_bytes=1, sha256="cd" * 32)])
    path = tmp_path / "MANIFEST.json"

    manifest.write(path)

    assert Manifest.read(path) == manifest
    assert not path.with_name("MANIFEST.json.tmp").exists()


@pytest.mark.parametrize("content", ["", "not json", '{"dataset_key": "toy"}'])
def test_invalid_manifest_raises_value_error(tmp_path: Path, content: str) -> None:
    path = tmp_path / "MANIFEST.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="unreadable manifest"):
        Manifest.read(path)


def test_read_only_tree_rejects_writes_and_can_still_be_removed(tmp_path: Path) -> None:
    root = tmp_path / "data"
    (root / "sub").mkdir(parents=True)
    target = root / "sub" / "file.txt"
    target.write_text("original", encoding="utf-8")

    make_tree_read_only(root)

    with pytest.raises(PermissionError):
        target.write_text("tampered", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "original"

    remove_tree(root)
    assert not root.exists()


def test_remove_tree_ignores_missing_directory(tmp_path: Path) -> None:
    remove_tree(tmp_path / "absent")
