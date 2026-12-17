"""File hashing, directory scanning, and the on-disk acquisition manifest."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

MANIFEST_SCHEMA_VERSION = 1
_HASH_CHUNK_BYTES = 1024 * 1024
_HASH_WORKERS = min(8, os.cpu_count() or 1)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``, read in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


class FileRecord(BaseModel):
    """Identity of one dataset file: relative POSIX path, size, and digest."""

    model_config = ConfigDict(frozen=True)

    path: str
    size_bytes: int
    sha256: str


class ArchiveRecord(BaseModel):
    """Identity of the originally downloaded archive."""

    model_config = ConfigDict(frozen=True)

    filename: str
    size_bytes: int
    sha256: str


class Manifest(BaseModel):
    """Provenance record written next to a dataset when it is acquired.

    It answers "where did these bytes come from, when, and under what terms",
    and lets later verification detect any modification of the raw files.
    """

    schema_version: int = MANIFEST_SCHEMA_VERSION
    dataset_key: str
    dataset_name: str
    data_origin: str
    source_url: str
    landing_page: str
    license: str
    acquired_at: datetime
    tool_version: str
    archive: ArchiveRecord
    files: list[FileRecord]

    def write(self, path: Path) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def read(cls, path: Path) -> Manifest:
        """Load a manifest; raises ``ValueError`` if it is unreadable or invalid."""
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise ValueError(f"unreadable manifest {path}: {exc}") from exc


def hash_files(paths: Sequence[Path]) -> list[str]:
    """SHA-256 of each path, in order, hashed on a small thread pool.

    Threads help here even in Python: hashing and file reads release the GIL,
    and for datasets made of tens of thousands of small files the time is
    dominated by per-file open cost (notably antivirus on-access scanning on
    Windows), which parallelises well.
    """
    if len(paths) < 2:
        return [sha256_file(path) for path in paths]
    with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as pool:
        return list(pool.map(sha256_file, paths))


def scan_directory(root: Path) -> list[FileRecord]:
    """Hash every file under ``root``; paths are POSIX-style and sorted."""
    files = sorted(
        (file for file in root.rglob("*") if file.is_file()),
        key=lambda file: file.relative_to(root).as_posix(),
    )
    return [
        FileRecord(
            path=file.relative_to(root).as_posix(), size_bytes=file.stat().st_size, sha256=digest
        )
        for file, digest in zip(files, hash_files(files), strict=True)
    ]


def list_relative_files(root: Path) -> set[str]:
    """Relative POSIX paths of every file under ``root`` (no hashing)."""
    return {file.relative_to(root).as_posix() for file in root.rglob("*") if file.is_file()}


def make_tree_read_only(root: Path) -> None:
    """Clear write permission on every file under ``root``.

    Raw dataset files must never be edited in place; removing the write bit
    turns an accidental modification into an immediate, visible error.
    """
    for file in root.rglob("*"):
        if file.is_file():
            file.chmod(file.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def remove_tree(root: Path) -> None:
    """Delete ``root`` recursively, including read-only files (needed on Windows)."""
    if not root.exists():
        return
    for path in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and not path.is_symlink():
            path.rmdir()
        else:
            path.chmod(stat.S_IWUSR | stat.S_IRUSR)
            path.unlink()
    root.rmdir()
