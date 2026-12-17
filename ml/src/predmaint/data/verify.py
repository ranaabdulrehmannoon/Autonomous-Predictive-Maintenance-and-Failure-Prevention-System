"""Verification of datasets on disk: presence, integrity, and content."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from predmaint.data.integrity import (
    FileRecord,
    Manifest,
    hash_files,
    list_relative_files,
    sha256_file,
)
from predmaint.data.registry import DatasetSpec

logger = logging.getLogger(__name__)

_PROGRESS_LOG_THRESHOLD = 1000


@dataclass(frozen=True)
class DatasetPaths:
    """Where one dataset lives under ``datasets/raw/<key>/``."""

    root: Path

    @property
    def archive_dir(self) -> Path:
        """The archive exactly as downloaded."""
        return self.root / "archive"

    @property
    def extracted_dir(self) -> Path:
        """The original data files, extracted and read-only."""
        return self.root / "extracted"

    @property
    def staging_dir(self) -> Path:
        """Extraction target; promoted to ``extracted`` only once verified."""
        return self.root / "extracted.tmp"

    @property
    def work_dir(self) -> Path:
        return self.root / ".work"

    @property
    def manifest_path(self) -> Path:
        return self.root / "MANIFEST.json"

    def archive_path(self, spec: DatasetSpec) -> Path:
        return self.archive_dir / spec.archive.filename

    @classmethod
    def for_dataset(cls, raw_dir: Path, spec: DatasetSpec) -> DatasetPaths:
        return cls(raw_dir / spec.key)


class DatasetStatus(StrEnum):
    VALID = "valid"
    NOT_DOWNLOADED = "not_downloaded"
    INVALID = "invalid"


@dataclass
class ExtractedCheck:
    """Result of checking a directory of extracted files."""

    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    file_count: int = 0
    total_bytes: int = 0


@dataclass
class VerificationResult:
    """Everything known about one dataset's state on disk."""

    spec: DatasetSpec
    paths: DatasetPaths
    status: DatasetStatus
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    file_count: int = 0
    total_bytes: int = 0
    manifest: Manifest | None = None
    hashes_checked: bool = True

    @property
    def ok(self) -> bool:
        """True unless something is wrong. An optional dataset that was never
        downloaded is fine; a required one that is absent is not."""
        if self.status is DatasetStatus.VALID:
            return True
        return self.status is DatasetStatus.NOT_DOWNLOADED and not self.spec.required


def check_extracted(
    spec: DatasetSpec,
    extracted_dir: Path,
    expected: Sequence[FileRecord] | None,
    *,
    check_hashes: bool = True,
) -> ExtractedCheck:
    """Check extracted files against ``expected`` records and the content validator.

    ``expected`` is ``None`` when no file list is available yet (a freshly
    extracted dataset whose files are not pinned in the registry); then only
    the content validator runs.
    """
    result = ExtractedCheck()
    present = list_relative_files(extracted_dir) if extracted_dir.is_dir() else set()
    result.file_count = len(present)
    result.total_bytes = sum((extracted_dir / name).stat().st_size for name in present)

    missing = False
    if expected is not None:
        to_hash: list[FileRecord] = []
        problems: dict[str, str] = {}
        for record in expected:
            if record.path not in present:
                problems[record.path] = f"missing file: {record.path}"
                missing = True
                continue
            size = (extracted_dir / record.path).stat().st_size
            if size != record.size_bytes:
                problems[record.path] = (
                    f"size mismatch: {record.path} is {size} bytes, expected {record.size_bytes}"
                )
            elif check_hashes:
                to_hash.append(record)
        if len(to_hash) > _PROGRESS_LOG_THRESHOLD:
            logger.info("%s: checking SHA-256 of %d files", spec.key, len(to_hash))
        digests = hash_files([extracted_dir / record.path for record in to_hash])
        for record, digest in zip(to_hash, digests, strict=True):
            if digest != record.sha256:
                problems[record.path] = f"checksum mismatch (file was modified): {record.path}"
        # Report in the order of the expected file list, whatever the check order.
        result.issues.extend(
            problems[record.path] for record in expected if record.path in problems
        )
        unexpected = sorted(present - {record.path for record in expected})
        result.warnings.extend(f"unexpected file: {name}" for name in unexpected)

    if not missing:
        # Run even when a checksum failed: it explains *what* is wrong inside.
        outcome = spec.validator(extracted_dir)
        result.issues.extend(outcome.issues)
        result.stats = outcome.stats
    return result


def verify_dataset(
    spec: DatasetSpec, paths: DatasetPaths, *, check_hashes: bool = True
) -> VerificationResult:
    """Verify one dataset on disk without changing anything.

    Checks, in order: the acquisition manifest, every expected file (presence,
    size, and SHA-256 unless ``check_hashes`` is false), the dataset content,
    and the kept archive.
    """
    result = VerificationResult(spec, paths, DatasetStatus.INVALID, hashes_checked=check_hashes)
    has_extracted = paths.extracted_dir.is_dir() and any(paths.extracted_dir.iterdir())
    if not has_extracted and not paths.manifest_path.exists():
        result.status = DatasetStatus.NOT_DOWNLOADED
        if spec.required:
            result.issues.append("dataset has not been downloaded")
        return result

    if paths.manifest_path.exists():
        try:
            result.manifest = Manifest.read(paths.manifest_path)
        except ValueError as exc:
            result.issues.append(str(exc))
    else:
        result.issues.append("MANIFEST.json is missing (acquisition did not complete)")

    expected: Sequence[FileRecord] | None = spec.files or None
    if expected is None and result.manifest is not None:
        expected = result.manifest.files

    if not has_extracted:
        result.issues.append("extracted files are missing")
    else:
        check = check_extracted(spec, paths.extracted_dir, expected, check_hashes=check_hashes)
        result.issues.extend(check.issues)
        result.warnings.extend(check.warnings)
        result.stats = check.stats
        result.file_count = check.file_count
        result.total_bytes = check.total_bytes

    archive = paths.archive_path(spec)
    if not archive.exists():
        result.warnings.append(
            "original archive is not kept locally (data files are still verified)"
        )
    elif archive.stat().st_size != spec.archive.size_bytes or (
        check_hashes and sha256_file(archive) != spec.archive.sha256
    ):
        result.issues.append(f"corrupted archive: {archive.name}")

    if not result.issues:
        result.status = DatasetStatus.VALID
    return result
