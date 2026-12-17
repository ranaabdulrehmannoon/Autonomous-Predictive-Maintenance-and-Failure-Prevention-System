"""End-to-end acquisition and verification of a toy dataset.

Covers the behaviours the real datasets rely on: idempotency, repair of
missing or modified files, corrupted archives, and failed extractions.
"""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from predmaint.config import Settings
from predmaint.data.acquire import AcquisitionAction, AcquisitionResult, acquire_dataset
from predmaint.data.errors import ChecksumMismatchError, DownloadError, ExtractionError
from predmaint.data.integrity import Manifest
from predmaint.data.registry import DatasetSpec
from predmaint.data.verify import DatasetPaths, DatasetStatus, verify_dataset

from .conftest import TOY_CSV, FakeServer, make_toy_spec, make_zip_bytes


def acquire(
    spec: DatasetSpec, settings: Settings, server: FakeServer, *, force: bool = False
) -> AcquisitionResult:
    with server.client() as client:
        return acquire_dataset(spec, settings, client=client, force=force)


def paths_for(spec: DatasetSpec, settings: Settings) -> DatasetPaths:
    return DatasetPaths.for_dataset(settings.raw_dir, spec)


def overwrite(path: Path, data: bytes) -> None:
    """Simulate someone deliberately modifying a read-only raw file."""
    path.chmod(stat.S_IWUSR | stat.S_IRUSR)
    path.write_bytes(data)


def test_acquire_downloads_extracts_and_records_provenance(
    toy_spec: DatasetSpec, settings: Settings, server: FakeServer
) -> None:
    result = acquire(toy_spec, settings, server)
    paths = paths_for(toy_spec, settings)

    assert result.action is AcquisitionAction.DOWNLOADED
    assert result.verification.status is DatasetStatus.VALID
    assert result.verification.stats == {"rows": 2}
    assert (paths.extracted_dir / "data.csv").read_bytes() == TOY_CSV
    assert paths.archive_path(toy_spec).exists()
    assert not paths.staging_dir.exists()
    assert not paths.work_dir.exists()

    manifest = Manifest.read(paths.manifest_path)
    assert manifest.source_url == toy_spec.archive.url
    assert manifest.license == "CC0"
    assert manifest.data_origin == "synthetic"
    assert manifest.acquired_at.tzinfo is not None
    assert manifest.archive.sha256 == toy_spec.archive.sha256
    assert [f.path for f in manifest.files] == ["data.csv", "docs/readme.txt"]


def test_extracted_files_are_read_only(
    toy_spec: DatasetSpec, settings: Settings, server: FakeServer
) -> None:
    acquire(toy_spec, settings, server)

    with pytest.raises(PermissionError):
        (paths_for(toy_spec, settings).extracted_dir / "data.csv").write_bytes(b"tampered")


def test_second_acquire_is_a_no_op(
    toy_spec: DatasetSpec, settings: Settings, server: FakeServer
) -> None:
    acquire(toy_spec, settings, server)
    paths = paths_for(toy_spec, settings)
    before = (paths.extracted_dir / "data.csv").stat().st_mtime_ns
    manifest_before = paths.manifest_path.read_bytes()
    server.requests.clear()

    result = acquire(toy_spec, settings, server)

    assert result.action is AcquisitionAction.ALREADY_VALID
    assert server.requests == []
    assert (paths.extracted_dir / "data.csv").stat().st_mtime_ns == before
    assert paths.manifest_path.read_bytes() == manifest_before


def test_not_downloaded_dataset_is_reported(toy_spec: DatasetSpec, settings: Settings) -> None:
    result = verify_dataset(toy_spec, paths_for(toy_spec, settings))

    assert result.status is DatasetStatus.NOT_DOWNLOADED
    assert not result.ok
    assert result.issues == ["dataset has not been downloaded"]


def test_absent_optional_dataset_is_not_a_failure(toy_archive: bytes, settings: Settings) -> None:
    spec = make_toy_spec(toy_archive, required=False)

    result = verify_dataset(spec, paths_for(spec, settings))

    assert result.status is DatasetStatus.NOT_DOWNLOADED
    assert result.ok
    assert result.issues == []


def test_missing_file_is_detected_and_repaired_without_network(
    toy_spec: DatasetSpec, settings: Settings, server: FakeServer
) -> None:
    acquire(toy_spec, settings, server)
    paths = paths_for(toy_spec, settings)
    target = paths.extracted_dir / "docs" / "readme.txt"
    target.chmod(stat.S_IWUSR | stat.S_IRUSR)
    target.unlink()

    broken = verify_dataset(toy_spec, paths)
    assert broken.status is DatasetStatus.INVALID
    assert broken.issues == ["missing file: docs/readme.txt"]

    server.requests.clear()
    repaired = acquire(toy_spec, settings, server)

    assert repaired.action is AcquisitionAction.EXTRACTED
    assert server.requests == []  # the kept archive was reused
    assert verify_dataset(toy_spec, paths).status is DatasetStatus.VALID


def test_modified_file_is_detected_by_checksum_and_repaired(
    toy_spec: DatasetSpec, settings: Settings, server: FakeServer
) -> None:
    acquire(toy_spec, settings, server)
    paths = paths_for(toy_spec, settings)
    # Same length and still a valid header, so only the checksum can tell.
    overwrite(paths.extracted_dir / "data.csv", b"a,b\n9,9\n9,9\n")

    broken = verify_dataset(toy_spec, paths)
    assert broken.issues == ["checksum mismatch (file was modified): data.csv"]
    # Quick mode trades this detection for speed, by design.
    assert verify_dataset(toy_spec, paths, check_hashes=False).status is DatasetStatus.VALID

    acquire(toy_spec, settings, server)
    assert (paths.extracted_dir / "data.csv").read_bytes() == TOY_CSV


def test_size_change_is_detected_even_in_quick_mode(
    toy_spec: DatasetSpec, settings: Settings, server: FakeServer
) -> None:
    acquire(toy_spec, settings, server)
    paths = paths_for(toy_spec, settings)
    overwrite(paths.extracted_dir / "data.csv", TOY_CSV + b"5,6\n")

    result = verify_dataset(toy_spec, paths, check_hashes=False)

    assert result.status is DatasetStatus.INVALID
    assert "size mismatch: data.csv" in result.issues[0]


def test_unexpected_file_is_a_warning_not_a_failure(
    toy_spec: DatasetSpec, settings: Settings, server: FakeServer
) -> None:
    acquire(toy_spec, settings, server)
    paths = paths_for(toy_spec, settings)
    (paths.extracted_dir / "notes.txt").write_text("mine", encoding="utf-8")

    result = verify_dataset(toy_spec, paths)

    assert result.status is DatasetStatus.VALID
    assert result.warnings == ["unexpected file: notes.txt"]


def test_corrupted_archive_is_reported_and_downloaded_again(
    toy_spec: DatasetSpec, settings: Settings, server: FakeServer
) -> None:
    acquire(toy_spec, settings, server)
    paths = paths_for(toy_spec, settings)
    archive = paths.archive_path(toy_spec)
    archive.write_bytes(archive.read_bytes()[:-10] + b"0123456789")

    broken = verify_dataset(toy_spec, paths)
    assert broken.status is DatasetStatus.INVALID
    assert broken.issues == ["corrupted archive: toy.zip"]

    server.requests.clear()
    repaired = acquire(toy_spec, settings, server)

    assert repaired.action is AcquisitionAction.DOWNLOADED
    assert len(server.requests) == 1
    assert verify_dataset(toy_spec, paths).status is DatasetStatus.VALID


def test_deleted_archive_is_only_a_warning(
    toy_spec: DatasetSpec, settings: Settings, server: FakeServer
) -> None:
    acquire(toy_spec, settings, server)
    paths = paths_for(toy_spec, settings)
    paths.archive_path(toy_spec).unlink()

    result = verify_dataset(toy_spec, paths)

    assert result.status is DatasetStatus.VALID
    assert "original archive is not kept locally" in result.warnings[0]


def test_missing_manifest_marks_dataset_invalid(
    toy_spec: DatasetSpec, settings: Settings, server: FakeServer
) -> None:
    acquire(toy_spec, settings, server)
    paths = paths_for(toy_spec, settings)
    paths.manifest_path.unlink()

    result = verify_dataset(toy_spec, paths)

    assert result.status is DatasetStatus.INVALID
    assert "MANIFEST.json is missing" in result.issues[0]


def test_force_re_extracts_a_valid_dataset(
    toy_spec: DatasetSpec, settings: Settings, server: FakeServer
) -> None:
    acquire(toy_spec, settings, server)
    server.requests.clear()

    result = acquire(toy_spec, settings, server, force=True)

    assert result.action is AcquisitionAction.EXTRACTED
    assert server.requests == []


def test_upstream_change_is_refused(toy_spec: DatasetSpec, settings: Settings) -> None:
    """If the publisher replaces the file, acquisition stops instead of
    silently accepting different data."""
    changed = FakeServer(make_zip_bytes({"data.csv": b"a,b\n0,0\n"}))

    with pytest.raises(DownloadError):
        acquire(toy_spec, settings, changed)

    paths = paths_for(toy_spec, settings)
    assert not paths.extracted_dir.exists()
    assert not paths.manifest_path.exists()


def test_same_size_upstream_change_is_a_checksum_error(
    toy_spec: DatasetSpec, toy_archive: bytes, settings: Settings
) -> None:
    tampered = bytearray(toy_archive)
    tampered[-1] ^= 0xFF

    with pytest.raises(ChecksumMismatchError):
        acquire(toy_spec, settings, FakeServer(bytes(tampered)))


def test_archive_with_bad_content_never_becomes_the_live_dataset(settings: Settings) -> None:
    archive = make_zip_bytes({"data.csv": b"wrong,header\n", "docs/readme.txt": b"x"})
    spec = make_toy_spec(archive, pinned=False)

    with pytest.raises(ExtractionError, match="unexpected header"):
        acquire(spec, settings, FakeServer(archive))

    paths = paths_for(spec, settings)
    assert not paths.extracted_dir.exists()
    assert not paths.staging_dir.exists()
    assert not paths.manifest_path.exists()
    assert verify_dataset(spec, paths).status is DatasetStatus.NOT_DOWNLOADED


def test_failed_repair_keeps_the_previous_valid_dataset(
    toy_spec: DatasetSpec, settings: Settings, server: FakeServer
) -> None:
    acquire(toy_spec, settings, server)
    paths = paths_for(toy_spec, settings)
    server.statuses = [404]
    paths.archive_path(toy_spec).unlink()

    with pytest.raises(DownloadError):
        acquire(toy_spec, settings, server, force=True)

    assert verify_dataset(toy_spec, paths).status is DatasetStatus.VALID


def test_unpinned_dataset_is_verified_against_its_manifest(
    toy_archive: bytes, settings: Settings, server: FakeServer
) -> None:
    spec = make_toy_spec(toy_archive, pinned=False)
    acquire(spec, settings, server)
    paths = paths_for(spec, settings)
    assert verify_dataset(spec, paths).status is DatasetStatus.VALID

    overwrite(paths.extracted_dir / "docs" / "readme.txt", b"TOY DATASET\n")

    result = verify_dataset(spec, paths)
    assert result.issues == ["checksum mismatch (file was modified): docs/readme.txt"]


def test_nested_archive_dataset_is_acquired(settings: Settings) -> None:
    inner = make_zip_bytes(
        {"inner dir/data.csv": TOY_CSV, "inner dir/docs/readme.txt": b"toy dataset\n"}
    )
    outer = make_zip_bytes({"Wrapper/inner.zip": inner})
    spec = make_toy_spec(outer, inner_archives=("Wrapper/inner.zip",), strip_prefix="inner dir")

    result = acquire(spec, settings, FakeServer(outer))

    assert result.verification.status is DatasetStatus.VALID
    assert result.verification.file_count == 2
