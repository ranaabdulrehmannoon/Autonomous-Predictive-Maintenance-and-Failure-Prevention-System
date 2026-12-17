"""Idempotent dataset acquisition: download, extract, verify, record provenance."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

import httpx

from predmaint import __version__
from predmaint.config import Settings
from predmaint.data.download import download_file
from predmaint.data.errors import ExtractionError
from predmaint.data.extract import ensure_free_space, extract_nested
from predmaint.data.integrity import (
    ArchiveRecord,
    Manifest,
    make_tree_read_only,
    remove_tree,
)
from predmaint.data.registry import DatasetSpec
from predmaint.data.verify import (
    DatasetPaths,
    DatasetStatus,
    VerificationResult,
    check_extracted,
    verify_dataset,
)

logger = logging.getLogger(__name__)

USER_AGENT = f"predmaint-data/{__version__} (dataset acquisition tool)"


class AcquisitionAction(StrEnum):
    ALREADY_VALID = "already valid"
    """Nothing was downloaded or extracted."""
    EXTRACTED = "extracted from existing archive"
    DOWNLOADED = "downloaded and extracted"


@dataclass(frozen=True)
class AcquisitionResult:
    action: AcquisitionAction
    verification: VerificationResult


def build_http_client(settings: Settings) -> httpx.Client:
    """HTTP client configured from settings; the caller is responsible for closing it."""
    return httpx.Client(
        timeout=httpx.Timeout(settings.download_timeout_seconds),
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    )


def acquire_dataset(
    spec: DatasetSpec,
    settings: Settings,
    *,
    client: httpx.Client,
    force: bool = False,
) -> AcquisitionResult:
    """Make ``spec`` present and verified under ``datasets/raw/<key>/``.

    Safe to run repeatedly: a dataset that already verifies is left untouched,
    a valid archive is not downloaded again, and an interrupted download is
    resumed. Extraction goes to a staging directory that replaces the live one
    only after it has been verified, so a failed run never leaves a
    half-extracted dataset that looks complete.

    Args:
        force: Re-extract (and re-download if the archive is invalid) even
            when the dataset currently verifies.

    Raises:
        DatasetError: Download, extraction, or verification failed.
    """
    paths = DatasetPaths.for_dataset(settings.raw_dir, spec)

    if not force:
        current = verify_dataset(spec, paths)
        if current.status is DatasetStatus.VALID:
            logger.info("%s: already present and verified", spec.key)
            return AcquisitionResult(AcquisitionAction.ALREADY_VALID, current)
        if current.status is DatasetStatus.INVALID:
            logger.warning(
                "%s: existing copy is invalid (%s); repairing",
                spec.key,
                "; ".join(current.issues[:3]),
            )

    paths.root.mkdir(parents=True, exist_ok=True)
    ensure_free_space(paths.root, spec.archive.size_bytes)
    download = download_file(
        spec.archive.url,
        paths.archive_path(spec),
        sha256=spec.archive.sha256,
        size_bytes=spec.archive.size_bytes,
        client=client,
        max_retries=settings.download_max_retries,
    )

    remove_tree(paths.staging_dir)
    try:
        logger.info("%s: extracting %s", spec.key, spec.archive.filename)
        extracted = extract_nested(
            download.path,
            paths.staging_dir,
            inner_archives=spec.inner_archives,
            strip_prefix=spec.strip_prefix,
            expand=spec.expand,
            work_dir=paths.work_dir,
        )
        staged = check_extracted(spec, paths.staging_dir, spec.files or None)
        if staged.issues:
            raise ExtractionError(
                f"{spec.key}: extracted files failed verification: " + "; ".join(staged.issues[:5])
            )
        manifest = Manifest(
            dataset_key=spec.key,
            dataset_name=spec.name,
            data_origin=spec.origin.value,
            source_url=spec.archive.url,
            landing_page=spec.landing_page,
            license=spec.license,
            acquired_at=datetime.now(UTC).replace(microsecond=0),
            tool_version=__version__,
            archive=ArchiveRecord(
                filename=spec.archive.filename,
                size_bytes=download.size_bytes,
                sha256=download.sha256,
            ),
            files=extracted,
        )
    except BaseException:
        remove_tree(paths.staging_dir)
        raise
    finally:
        remove_tree(paths.work_dir)

    # Promote: from here on the dataset directory is replaced as a unit.
    paths.manifest_path.unlink(missing_ok=True)
    remove_tree(paths.extracted_dir)
    paths.staging_dir.rename(paths.extracted_dir)
    make_tree_read_only(paths.extracted_dir)
    manifest.write(paths.manifest_path)

    verification = VerificationResult(
        spec=spec,
        paths=paths,
        status=DatasetStatus.VALID,
        warnings=staged.warnings,
        stats=staged.stats,
        file_count=staged.file_count,
        total_bytes=staged.total_bytes,
        manifest=manifest,
    )
    action = AcquisitionAction.EXTRACTED if download.skipped else AcquisitionAction.DOWNLOADED
    logger.info("%s: %s (%d files)", spec.key, action.value, staged.file_count)
    return AcquisitionResult(action, verification)
