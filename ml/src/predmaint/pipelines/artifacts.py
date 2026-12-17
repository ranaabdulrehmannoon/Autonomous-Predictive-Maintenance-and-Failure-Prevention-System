"""Versioned storage of processed datasets.

A processed dataset is identified by a **version**: a hash of everything that
determines its content (pipeline code version, configuration, and the SHA-256
of every raw input file). The same inputs always map to the same version and
directory, so re-running a pipeline is a no-op, and changing any input produces
a new directory instead of silently overwriting data a model was trained on.

Layout::

    datasets/processed/<dataset>/[<subset>/]
    ├── LATEST                 name of the most recently built version
    └── <version>/
        ├── metadata.json      config, provenance, features, checks, file checksums
        └── ...data files

Datasets are written to ``<version>.tmp`` and renamed when complete, so a
version directory that exists is always whole.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from predmaint import __version__
from predmaint.data.errors import DatasetError
from predmaint.data.integrity import Manifest, sha256_file

PIPELINE_VERSION = 1
"""Bump when pipeline logic changes in a way that alters the output for the
same configuration, so older processed datasets are not mistaken for current."""

METADATA_FILE = "metadata.json"
LATEST_FILE = "LATEST"


@dataclass(frozen=True)
class PipelineResult:
    version: str
    directory: Path
    metadata: dict[str, Any]
    built: bool
    """False when this version already existed and nothing was recomputed."""


class ProcessedDatasetError(DatasetError):
    """A processed dataset is missing or unusable."""


def raw_file_records(
    raw_dir: Path, dataset_key: str, filenames: Sequence[str]
) -> list[dict[str, Any]]:
    """Identity (path, size, SHA-256) of the raw files a pipeline reads.

    Taken from the acquisition manifest, which was verified at download time,
    so the pipeline does not need to re-hash the raw data on every run.
    """
    manifest_path = raw_dir / dataset_key / "MANIFEST.json"
    if not manifest_path.exists():
        raise ProcessedDatasetError(
            f"Dataset '{dataset_key}' is not downloaded. "
            f"Run `predmaint-data download {dataset_key}`."
        )
    records = {record.path: record for record in Manifest.read(manifest_path).files}
    missing = [name for name in filenames if name not in records]
    if missing:
        raise ProcessedDatasetError(f"{dataset_key}: manifest has no record of {missing}")
    return [
        {
            "dataset": dataset_key,
            "path": name,
            "size_bytes": records[name].size_bytes,
            "sha256": records[name].sha256,
        }
        for name in filenames
    ]


def compute_version(config: BaseModel, raw_files: Sequence[dict[str, Any]]) -> str:
    """Deterministic 12-character identifier of a processed dataset."""
    config_payload = config.model_dump(mode="json")
    # Settings added later with a ``None`` default leave the version of every
    # dataset built before them unchanged.
    for optional in ("supplementary_snapshot",):
        if config_payload.get(optional, "") is None:
            config_payload.pop(optional)
    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "config": config_payload,
        "raw": [[record["path"], record["sha256"]] for record in raw_files],
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return digest[:12]


def environment_info() -> dict[str, str]:
    """Versions of the libraries that influence numeric results."""
    packages = ("numpy", "pandas", "scikit-learn", "pyarrow")
    return {
        "python": platform.python_version(),
        "predmaint": __version__,
        **{name: package_version(name) for name in packages},
    }


class ArtifactWriter:
    """Writes one processed dataset version atomically.

    Use as a context manager: files are written into ``self.directory`` (a
    temporary directory), and on a clean exit the metadata is written, the
    directory is renamed to its final name, and ``LATEST`` is updated. On an
    exception nothing is left behind.
    """

    def __init__(self, parent: Path, version: str) -> None:
        self.parent = parent
        self.version = version
        self.final_directory = parent / version
        self.directory = parent / f"{version}.tmp"
        self._metadata: dict[str, Any] = {}

    def __enter__(self) -> ArtifactWriter:
        self.parent.mkdir(parents=True, exist_ok=True)
        if self.directory.exists():
            shutil.rmtree(self.directory)
        self.directory.mkdir()
        return self

    def set_metadata(self, **entries: Any) -> None:
        self._metadata.update(entries)

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc_type is not None:
            shutil.rmtree(self.directory, ignore_errors=True)
            return
        files = {
            path.name: {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in sorted(self.directory.iterdir())
        }
        metadata = {
            "version": self.version,
            "pipeline_version": PIPELINE_VERSION,
            "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "environment": environment_info(),
            **self._metadata,
            "files": files,
        }
        (self.directory / METADATA_FILE).write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        if self.final_directory.exists():
            shutil.rmtree(self.final_directory)
        self.directory.rename(self.final_directory)
        (self.parent / LATEST_FILE).write_text(self.version + "\n", encoding="utf-8")


def is_built(parent: Path, version: str) -> bool:
    return (parent / version / METADATA_FILE).is_file()


def mark_latest(parent: Path, version: str) -> None:
    (parent / LATEST_FILE).write_text(version + "\n", encoding="utf-8")


def resolve_directory(parent: Path, version: str | None = None) -> Path:
    """Directory of ``version``, or of the latest built version when ``None``."""
    if version is None:
        latest = parent / LATEST_FILE
        if not latest.is_file():
            raise ProcessedDatasetError(
                f"No processed dataset in {parent}. Run `predmaint-pipeline prepare` first."
            )
        version = latest.read_text(encoding="utf-8").strip()
    directory = parent / version
    if not (directory / METADATA_FILE).is_file():
        raise ProcessedDatasetError(f"Processed dataset version {version!r} not found in {parent}")
    return directory


def load_metadata(directory: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))
    return metadata


def verify_files(directory: Path) -> list[str]:
    """Compare a version's files with the checksums in its metadata.

    Returns a list of problems (empty when everything matches).
    """
    metadata = load_metadata(directory)
    problems: list[str] = []
    for name, record in metadata["files"].items():
        path = directory / name
        if not path.is_file():
            problems.append(f"missing file: {name}")
        elif sha256_file(path) != record["sha256"]:
            problems.append(f"checksum mismatch: {name}")
    return problems
