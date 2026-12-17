"""Structured model registry and safe artifact persistence.

Every trained task writes a content-versioned bundle under::

    ml/artifacts/registry/<task>/
    ├── LATEST            newest bundle built (a candidate, not necessarily served)
    ├── lifecycle.json    which version is in production, and its history
    └── <version>/
        ├── metadata.json
        ├── preprocessor.joblib
        └── ...model files (.joblib or .pt)

Which version serves predictions: the production version recorded in
``lifecycle.json`` (managed by :mod:`predmaint.mlops.lifecycle`, which only
promotes a version that passed its acceptance evaluation). Registries created
before lifecycle management have no ``lifecycle.json``; they serve ``LATEST``
until ``predmaint-mlops init`` records it as the production baseline.

Safe loading verifies SHA-256 checksums of every file in ``metadata.json``
before deserializing any model or preprocessor object. PyTorch checkpoints are
always loaded with ``weights_only=True``.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

from predmaint import __version__
from predmaint.data.errors import DatasetError
from predmaint.data.integrity import sha256_file

MODEL_REGISTRY_SCHEMA_VERSION = 1
METADATA_FILE = "metadata.json"
LATEST_FILE = "LATEST"
LIFECYCLE_FILE = "lifecycle.json"
PREPROCESSOR_FILE = "preprocessor.joblib"


class ModelRegistryError(DatasetError):
    """A model artifact is missing, corrupted, or fails verification."""


@dataclass(frozen=True)
class ModelEntry:
    """A verified model registry entry on disk."""

    task: str
    version: str
    directory: Path
    metadata: dict[str, Any]


def ml_environment_info() -> dict[str, str]:
    """Versions of runtime and ML libraries recorded with every model."""
    packages = ("numpy", "pandas", "scikit-learn", "xgboost", "torch", "shap", "joblib", "pyarrow")
    info: dict[str, str] = {"python": platform.python_version(), "predmaint": __version__}
    for name in packages:
        try:
            info[name] = package_version(name)
        except PackageNotFoundError:
            continue
    return info


def compute_model_version(
    *,
    task: str,
    dataset_version: str,
    config: Mapping[str, Any],
) -> str:
    """Deterministic 12-character version identifier for a model training run."""
    payload = {
        "schema_version": MODEL_REGISTRY_SCHEMA_VERSION,
        "task": task,
        "dataset_version": dataset_version,
        "config": dict(config),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return digest[:12]


def read_lifecycle(task_dir: Path) -> dict[str, Any] | None:
    """The lifecycle record of a task, or ``None`` when it has none yet."""
    path = task_dir / LIFECYCLE_FILE
    if not path.is_file():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def protected_versions(task_dir: Path) -> set[str]:
    """Versions that are or have been in production.

    Their bundles must never change: they are what rollback returns to.
    """
    lifecycle = read_lifecycle(task_dir)
    if lifecycle is None:
        return set()
    versions = {str(event["version"]) for event in lifecycle.get("history", [])}
    if lifecycle.get("production"):
        versions.add(str(lifecycle["production"]))
    return versions


def serving_version(registry_root: Path, task: str) -> str:
    """The version that serves predictions for ``task``.

    The production version from ``lifecycle.json``; ``LATEST`` only for a
    registry that predates lifecycle management.
    """
    parent = registry_root / task
    lifecycle = read_lifecycle(parent)
    if lifecycle is not None:
        production = lifecycle.get("production")
        if not production:
            raise ModelRegistryError(
                f"No model is in production for task {task!r}. Evaluate a candidate and "
                "promote it with `predmaint-mlops promote`."
            )
        return str(production)
    latest = parent / LATEST_FILE
    if not latest.is_file():
        raise ModelRegistryError(
            f"No trained model registered for task {task!r} in {parent}. "
            "Run `predmaint-train` first."
        )
    return latest.read_text(encoding="utf-8").strip()


class ModelArtifactWriter:
    """Writes one versioned model bundle atomically.

    Files are staged in ``<version>.tmp`` and promoted to ``<version>`` only
    after all model files and ``metadata.json`` (including SHA-256 checksums)
    are written cleanly.
    """

    def __init__(self, registry_root: Path, task: str, version: str) -> None:
        self.task = task
        self.version = version
        self.parent = registry_root / task
        self.final_directory = self.parent / version
        self.directory = self.parent / f"{version}.tmp"
        self._metadata: dict[str, Any] = {}

    def __enter__(self) -> ModelArtifactWriter:
        if self.final_directory.exists() and self.version in protected_versions(self.parent):
            raise ModelRegistryError(
                f"{self.task}@{self.version} is or was in production; its bundle is kept "
                "unchanged so rollback stays possible. Change the configuration or data to "
                "train a new version instead of overwriting this one."
            )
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
            if path.is_file()
        }
        metadata = {
            "schema_version": MODEL_REGISTRY_SCHEMA_VERSION,
            "task": self.task,
            "model_version": self.version,
            "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "environment": ml_environment_info(),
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


def is_model_built(registry_root: Path, task: str, version: str) -> bool:
    return (registry_root / task / version / METADATA_FILE).is_file()


def resolve_model_directory(registry_root: Path, task: str, version: str | None = None) -> Path:
    """Resolve the directory of ``version`` (the serving version when ``None``)."""
    parent = registry_root / task
    if version is None:
        version = serving_version(registry_root, task)
    directory = parent / version
    if not (directory / METADATA_FILE).is_file():
        raise ModelRegistryError(
            f"Model version {version!r} for task {task!r} not found in {parent}"
        )
    return directory


def load_model_metadata(directory: Path) -> dict[str, Any]:
    path = directory / METADATA_FILE
    if not path.is_file():
        raise ModelRegistryError(f"Missing {METADATA_FILE} in {directory}")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


@lru_cache(maxsize=4096)
def _sha256_for(path: str, size: int, mtime_ns: int, ctime_ns: int) -> str:
    return sha256_file(Path(path))


def _verified_sha256(path: Path, info: os.stat_result | None = None) -> str:
    """SHA-256 of a bundle file, computed once per process per file version.

    Keyed by size, modification time and status-change time: any write to the
    file changes the change time (which a user cannot set back), so a modified
    file is always hashed again. This halves start-up time, when the registry
    sync and the model warm-up both verify every bundle.
    """
    info = info or path.stat()
    return _sha256_for(str(path.absolute()), info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def verify_model_files(directory: Path) -> list[str]:
    """Verify every artifact file against its pinned size and SHA-256 in metadata.json."""
    metadata = load_model_metadata(directory)
    files: Mapping[str, Mapping[str, Any]] = metadata.get("files", {})
    if not files:
        return ["metadata contains no file records"]
    problems: list[str] = []
    for name, record in files.items():
        path = directory / name
        # One stat per file: on container bind mounts each one costs milliseconds.
        try:
            info = path.stat()
        except FileNotFoundError:
            problems.append(f"missing file: {name}")
            continue
        if not stat.S_ISREG(info.st_mode):
            problems.append(f"missing file: {name}")
        elif info.st_size != int(record["size_bytes"]):
            problems.append(f"size mismatch: {name}")
        elif _verified_sha256(path, info) != record["sha256"]:
            problems.append(f"checksum mismatch: {name}")
    return problems


def load_verified_entry(registry_root: Path, task: str, version: str | None = None) -> ModelEntry:
    """Load and verify a model registry entry before any artifact is unpickled."""
    directory = resolve_model_directory(registry_root, task, version)
    problems = verify_model_files(directory)
    if problems:
        raise ModelRegistryError(
            f"Refusing to load corrupted model {task}@{directory.name}: {'; '.join(problems)}"
        )
    metadata = load_model_metadata(directory)
    return ModelEntry(
        task=task,
        version=str(metadata["model_version"]),
        directory=directory,
        metadata=metadata,
    )


def list_registered_models(
    registry_root: Path, *, tasks: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    """List tasks and versions in ``registry_root`` with integrity status.

    ``tasks`` limits the listing (and its checksum verification) to those tasks.
    """
    if not registry_root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for task_dir in sorted(p for p in registry_root.iterdir() if p.is_dir()):
        if tasks is not None and task_dir.name not in tasks:
            continue
        task = task_dir.name
        latest_file = task_dir / LATEST_FILE
        latest = latest_file.read_text(encoding="utf-8").strip() if latest_file.is_file() else None
        lifecycle = read_lifecycle(task_dir)
        production = (lifecycle or {}).get("production") if lifecycle is not None else latest
        ever_served = protected_versions(task_dir)
        for ver_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
            if not (ver_dir / METADATA_FILE).is_file():
                continue
            meta = load_model_metadata(ver_dir)
            problems = verify_model_files(ver_dir)
            entries.append(
                {
                    "task": task,
                    "version": ver_dir.name,
                    "is_latest": ver_dir.name == latest,
                    "is_production": ver_dir.name == production,
                    "was_production": ver_dir.name in ever_served,
                    "created_at": meta.get("created_at"),
                    "dataset_version": meta.get("dataset_version"),
                    "selected_model": meta.get("selected_model"),
                    "ok": not problems,
                    "problems": problems,
                }
            )
    return entries


def validate_feature_alignment(
    frame_columns: Sequence[str], expected_columns: Sequence[str]
) -> None:
    """Ensure inference feature columns match the exact names and order from training."""
    if list(frame_columns) != list(expected_columns):
        missing = [c for c in expected_columns if c not in frame_columns]
        extra = [c for c in frame_columns if c not in expected_columns]
        order_ok = set(frame_columns) == set(expected_columns)
        raise ModelRegistryError(
            f"Feature mismatch between training and inference "
            f"(missing={missing}, extra={extra}, order_matches={order_ok})"
        )
