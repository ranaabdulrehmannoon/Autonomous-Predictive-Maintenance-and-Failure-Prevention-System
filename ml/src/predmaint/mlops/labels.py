"""Newly labelled observations for retraining the failure classifier.

The AI4I classifier learns from observations with a known outcome. Production
data only becomes training data once someone (or, for simulated machines, the
simulator's recorded ground truth) states the outcome of a specific
observation. Unlabelled readings are never given a label here: a reading
without a recorded outcome is simply not part of a snapshot.

A **snapshot** freezes a validated set of labelled observations::

    datasets/raw/ai4i_supplementary/<snapshot_id>/
    ├── observations.csv   AI4I columns (snake_case) + provenance columns
    └── snapshot.json      SHA-256 of the CSV, counts, label origins, validation report

The id is a hash of the CSV content, so the same observations always give the
same snapshot (and the same processed dataset and model version), and a
snapshot never changes once written. The AI4I pipeline includes one through
``Ai4iConfig.supplementary_snapshot``; supplementary rows get identifiers from
:data:`UDI_OFFSET` up so they can never collide with the original dataset.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from predmaint.config import Settings
from predmaint.data import schemas
from predmaint.data.integrity import sha256_file
from predmaint.models.registry import ModelRegistryError

SUPPLEMENTARY_DIR = "ai4i_supplementary"
OBSERVATIONS_FILE = "observations.csv"
SNAPSHOT_FILE = "snapshot.json"
UDI_OFFSET = 1_000_000
"""Supplementary rows have ``udi = UDI_OFFSET + outcome_id``."""

LabelOrigin = Literal["recorded", "simulated", "dataset"]
"""``recorded``: the outcome of a real (sensor) observation, entered by a person.
``simulated``: the simulator's ground truth for a simulated observation.
``dataset``: the published label of a replayed public-dataset observation."""

PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "air_temperature_k": (250.0, 350.0),
    "process_temperature_k": (250.0, 400.0),
    "rotational_speed_rpm": (1.0, 10_000.0),
    "torque_nm": (0.0, 200.0),
    "tool_wear_min": (0.0, 1_000.0),
}
"""Values outside these limits are measurement errors, not new operating states.
Values inside them but outside the training range are kept: they are exactly
the new data a retrained model should learn from."""

PROVENANCE_COLUMNS = ("label_origin", "outcome_id", "observed_at")
CSV_COLUMNS = (
    "udi",
    "product_id",
    schemas.AI4I_TYPE,
    *schemas.AI4I_SENSORS,
    schemas.AI4I_LABEL,
    *schemas.AI4I_MODE_LABELS,
    *PROVENANCE_COLUMNS,
)


class SnapshotError(ModelRegistryError):
    """A labelled snapshot is missing, corrupted, or invalid."""


class LabelledObservation(BaseModel):
    """One observation with its recorded outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome_id: int = Field(gt=0)
    type: Literal["L", "M", "H"]
    air_temperature_k: float
    process_temperature_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float
    machine_failure: bool
    failure_mode: Literal["twf", "hdf", "pwf", "osf", "rnf"] | None = None
    label_origin: LabelOrigin
    observed_at: datetime

    @field_validator(*PHYSICAL_BOUNDS)
    @classmethod
    def _physical(cls, value: float, info: Any) -> float:
        low, high = PHYSICAL_BOUNDS[info.field_name]
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{value} is outside the physical range {low}..{high}")
        return value


class LabelPolicy(BaseModel):
    """What a snapshot must satisfy before it may be used for training."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allow_simulated: bool = False
    """Simulated ground truth is a label from a model of the machine, not an
    observed failure. Off by default; when on, the snapshot says so."""
    min_rows: int = Field(default=30, ge=1)
    min_failures: int = Field(default=3, ge=0)
    min_non_failures: int = Field(default=3, ge=0)


def _input_key(row: Mapping[Any, Any]) -> tuple[Any, ...]:
    return (
        str(row["type"]),
        *(round(float(row[name]), 6) for name in schemas.AI4I_SENSORS),
    )


def validate_observations(
    raw_rows: Iterable[dict[str, Any]],
    *,
    base: pd.DataFrame,
    policy: LabelPolicy,
) -> dict[str, Any]:
    """Validate labelled observations before they are frozen into a snapshot.

    ``base`` is the original AI4I data (loaded frame). Rejected rows are
    reported with their reason and left out; the snapshot as a whole passes
    only if enough valid rows of both classes remain. Returns
    ``{"passed", "accepted", "rejected", "checks", "summary"}``.
    """
    accepted: list[LabelledObservation] = []
    rejected: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    base_keys = {
        _input_key(row)
        for row in base[[schemas.AI4I_TYPE, *schemas.AI4I_SENSORS]]
        .astype({schemas.AI4I_TYPE: str})
        .to_dict(orient="records")
    }
    labels_by_input: dict[tuple[Any, ...], set[bool]] = {}
    for raw in raw_rows:
        outcome_id = raw.get("outcome_id")
        try:
            observation = LabelledObservation.model_validate(raw)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            rejected.append({"outcome_id": outcome_id, "reason": f"invalid: {problems}"})
            continue
        if observation.outcome_id in seen_ids:
            rejected.append({"outcome_id": outcome_id, "reason": "duplicate outcome id"})
            continue
        seen_ids.add(observation.outcome_id)
        if observation.label_origin == "simulated" and not policy.allow_simulated:
            rejected.append(
                {"outcome_id": outcome_id, "reason": "simulated label (not allowed by policy)"}
            )
            continue
        if observation.failure_mode is not None and not observation.machine_failure:
            rejected.append(
                {"outcome_id": outcome_id, "reason": "failure mode given without a failure"}
            )
            continue
        key = _input_key(observation.model_dump())
        if key in base_keys:
            rejected.append(
                {
                    "outcome_id": outcome_id,
                    "reason": "identical to an observation already in the training dataset",
                }
            )
            continue
        labels_by_input.setdefault(key, set()).add(observation.machine_failure)
        accepted.append(observation)

    conflicting = {key for key, labels in labels_by_input.items() if len(labels) > 1}
    if conflicting:
        keep = []
        for observation in accepted:
            if _input_key(observation.model_dump()) in conflicting:
                rejected.append(
                    {
                        "outcome_id": observation.outcome_id,
                        "reason": "the same inputs were labelled both failure and no failure",
                    }
                )
            else:
                keep.append(observation)
        accepted = keep

    failures = sum(o.machine_failure for o in accepted)
    non_failures = len(accepted) - failures
    origins: dict[str, int] = {}
    for observation in accepted:
        origins[observation.label_origin] = origins.get(observation.label_origin, 0) + 1
    checks = [
        {
            "name": "enough_rows",
            "passed": len(accepted) >= policy.min_rows,
            "detail": f"{len(accepted)} valid rows (minimum {policy.min_rows})",
        },
        {
            "name": "enough_failures",
            "passed": failures >= policy.min_failures,
            "detail": f"{failures} failures (minimum {policy.min_failures})",
        },
        {
            "name": "enough_non_failures",
            "passed": non_failures >= policy.min_non_failures,
            "detail": f"{non_failures} non-failures (minimum {policy.min_non_failures})",
        },
    ]
    return {
        "passed": all(c["passed"] for c in checks),
        "accepted": accepted,
        "rejected": rejected,
        "checks": checks,
        "summary": {
            "received": len(accepted) + len(rejected),
            "accepted": len(accepted),
            "rejected": len(rejected),
            "failures": failures,
            "non_failures": non_failures,
            "label_origins": origins,
            "policy": policy.model_dump(),
        },
    }


def _frame(observations: Sequence[LabelledObservation]) -> pd.DataFrame:
    records = []
    for o in sorted(observations, key=lambda item: item.outcome_id):
        records.append(
            {
                "udi": UDI_OFFSET + o.outcome_id,
                "product_id": f"SUPP-{o.outcome_id}",
                schemas.AI4I_TYPE: o.type,
                **{name: float(getattr(o, name)) for name in schemas.AI4I_SENSORS},
                schemas.AI4I_LABEL: int(o.machine_failure),
                **{mode: int(o.failure_mode == mode) for mode in schemas.AI4I_MODE_LABELS},
                "label_origin": o.label_origin,
                "outcome_id": o.outcome_id,
                "observed_at": o.observed_at.astimezone(UTC).isoformat(),
            }
        )
    return pd.DataFrame.from_records(records, columns=list(CSV_COLUMNS))


def snapshot_dir(settings: Settings, snapshot_id: str) -> Path:
    if not (len(snapshot_id) == 12 and all(c in "0123456789abcdef" for c in snapshot_id)):
        raise SnapshotError(f"Invalid snapshot id {snapshot_id!r}.")
    return settings.raw_dir / SUPPLEMENTARY_DIR / snapshot_id


def write_snapshot(
    settings: Settings,
    observations: Sequence[LabelledObservation],
    *,
    validation: dict[str, Any],
    created_by: str,
) -> str:
    """Freeze validated observations; returns the snapshot id (existing ones are reused)."""
    if not observations:
        raise SnapshotError("A snapshot needs at least one observation.")
    buffer = io.StringIO()
    _frame(observations).to_csv(buffer, index=False, lineterminator="\n")
    content = buffer.getvalue().encode("utf-8")
    snapshot_id = hashlib.sha256(content).hexdigest()[:12]
    directory = snapshot_dir(settings, snapshot_id)
    if (directory / SNAPSHOT_FILE).is_file():
        return snapshot_id
    staging = directory.with_name(f"{snapshot_id}.{os.getpid()}.tmp")
    staging.mkdir(parents=True, exist_ok=True)
    (staging / OBSERVATIONS_FILE).write_bytes(content)
    summary = {k: v for k, v in validation.items() if k not in ("accepted",)}
    metadata = {
        "snapshot_id": snapshot_id,
        "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "created_by": created_by,
        "file": OBSERVATIONS_FILE,
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
        "rows": len(observations),
        "validation": summary,
        "note": "Each row is an observation with a recorded outcome. label_origin says "
        "whether the outcome was recorded for a real observation or is simulator ground truth.",
    }
    (staging / SNAPSHOT_FILE).write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    if directory.exists():  # a concurrent writer finished first
        for path in staging.iterdir():
            path.unlink()
        staging.rmdir()
        return snapshot_id
    staging.rename(directory)
    return snapshot_id


def snapshot_metadata(settings: Settings, snapshot_id: str) -> dict[str, Any]:
    path = snapshot_dir(settings, snapshot_id) / SNAPSHOT_FILE
    if not path.is_file():
        raise SnapshotError(f"Labelled snapshot {snapshot_id} does not exist.")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def snapshot_file_record(settings: Settings, snapshot_id: str) -> dict[str, Any]:
    """Identity of the snapshot's CSV, verified against its recorded checksum."""
    metadata = snapshot_metadata(settings, snapshot_id)
    path = snapshot_dir(settings, snapshot_id) / OBSERVATIONS_FILE
    if not path.is_file() or sha256_file(path) != metadata["sha256"]:
        raise SnapshotError(f"Labelled snapshot {snapshot_id} is corrupted (checksum mismatch).")
    return {
        "dataset": SUPPLEMENTARY_DIR,
        "path": f"{snapshot_id}/{OBSERVATIONS_FILE}",
        "size_bytes": metadata["size_bytes"],
        "sha256": metadata["sha256"],
    }


def load_snapshot(settings: Settings, snapshot_id: str) -> pd.DataFrame:
    """The snapshot's rows in the same layout and dtypes as :func:`load_ai4i`."""
    snapshot_file_record(settings, snapshot_id)  # verifies the checksum
    frame = pd.read_csv(snapshot_dir(settings, snapshot_id) / OBSERVATIONS_FILE)
    if tuple(frame.columns) != CSV_COLUMNS:
        raise SnapshotError(f"Labelled snapshot {snapshot_id} has unexpected columns.")
    for column in schemas.AI4I_SENSORS:
        frame[column] = frame[column].astype("float64")
    for column in ("udi", schemas.AI4I_LABEL, *schemas.AI4I_MODE_LABELS):
        frame[column] = frame[column].astype("int64")
    frame["product_id"] = frame["product_id"].astype("string")
    frame[schemas.AI4I_TYPE] = pd.Categorical(
        frame[schemas.AI4I_TYPE], categories=list(schemas.AI4I_TYPE_ORDER), ordered=True
    )
    return frame
