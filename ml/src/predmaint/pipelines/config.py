"""Pipeline configuration.

A configuration object fully determines a processed dataset (together with the
raw data and the pipeline code version), which is what makes runs reproducible
and lets each processed dataset be identified by a hash of its inputs.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from predmaint.data import schemas


class _Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Ai4iConfig(_Config):
    """Settings of the AI4I pipeline."""

    seed: int = 42
    """Random seed of the stratified split."""
    val_fraction: float = Field(default=0.15, gt=0, lt=1)
    test_fraction: float = Field(default=0.15, gt=0, lt=1)
    include_type: bool = True
    """Use the product quality type (L/M/H) as a feature. See docs/FEATURES.md."""
    correlation_threshold: float = Field(default=0.98, gt=0, le=1)
    """Drop a numeric feature correlated above this with an already-kept one."""
    supplementary_snapshot: str | None = Field(default=None, pattern=r"^[0-9a-f]{12}$")
    """Labelled production observations to add (see ``predmaint.mlops.labels``).
    The original rows keep exactly the split they have without it; the new
    rows are split separately with the same fractions and seed."""


class CmapssConfig(_Config):
    """Settings of the C-MAPSS pipeline for one subset."""

    subset: str
    seed: int = 42
    """Random seed of the engine-level train/validation split."""
    val_fraction: float = Field(default=0.2, gt=0, lt=1)
    """Share of training *engines* held out for validation."""
    rul_clip: int | None = Field(default=125, gt=0)
    """Cap on the RUL target (piecewise-linear RUL). ``None`` disables clipping."""
    sequence_window: int = Field(default=30, ge=2)
    """Cycles per sliding window for sequence models."""
    rolling_windows: tuple[int, ...] = (5, 20)
    """Window lengths of the rolling mean / standard deviation features."""
    trend_window: int = Field(default=20, ge=2)
    """Window length of the rolling slope features."""
    min_unique: int = Field(default=3, ge=2)
    """A sensor needs this many distinct values within some operating condition
    (in the training engines) to be kept."""

    @field_validator("subset")
    @classmethod
    def _known_subset(cls, value: str) -> str:
        if value not in schemas.CMAPSS_SUBSET_NAMES:
            raise ValueError(f"unknown subset {value!r}; choose from {schemas.CMAPSS_SUBSET_NAMES}")
        return value

    @field_validator("rolling_windows")
    @classmethod
    def _valid_windows(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(window < 2 for window in value) or len(set(value)) != len(value):
            raise ValueError("rolling windows must be distinct and at least 2 cycles")
        return value
