"""Configurable MLOps policies of the API (set as JSON in the environment).

* :class:`RetrainPolicy`: when drift or measured performance loss may start a
  retraining, and what labelled data it needs.
* :class:`PerformancePolicy`: how much ground truth a verdict on live
  performance needs, and what counts as a drop.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class RetrainPolicy(BaseModel):
    """When the monitor may queue a retraining on its own.

    Drift alone never retrains: drifted inputs say nothing about the correct
    labels. A retraining is queued only when there is also enough newly
    labelled data (observations with a recorded outcome) to learn from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    auto_retrain: bool = False
    """Queue retraining automatically when the conditions hold. Off: the drift
    report only records the recommendation."""
    min_drifted_features: int = Field(default=2, ge=1)
    consecutive_reports: int = Field(default=3, ge=1)
    """The drift condition must hold in this many consecutive scheduled checks."""
    cooldown_hours: float = Field(default=24.0, ge=0)
    """No automatic retraining of a task within this time after the last one."""
    min_new_labels: int = Field(default=30, ge=1)
    """Labelled outcomes recorded since the production model was deployed."""
    allow_simulated_labels: bool = False
    """Use the simulator's ground truth as training labels (marked as such)."""
    min_failures: int = Field(default=3, ge=0)
    min_non_failures: int = Field(default=3, ge=0)


class PerformancePolicy(BaseModel):
    """When live ground truth is enough for a verdict, and what counts as a drop."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_labels: int = Field(default=30, ge=1)
    min_failures: int = Field(default=5, ge=1)
    max_recall_drop: float = Field(default=0.10, ge=0, le=1)
    """Recall more than this below the model's held-out test recall is a degradation."""
    max_precision_drop: float = Field(default=0.15, ge=0, le=1)
    min_rul_points: int = Field(default=30, ge=1)
    max_rul_mae_increase: float = Field(default=0.25, ge=0)
    """Held-out RUL MAE more than this fraction above the test MAE is a degradation."""
