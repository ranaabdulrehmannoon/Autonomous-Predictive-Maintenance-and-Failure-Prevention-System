"""Reproducible dataset splits.

Two different problems need two different splits:

* AI4I rows are independent observations, so a stratified random split is
  correct and keeps the rare failure class represented in every part.
* C-MAPSS rows belong to engines. Rows (and sliding windows) from one engine
  are highly correlated, so the split must be made *by engine*: every engine is
  entirely in training or entirely in validation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class ThreeWaySplit:
    """Row positions (``iloc`` indices) of each part, each sorted ascending."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"train": self.train, "val": self.val, "test": self.test}


def stratified_three_way_split(
    stratify: pd.Series[int] | pd.Series[str] | Sequence[object],
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> ThreeWaySplit:
    """Split row positions into train/validation/test, preserving class shares.

    Args:
        stratify: One label per row; each part keeps the label proportions.
        val_fraction: Share of all rows for validation.
        test_fraction: Share of all rows for testing.
        seed: Random seed; the same seed and inputs give the same split.
    """
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError("val_fraction and test_fraction must be in (0, 1) and sum to less than 1")
    labels = np.asarray(stratify)
    positions = np.arange(len(labels))
    rest, test = train_test_split(
        positions, test_size=test_fraction, random_state=seed, stratify=labels
    )
    train, val = train_test_split(
        rest,
        test_size=val_fraction / (1 - test_fraction),
        random_state=seed,
        stratify=labels[rest],
    )
    return ThreeWaySplit(np.sort(train), np.sort(val), np.sort(test))


def split_units(
    units: Sequence[int] | np.ndarray, *, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split engine identifiers into training and validation engines.

    Returns ``(train_units, val_units)``, both sorted. At least one engine is
    placed in each part.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    unique = np.unique(np.asarray(units))
    if len(unique) < 2:
        raise ValueError("need at least two engines to make an engine-level split")
    shuffled = np.random.default_rng(seed).permutation(unique)
    n_val = min(max(1, round(len(unique) * val_fraction)), len(unique) - 1)
    return np.sort(shuffled[n_val:]), np.sort(shuffled[:n_val])
