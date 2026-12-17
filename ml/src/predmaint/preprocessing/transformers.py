"""Fitted preprocessing transformers.

Every transformer here follows one rule: **statistics are learned from the
training split only** (``fit``) and then applied unchanged to validation and
test data (``transform``). Fitting on anything else would leak information
about held-out data into the features.

They operate on DataFrames, keep column names, and are plain picklable
objects, so a fitted pipeline can be saved and reused for inference.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from predmaint.data import schemas


class NotFittedError(RuntimeError):
    """A transformer was used before ``fit``."""


class CorrelationFilter:
    """Drop constant columns and one of each pair of near-duplicate columns.

    Columns are considered in the order given, so list the columns you would
    rather keep first (raw measurements before derived ones). A column is
    dropped when its absolute Pearson correlation with an already-kept column
    exceeds ``threshold``.
    """

    def __init__(self, threshold: float = 0.95) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold
        self.kept_: list[str] | None = None
        self.dropped_: dict[str, str] = {}

    def fit(self, frame: pd.DataFrame, columns: Sequence[str]) -> CorrelationFilter:
        names = list(columns)
        position = {name: index for index, name in enumerate(names)}
        correlation = frame[names].corr().abs().to_numpy()
        spread = frame[names].std().to_numpy()
        kept: list[str] = []
        dropped: dict[str, str] = {}
        for column in columns:
            row = position[column]
            if not spread[row] > 0:
                dropped[column] = "constant in the training split"
                continue
            match = next((k for k in kept if correlation[row, position[k]] > self.threshold), None)
            if match is not None:
                dropped[column] = (
                    f"|r| = {correlation[row, position[match]]:.3f} with {match} "
                    f"(threshold {self.threshold})"
                )
            else:
                kept.append(column)
        self.kept_, self.dropped_ = kept, dropped
        return self

    @property
    def kept(self) -> list[str]:
        if self.kept_ is None:
            raise NotFittedError("CorrelationFilter is not fitted")
        return self.kept_


class OperatingConditionEncoder:
    """Assign each row an operating-condition id from its three settings.

    C-MAPSS engines fly in a small number of discrete regimes (one in FD001
    and FD003, six in FD002 and FD004). The settings carry a little noise, so
    they are rounded before being matched. Conditions are numbered in sorted
    order of the rounded settings learned from the training split.
    """

    _DECIMALS = (0, 2, 0)

    def __init__(self) -> None:
        self.conditions_: list[tuple[float, float, float]] | None = None

    def _keys(self, frame: pd.DataFrame) -> pd.DataFrame:
        columns = list(schemas.CMAPSS_SETTING_COLUMNS)
        decimals = dict(zip(columns, self._DECIMALS, strict=True))
        # `+ 0.0` turns -0.0 into 0.0 so both round to the same key.
        return frame[columns].round(decimals) + 0.0

    def fit(self, frame: pd.DataFrame) -> OperatingConditionEncoder:
        unique = self._keys(frame).drop_duplicates()
        self.conditions_ = sorted(
            (float(a), float(b), float(c)) for a, b, c in unique.itertuples(index=False)
        )
        return self

    @property
    def n_conditions(self) -> int:
        if self.conditions_ is None:
            raise NotFittedError("OperatingConditionEncoder is not fitted")
        return len(self.conditions_)

    def transform(self, frame: pd.DataFrame) -> pd.Series[int]:
        """Condition id per row. Raises ``ValueError`` for an unseen regime."""
        if self.conditions_ is None:
            raise NotFittedError("OperatingConditionEncoder is not fitted")
        lookup = {key: index for index, key in enumerate(self.conditions_)}
        keys = self._keys(frame)
        ids = pd.Series(
            [lookup.get(key, -1) for key in keys.itertuples(index=False, name=None)],
            index=frame.index,
            name=schemas.CMAPSS_CONDITION,
            dtype="int64",
        )
        if (ids < 0).any():
            unseen = keys[ids < 0].drop_duplicates().to_numpy().tolist()
            raise ValueError(f"operating conditions not seen during fit: {unseen[:5]}")
        return ids


def select_informative_columns(
    frame: pd.DataFrame, columns: Sequence[str], *, condition: str, min_unique: int = 3
) -> tuple[list[str], dict[str, str]]:
    """Keep columns that take at least ``min_unique`` values in some condition.

    Several C-MAPSS sensors are constant, or flip between two adjacent
    quantisation levels, within an operating regime. They carry no degradation
    signal, and standardising them would turn quantisation noise into
    full-scale features. Returns ``(kept, dropped_with_reason)``.
    """
    counts = frame.groupby(condition)[list(columns)].nunique()
    kept: list[str] = []
    dropped: dict[str, str] = {}
    for column in columns:
        most = int(counts[column].max())
        if most >= min_unique:
            kept.append(column)
        else:
            dropped[column] = (
                f"at most {most} distinct value(s) within an operating condition "
                f"in the training split"
            )
    return kept, dropped


class ConditionScaler:
    """Standardise columns separately within each operating condition.

    In the multi-condition subsets a sensor's level is dominated by the flight
    regime, which hides the much smaller drift caused by wear. Subtracting the
    per-condition mean and dividing by the per-condition standard deviation
    (both from the training split) removes the regime effect. With a single
    condition this is ordinary standardisation.
    """

    def __init__(self) -> None:
        self.columns_: list[str] | None = None
        self.condition_: str = schemas.CMAPSS_CONDITION
        self.mean_: pd.DataFrame | None = None
        self.std_: pd.DataFrame | None = None

    def fit(
        self, frame: pd.DataFrame, columns: Sequence[str], *, condition: str
    ) -> ConditionScaler:
        grouped = frame.groupby(condition)[list(columns)]
        self.columns_ = list(columns)
        self.condition_ = condition
        self.mean_ = grouped.mean()
        # Population std; a column constant within a condition gets std 0.
        self.std_ = grouped.std(ddof=0)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Scaled copy of the fitted columns, indexed like ``frame``.

        A column that was constant within a condition during fit maps to 0.
        """
        if self.columns_ is None or self.mean_ is None or self.std_ is None:
            raise NotFittedError("ConditionScaler is not fitted")
        conditions = frame[self.condition_]
        unseen = sorted(set(conditions.unique()) - set(self.mean_.index))
        if unseen:
            raise ValueError(f"operating conditions not seen during fit: {unseen}")
        mean = self.mean_.reindex(conditions.to_numpy()).to_numpy()
        std = self.std_.reindex(conditions.to_numpy()).to_numpy()
        values = frame[self.columns_].to_numpy(dtype="float64")
        safe = np.where(std > 0, std, 1.0)
        scaled = np.where(std > 0, (values - mean) / safe, 0.0)
        return pd.DataFrame(scaled, index=frame.index, columns=self.columns_)
