"""Feature engineering for NASA C-MAPSS: RUL targets and time-series features.

All time-series features are **causal** (a row only ever uses its own and
earlier cycles of the same engine) and are computed **per engine**, so they
leak neither the future nor another engine's data.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from predmaint.data import schemas

RUL = "rul"
RUL_TARGET = "rul_target"

_UNIT = schemas.CMAPSS_UNIT
_CYCLE = schemas.CMAPSS_CYCLE


# --- Targets -----------------------------------------------------------------------


def run_to_failure_rul(frame: pd.DataFrame) -> pd.Series[int]:
    """RUL for run-to-failure engines: cycles left until the engine's last cycle.

    Training engines run until they fail, so the last recorded cycle is the
    failure and ``RUL = last_cycle - current_cycle`` (0 on the final row).
    """
    last = frame.groupby(_UNIT)[_CYCLE].transform("max")
    return (last - frame[_CYCLE]).rename(RUL).astype("int64")


def truncated_rul(frame: pd.DataFrame, rul_at_end: pd.Series[int]) -> pd.Series[int]:
    """RUL for test engines, whose recordings stop before failure.

    ``rul_at_end`` (indexed by ``unit_number``) is the true RUL at each
    engine's last recorded cycle, so
    ``RUL = rul_at_end[unit] + (last_recorded_cycle - current_cycle)``.

    Raises:
        ValueError: The RUL values do not cover exactly the engines in ``frame``.
    """
    units = set(frame[_UNIT].unique().tolist())
    if units != set(rul_at_end.index.tolist()):
        raise ValueError(
            f"RUL values for {len(rul_at_end)} engines do not match the "
            f"{len(units)} engines in the test data"
        )
    last = frame.groupby(_UNIT)[_CYCLE].transform("max")
    end = frame[_UNIT].map(rul_at_end)
    return (end + last - frame[_CYCLE]).rename(RUL).astype("int64")


def clip_rul(rul: pd.Series[int], maximum: int | None) -> pd.Series[float]:
    """Cap RUL at ``maximum`` (the piecewise-linear target); ``None`` leaves it as is.

    Early in an engine's life there is no measurable degradation, so the true
    RUL (which can exceed 300) cannot be inferred from the sensors. Capping the
    target tells the model "healthy" instead of asking it to guess.
    """
    if maximum is not None and maximum <= 0:
        raise ValueError("RUL clip must be positive")
    clipped = rul if maximum is None else rul.clip(upper=maximum)
    return clipped.astype("float64").rename(RUL_TARGET)


# --- Time-series features ----------------------------------------------------------


def rolling_features(
    frame: pd.DataFrame, columns: Sequence[str], windows: Sequence[int]
) -> pd.DataFrame:
    """Trailing rolling mean and standard deviation per engine.

    For each column and window ``w`` adds ``<column>_mean_<w>`` and
    ``<column>_std_<w>`` over the current and previous ``w - 1`` cycles of the
    same engine. Early cycles use the cycles available so far; the standard
    deviation of a single cycle is defined as 0.
    """
    grouped = frame.groupby(_UNIT, sort=False)[list(columns)]
    parts: list[pd.DataFrame] = []
    for window in windows:
        if window < 2:
            raise ValueError("rolling windows must be at least 2 cycles")
        rolling = grouped.rolling(window, min_periods=1)
        mean = rolling.mean().reset_index(level=0, drop=True)
        std = rolling.std(ddof=0).reset_index(level=0, drop=True)
        parts.append(mean.add_suffix(f"_mean_{window}"))
        parts.append(std.fillna(0.0).add_suffix(f"_std_{window}"))
    return pd.concat(parts, axis=1).loc[frame.index]


def trend_features(frame: pd.DataFrame, columns: Sequence[str], window: int) -> pd.DataFrame:
    """Trailing least-squares slope per engine: ``<column>_slope_<window>``.

    The slope of a straight line fitted to the last ``window`` cycles, in
    units per cycle. It measures how fast a sensor is drifting, which is the
    direct signature of degradation. The first cycle of an engine has slope 0.

    Computed in closed form from rolling sums, which is exact and far faster
    than fitting a line per row.
    """
    if window < 2:
        raise ValueError("trend window must be at least 2 cycles")
    position = frame.groupby(_UNIT, sort=False).cumcount().to_numpy(dtype="float64")
    count = np.minimum(position + 1, window)  # points in the trailing window
    start = position + 1 - count  # position of the window's first point
    # For points j = 0..k-1 in the window: slope = sum((j - mean_j) * x_j) / sum((j - mean_j)^2)
    denominator = count * (count**2 - 1) / 12
    values = frame[list(columns)]
    weighted = values.mul(position, axis=0)
    weighted[_UNIT] = frame[_UNIT].to_numpy()
    plain = values.copy()
    plain[_UNIT] = frame[_UNIT].to_numpy()

    def trailing_sum(data: pd.DataFrame) -> np.ndarray:
        summed = data.groupby(_UNIT, sort=False)[list(columns)].rolling(window, min_periods=1).sum()
        return summed.reset_index(level=0, drop=True).loc[frame.index].to_numpy()

    sum_x = trailing_sum(plain)
    sum_gx = trailing_sum(weighted)  # sum of (global position * x)
    sum_jx = sum_gx - start[:, None] * sum_x  # sum of (window position * x)
    numerator = sum_jx - ((count - 1) / 2)[:, None] * sum_x
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(denominator[:, None] > 0, numerator / denominator[:, None], 0.0)
    return pd.DataFrame(
        slope, index=frame.index, columns=[f"{column}_slope_{window}" for column in columns]
    )


def condition_indicators(condition: pd.Series[int], n_conditions: int) -> pd.DataFrame:
    """One-hot operating-condition columns ``condition_0`` ... ``condition_<n-1>``."""
    values = condition.to_numpy()
    return pd.DataFrame(
        {f"condition_{i}": (values == i).astype("float64") for i in range(n_conditions)},
        index=condition.index,
    )
