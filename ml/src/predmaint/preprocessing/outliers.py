"""Outlier analysis.

This module *describes* outliers; it never removes them. In maintenance data
the extreme readings are frequently the failures themselves, so dropping them
would delete exactly the cases the models must learn. The summary reports how
failure rates differ between outlying and ordinary rows so that decision can be
made with evidence.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def iqr_bounds(values: pd.Series[float], k: float = 1.5) -> tuple[float, float]:
    """Tukey fences: ``[Q1 - k*IQR, Q3 + k*IQR]``."""
    q1, q3 = float(values.quantile(0.25)), float(values.quantile(0.75))
    spread = q3 - q1
    return q1 - k * spread, q3 + k * spread


def iqr_outlier_mask(values: pd.Series[float], k: float = 1.5) -> pd.Series[bool]:
    """True where a value lies outside the Tukey fences."""
    low, high = iqr_bounds(values, k)
    return (values < low) | (values > high)


def outlier_summary(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    target: str | None = None,
    k: float = 1.5,
) -> pd.DataFrame:
    """Per-column outlier counts and, with ``target``, failure rates in and out.

    Returns one row per column with the fences, the number and share of
    outliers, and (when a binary ``target`` is given) the target rate among
    outliers, among the remaining rows, and the share of all positives that
    removing the outliers would discard.
    """
    rows = []
    for column in columns:
        values = frame[column]
        low, high = iqr_bounds(values, k)
        mask = (values < low) | (values > high)
        row: dict[str, float | int | str] = {
            "column": column,
            "lower_fence": low,
            "upper_fence": high,
            "outliers": int(mask.sum()),
            "outlier_share": float(mask.mean()),
        }
        if target is not None:
            positives = frame[target] == 1
            row["target_rate_outliers"] = float(positives[mask].mean()) if mask.any() else 0.0
            row["target_rate_inliers"] = float(positives[~mask].mean())
            row["positives_among_outliers"] = int((positives & mask).sum())
            row["share_of_positives_lost_if_removed"] = (
                float((positives & mask).sum() / positives.sum()) if positives.any() else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("column")


def any_outlier_mask(
    frame: pd.DataFrame, columns: Sequence[str], k: float = 1.5
) -> pd.Series[bool]:
    """True for rows that are an outlier in at least one of ``columns``."""
    mask = pd.Series(False, index=frame.index)
    for column in columns:
        mask |= iqr_outlier_mask(frame[column], k)
    return mask
