"""Sliding-window sequence generation for recurrent models (LSTM/GRU).

A window is ``length`` consecutive cycles of **one** engine; its target is the
RUL at the window's last cycle. Windows are built engine by engine, so a
window can never span two engines.

Windows of neighbouring cycles overlap almost entirely. That is why the
train/validation split must be made by engine *before* windowing (see
``predmaint.preprocessing.splits.split_units``): splitting windows at random
would put near-copies of training samples into validation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from predmaint.data import schemas

WindowMode = Literal["all", "last"]


@dataclass(frozen=True)
class SequenceSet:
    """Windows and their bookkeeping; all arrays share the first dimension."""

    x: np.ndarray
    """Features, shape ``(n_windows, window, n_features)``, ``float32``."""
    y: np.ndarray
    """Target at each window's last cycle, shape ``(n_windows,)``, ``float32``."""
    unit: np.ndarray
    """Engine each window belongs to."""
    cycle: np.ndarray
    """Cycle number of each window's last row."""
    length: np.ndarray
    """Real (non-padded) cycles in each window; equals ``window`` unless padded."""

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "x": self.x,
            "y": self.y,
            "unit": self.unit,
            "cycle": self.cycle,
            "length": self.length,
        }


def make_windows(
    frame: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str,
    *,
    window: int,
    mode: WindowMode = "all",
    pad_short: bool = True,
) -> SequenceSet:
    """Build sliding windows from per-cycle rows.

    Args:
        frame: Rows ordered by engine and cycle (as loaded).
        feature_columns: Columns that form each time step.
        target_column: Column whose value at the window's last cycle is the target.
        window: Number of cycles per window.
        mode: ``"all"`` yields a window ending at every cycle that has enough
            history (stride 1), for training. ``"last"`` yields exactly one
            window per engine, ending at its final cycle, for evaluating test
            engines.
        pad_short: An engine with fewer than ``window`` cycles cannot fill a
            window. When true it contributes one window ending at its last
            cycle, left-padded by repeating its first cycle, and ``length``
            records the real number of cycles so a model can mask the padding.
            When false such engines are skipped.

    Returns:
        A :class:`SequenceSet`. Windows are ordered by engine, then cycle.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    features = frame[list(feature_columns)].to_numpy(dtype="float32")
    targets = frame[target_column].to_numpy(dtype="float32")
    units = frame[schemas.CMAPSS_UNIT].to_numpy()
    cycles = frame[schemas.CMAPSS_CYCLE].to_numpy()

    # Engines are contiguous blocks of rows; find where each block starts.
    boundaries = np.flatnonzero(np.diff(units)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(units)]))

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    out_units: list[np.ndarray] = []
    out_cycles: list[np.ndarray] = []
    lengths: list[np.ndarray] = []
    for start, end in zip(starts, ends, strict=True):
        block = features[start:end]
        rows = end - start
        if rows < window:
            if not pad_short:
                continue
            padding = np.repeat(block[:1], window - rows, axis=0)
            xs.append(np.concatenate((padding, block))[None])
            last_rows = np.array([end - 1])
            lengths.append(np.array([rows]))
        else:
            # (rows - window + 1, n_features, window) -> (n, window, n_features)
            view = sliding_window_view(block, window, axis=0).transpose(0, 2, 1)
            last_rows = np.arange(start + window - 1, end)
            if mode == "last":
                view, last_rows = view[-1:], last_rows[-1:]
            xs.append(view)
            lengths.append(np.full(len(last_rows), window))
        ys.append(targets[last_rows])
        out_units.append(units[last_rows])
        out_cycles.append(cycles[last_rows])

    if not xs:
        empty = np.empty((0, window, len(feature_columns)), dtype="float32")
        none = np.empty(0, dtype="int64")
        return SequenceSet(empty, np.empty(0, dtype="float32"), none, none, none)
    return SequenceSet(
        x=np.ascontiguousarray(np.concatenate(xs), dtype="float32"),
        y=np.concatenate(ys).astype("float32"),
        unit=np.concatenate(out_units).astype("int64"),
        cycle=np.concatenate(out_cycles).astype("int64"),
        length=np.concatenate(lengths).astype("int64"),
    )
