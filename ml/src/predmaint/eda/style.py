"""Shared chart styling for the EDA reports.

One place defines the colours and chrome so every figure reads as part of the
same set. The categorical colours are a fixed, ordered palette validated for
colour-vision-deficiency separation; colour always follows the entity (for
example FD001 is always the first colour), never its position in a chart.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NEUTRAL = "#b9b8b1"
"""De-emphasised marks (context behind a highlighted group)."""

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
CATEGORICAL = (BLUE, ORANGE, AQUA, YELLOW)

NORMAL_COLOR = BLUE
FAILURE_COLOR = ORANGE
SUBSET_COLORS = dict(zip(("FD001", "FD002", "FD003", "FD004"), CATEGORICAL, strict=True))

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "pm_sequential", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)
DIVERGING = LinearSegmentedColormap.from_list("pm_diverging", [BLUE, "#f0efec", "#e34948"])
"""Blue (negative) to red (positive) through a neutral grey midpoint."""


def apply_style() -> None:
    """Set matplotlib defaults for every figure in this process."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 140,
            "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "font.size": 10,
            "text.color": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9.5,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "figure.titleweight": "bold",
        }
    )


def finish(figure: Figure, path: Path, *, title: str, subtitle: str | None = None) -> Path:
    """Add the figure heading, save it as PNG, close it, and return the path."""
    # Heading positions are set in inches from the top edge, so the title and
    # subtitle keep the same spacing whatever the figure height.
    height = figure.get_figheight()
    figure.suptitle(title, x=0.01, y=1 - 0.08 / height, ha="left", va="top")
    reserved = 0.42
    if subtitle:
        figure.text(
            0.01,
            1 - 0.36 / height,
            subtitle,
            ha="left",
            va="top",
            fontsize=9.5,
            color=INK_SECONDARY,
            wrap=True,
        )
        reserved = 0.68
    figure.tight_layout(rect=(0, 0, 1, 1 - reserved / height))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    return path
