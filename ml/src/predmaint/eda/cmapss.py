"""Exploratory data analysis of NASA C-MAPSS (all four subsets).

Writes figures and a summary (JSON and Markdown) to the output directory.
Normalisation here is fitted on all training engines of a subset because the
purpose is description; the modelling pipeline fits it on its training split.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from predmaint.data import schemas
from predmaint.data.loaders import load_cmapss, load_cmapss_rul
from predmaint.eda import style
from predmaint.features.cmapss import run_to_failure_rul
from predmaint.preprocessing import quality
from predmaint.preprocessing.transformers import (
    ConditionScaler,
    OperatingConditionEncoder,
    select_informative_columns,
)

UNIT, CYCLE, CONDITION = schemas.CMAPSS_UNIT, schemas.CMAPSS_CYCLE, schemas.CMAPSS_CONDITION
SENSORS = list(schemas.CMAPSS_SENSOR_COLUMNS)
SUBSETS = schemas.CMAPSS_SUBSET_NAMES
RUL_CAP = 125


def _label(sensor: str) -> str:
    return sensor.replace("sensor_", "s")


def _prepare(raw_dir: Path, subset: str) -> dict[str, Any]:
    """Load one subset and add condition ids, RUL, and normalised sensors."""
    train = load_cmapss(raw_dir, subset, "train")
    test = load_cmapss(raw_dir, subset, "test")
    rul = load_cmapss_rul(raw_dir, subset)
    encoder = OperatingConditionEncoder().fit(train)
    train = train.assign(**{CONDITION: encoder.transform(train), "rul": run_to_failure_rul(train)})
    kept, dropped = select_informative_columns(train, SENSORS, condition=CONDITION)
    normalised = ConditionScaler().fit(train, kept, condition=CONDITION).transform(train)
    return {
        "train": train,
        "test": test,
        "rul": rul,
        "encoder": encoder,
        "kept": kept,
        "dropped": dropped,
        "normalised": normalised,
    }


def _lifetimes(data: dict[str, dict[str, Any]], out: Path) -> Path:
    figure, axes = plt.subplots(1, 4, figsize=(13.5, 3.8), sharex=True, sharey=True)
    bins = np.arange(100, 575, 25)
    for axis, subset in zip(axes, SUBSETS, strict=True):
        life = data[subset]["train"].groupby(UNIT)[CYCLE].max()
        axis.hist(
            life,
            bins=bins,
            color=style.SUBSET_COLORS[subset],
            alpha=0.85,
            edgecolor=style.SURFACE,
            linewidth=0.8,
        )
        axis.axvline(life.median(), color=style.INK, linewidth=1)
        axis.text(
            life.median() + 8,
            0.94,
            f"median {life.median():.0f}",
            transform=axis.get_xaxis_transform(),
            fontsize=8.5,
            color=style.INK_SECONDARY,
            va="top",
        )
        axis.set_title(f"{subset}  ({len(life)} engines)")
        axis.set_xlabel("Cycles until failure")
    axes[0].set_ylabel("Training engines")
    return style.finish(
        figure,
        out / "01_engine_lifetimes.png",
        title="C-MAPSS: how long training engines run before failure",
        subtitle="Lifetimes vary roughly threefold within every subset; FD003 and FD004 (two fault modes) have a longer tail.",
    )


def _operating_conditions(data: dict[str, dict[str, Any]], out: Path) -> Path:
    figure, axes = plt.subplots(1, 4, figsize=(13.5, 3.9), sharex=True, sharey=True)
    for axis, subset in zip(axes, SUBSETS, strict=True):
        train = data[subset]["train"]
        sample = train.sample(min(len(train), 6000), random_state=0)
        axis.scatter(
            sample["op_setting_1"],
            sample["op_setting_2"],
            s=14,
            color=style.SUBSET_COLORS[subset],
            alpha=0.35,
            linewidths=0,
        )
        n = data[subset]["encoder"].n_conditions
        axis.set_title(f"{subset}: {n} operating condition{'s' if n > 1 else ''}")
        axis.set_xlabel("Operational setting 1")
    axes[0].set_ylabel("Operational setting 2")
    return style.finish(
        figure,
        out / "02_operating_conditions.png",
        title="C-MAPSS: FD001 and FD003 fly in one regime, FD002 and FD004 in six",
        subtitle="Each point is one engine cycle. Settings fall into tight clusters, so each cycle can be assigned a discrete operating condition.",
    )


def _trajectories(data: dict[str, Any], out: Path, subset: str = "FD001") -> Path:
    train = data["train"]
    rng = np.random.default_rng(0)
    engines = rng.choice(train[UNIT].unique(), size=8, replace=False)
    sample = train[train[UNIT].isin(engines)]
    figure, axes = plt.subplots(3, 7, figsize=(15, 6.6), sharex=True)
    for axis, sensor in zip(axes.flat, SENSORS, strict=True):
        dropped = sensor in data["dropped"]
        for _, engine in sample.groupby(UNIT):
            axis.plot(
                -engine["rul"],
                engine[sensor],
                color=style.NEUTRAL if dropped else style.BLUE,
                linewidth=0.7,
                alpha=0.7,
            )
        axis.set_title(
            _label(sensor) + ("  (no signal)" if dropped else ""),
            fontsize=9,
            color=style.INK_MUTED if dropped else style.INK,
        )
        axis.tick_params(labelsize=7)
        axis.ticklabel_format(axis="y", useOffset=False)
    for axis in axes[-1]:
        axis.set_xlabel("Cycles before failure", fontsize=8.5)
    return style.finish(
        figure,
        out / f"03_sensor_trajectories_{subset}.png",
        title=f"C-MAPSS {subset}: all 21 sensors over the life of 8 engines",
        subtitle="Failure is at the right edge (0). Informative sensors drift as failure approaches; grey sensors are constant or two-valued and are dropped.",
    )


def _degradation(data: dict[str, dict[str, Any]], out: Path) -> Path:
    figure, axes = plt.subplots(1, 4, figsize=(13.5, 3.9), sharex=True, sharey=True)
    chosen = ["sensor_4", "sensor_11", "sensor_12", "sensor_7"]
    for axis, sensor in zip(axes, chosen, strict=True):
        for subset in SUBSETS:
            block = data[subset]
            if sensor not in block["kept"]:
                continue
            frame = pd.DataFrame(
                {"rul": block["train"]["rul"], "value": block["normalised"][sensor]}
            )
            mean = frame[frame["rul"] <= 250].groupby("rul")["value"].mean()
            axis.plot(-mean.index, mean.to_numpy(), color=style.SUBSET_COLORS[subset], label=subset)
        axis.axvline(-RUL_CAP, color=style.INK_MUTED, linewidth=0.8)
        axis.set_title(_label(sensor))
        axis.set_xlabel("Cycles before failure")
    axes[0].set_ylabel("Mean normalised reading (z-score)")
    axes[0].text(
        -RUL_CAP + 4,
        0.97,
        f"RUL cap {RUL_CAP}",
        transform=axes[0].get_xaxis_transform(),
        fontsize=8,
        color=style.INK_SECONDARY,
        va="top",
    )
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    return style.finish(
        figure,
        out / "04_degradation_trends.png",
        title="C-MAPSS: average sensor drift towards failure, per subset",
        subtitle="Readings are flat early in life and bend in the last 100 to 150 cycles, which is why the RUL target is capped. s12 and s7 fall in FD001/FD002 but rise in FD003/FD004, where a second fault mode acts.",
    )


def _raw_vs_normalised(
    data: dict[str, Any], out: Path, subset: str = "FD002", sensor: str = "sensor_11"
) -> Path:
    train = data["train"]
    engine = int(train[UNIT].iloc[0])
    rows = train[UNIT] == engine
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=True)
    top.plot(
        train.loc[rows, CYCLE],
        train.loc[rows, sensor],
        color=style.SUBSET_COLORS[subset],
        linewidth=1,
    )
    top.set_title(f"Raw {_label(sensor)}: jumps between operating conditions hide the wear")
    top.set_ylabel("Raw reading")
    bottom.plot(
        train.loc[rows, CYCLE],
        data["normalised"].loc[rows, sensor],
        color=style.SUBSET_COLORS[subset],
        linewidth=1,
    )
    bottom.set_title("Normalised within each operating condition: the degradation trend appears")
    bottom.set_ylabel("z-score")
    bottom.set_xlabel("Operating cycle")
    return style.finish(
        figure,
        out / f"05_raw_vs_normalised_{subset}.png",
        title=f"C-MAPSS {subset}, engine {engine}: why sensors are normalised per operating condition",
    )


def _rul_correlation(data: dict[str, dict[str, Any]], out: Path) -> tuple[Path, pd.DataFrame]:
    table = pd.DataFrame(index=list(SUBSETS), columns=SENSORS, dtype="float64")
    for subset in SUBSETS:
        block = data[subset]
        capped = block["train"]["rul"].clip(upper=RUL_CAP)
        for sensor in block["kept"]:
            table.loc[subset, sensor] = block["normalised"][sensor].corr(capped, method="spearman")
    figure, axis = plt.subplots(figsize=(13, 3.6))
    matrix = table.to_numpy(dtype="float64")
    values = np.ma.masked_invalid(matrix)
    cmap = style.DIVERGING.with_extremes(bad=style.SURFACE)
    image = axis.imshow(values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    axis.set_xticks(range(len(SENSORS)), [_label(s) for s in SENSORS])
    axis.set_yticks(range(len(SUBSETS)), list(SUBSETS))
    axis.grid(visible=False)
    for i in range(len(SUBSETS)):
        for j in range(len(SENSORS)):
            value = float(matrix[i, j])
            text = "-" if np.isnan(value) else f"{value:.2f}"
            axis.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=7.5,
                color=style.INK_MUTED
                if np.isnan(value)
                else ("#ffffff" if abs(value) > 0.6 else style.INK),
            )
    bar = figure.colorbar(image, ax=axis, pad=0.015)
    bar.set_label("Spearman correlation")
    bar.outline.set_visible(False)
    path = style.finish(
        figure,
        out / "06_sensor_rul_correlation.png",
        title="C-MAPSS: correlation of each sensor with remaining useful life",
        subtitle=f"Condition-normalised sensors against RUL capped at {RUL_CAP}. '-' marks sensors with no signal in that subset. s7, s12, s15, s20 and s21 lose their relationship in FD003 and FD004 (two fault modes).",
    )
    return path, table


def _settings_vs_sensors(data: dict[str, Any], out: Path, subset: str = "FD002") -> Path:
    train = data["train"]
    chosen = ["sensor_2", "sensor_7", "sensor_11", "sensor_15"]
    figure, axes = plt.subplots(1, 4, figsize=(13.5, 3.9))
    conditions = sorted(train[CONDITION].unique())
    for axis, sensor in zip(axes, chosen, strict=True):
        groups = [train.loc[train[CONDITION] == c, sensor] for c in conditions]
        boxes = axis.boxplot(
            groups,
            widths=0.6,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": style.INK, "linewidth": 1.1},
            whiskerprops={"color": style.INK_MUTED},
            capprops={"color": style.INK_MUTED},
        )
        for patch in boxes["boxes"]:
            patch.set(
                facecolor=style.SUBSET_COLORS[subset],
                alpha=0.6,
                edgecolor=style.SUBSET_COLORS[subset],
            )
        axis.set_xticks(range(1, len(conditions) + 1), [str(c) for c in conditions])
        axis.set_title(_label(sensor))
        axis.set_xlabel("Operating condition")
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("Raw sensor reading")
    return style.finish(
        figure,
        out / f"07_settings_vs_sensors_{subset}.png",
        title=f"C-MAPSS {subset}: operating condition dominates raw sensor readings",
        subtitle="The spread between conditions is far larger than the spread within one, so wear is invisible until each condition is normalised separately.",
    )


def _test_rul(data: dict[str, dict[str, Any]], out: Path) -> Path:
    figure, axes = plt.subplots(1, 4, figsize=(13.5, 3.8), sharex=True, sharey=True)
    bins = np.arange(0, 210, 15)
    for axis, subset in zip(axes, SUBSETS, strict=True):
        rul = data[subset]["rul"]
        axis.hist(
            rul,
            bins=bins,
            color=style.SUBSET_COLORS[subset],
            alpha=0.85,
            edgecolor=style.SURFACE,
            linewidth=0.8,
        )
        axis.axvline(RUL_CAP, color=style.INK, linewidth=1)
        axis.set_title(f"{subset}  ({(rul > RUL_CAP).mean():.0%} above the cap)")
        axis.set_xlabel("True RUL at the last test cycle")
    axes[0].set_ylabel("Test engines")
    return style.finish(
        figure,
        out / "08_test_rul_distribution.png",
        title="C-MAPSS: true remaining useful life of the test engines",
        subtitle=f"The black line is the RUL cap of {RUL_CAP} cycles. Test engines above it are healthy; errors there matter less than errors near failure.",
    )


def _subset_summary(subset: str, block: dict[str, Any]) -> dict[str, Any]:
    train, test = block["train"], block["test"]
    life = train.groupby(UNIT)[CYCLE].max()
    test_life = test.groupby(UNIT)[CYCLE].max()
    spec = next(s for s in schemas.CMAPSS_SUBSETS if s.name == subset)
    report = quality.check_cmapss(train[list(schemas.CMAPSS_COLUMNS)], test, block["rul"], subset)
    return {
        "fault_modes": spec.fault_modes,
        "operating_conditions": block["encoder"].n_conditions,
        "operating_condition_settings": [list(c) for c in block["encoder"].conditions_],
        "train": {
            "rows": len(train),
            "engines": int(life.size),
            "cycles_min": int(life.min()),
            "cycles_median": float(life.median()),
            "cycles_max": int(life.max()),
        },
        "test": {
            "rows": len(test),
            "engines": int(test_life.size),
            "cycles_min": int(test_life.min()),
            "cycles_median": float(test_life.median()),
            "cycles_max": int(test_life.max()),
        },
        "test_rul": {
            "min": int(block["rul"].min()),
            "median": float(block["rul"].median()),
            "max": int(block["rul"].max()),
        },
        "missing_values": int(train.isna().sum().sum() + test.isna().sum().sum()),
        "informative_sensors": block["kept"],
        "dropped_sensors": block["dropped"],
        "quality": {
            "checks_run": len(report.checks),
            "errors": len(report.errors),
            "warnings": len(report.warnings),
        },
    }


def run(raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Run the C-MAPSS analysis; returns the summary that is also written to disk."""
    style.apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {subset: _prepare(raw_dir, subset) for subset in SUBSETS}

    correlation_path, correlation = _rul_correlation(data, out_dir)
    figures = [
        _lifetimes(data, out_dir),
        _operating_conditions(data, out_dir),
        _trajectories(data["FD001"], out_dir),
        _degradation(data, out_dir),
        _raw_vs_normalised(data["FD002"], out_dir),
        correlation_path,
        _settings_vs_sensors(data["FD002"], out_dir),
        _test_rul(data, out_dir),
    ]
    summary: dict[str, Any] = {
        "dataset": "nasa_cmapss",
        "data_origin": "simulated",
        "columns": len(schemas.CMAPSS_COLUMNS),
        "subsets": {subset: _subset_summary(subset, data[subset]) for subset in SUBSETS},
        "sensor_rul_spearman": {
            subset: {
                sensor: round(value, 4)
                for sensor, value in correlation.loc[subset].dropna().to_dict().items()
            }
            for subset in SUBSETS
        },
        "figures": [path.name for path in figures],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "SUMMARY.md").write_text(_markdown(summary), encoding="utf-8")
    return summary


def _markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# NASA C-MAPSS: exploratory analysis",
        "",
        "Generated by `predmaint-pipeline eda cmapss`. The dataset is **simulated**.",
        "",
        "## Subsets",
        "",
        "| Subset | Conditions | Fault modes | Train engines | Train rows | Life (min / median / max) | Test engines | Shortest test engine | Informative sensors |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for name, s in summary["subsets"].items():
        t = s["train"]
        lines.append(
            f"| {name} | {s['operating_conditions']} | {s['fault_modes']} | {t['engines']} | {t['rows']:,} | "
            f"{t['cycles_min']} / {t['cycles_median']:.0f} / {t['cycles_max']} | {s['test']['engines']} | "
            f"{s['test']['cycles_min']} cycles | {len(s['informative_sensors'])} |"
        )
    lines += ["", "## Sensors most related to remaining useful life", ""]
    for name, values in summary["sensor_rul_spearman"].items():
        top = sorted(values.items(), key=lambda item: abs(item[1]), reverse=True)[:5]
        lines.append(f"- **{name}**: " + ", ".join(f"{_label(s)} ({v:+.2f})" for s, v in top))
    lines += ["", "## Sensors dropped as uninformative", ""]
    for name, s in summary["subsets"].items():
        lines.append(
            f"- **{name}**: " + (", ".join(_label(x) for x in s["dropped_sensors"]) or "none")
        )
    lines += ["", "## Figures", "", *(f"- `{name}`" for name in summary["figures"]), ""]
    return "\n".join(lines)
