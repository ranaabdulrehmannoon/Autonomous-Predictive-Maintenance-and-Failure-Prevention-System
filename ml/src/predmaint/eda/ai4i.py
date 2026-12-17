"""Exploratory data analysis of AI4I 2020.

Writes figures and a summary (JSON and Markdown) to the output directory.
EDA describes the whole dataset; nothing computed here is used to fit the
modelling pipeline, whose selection and scaling are fitted on the training
split only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score

from predmaint.data import schemas
from predmaint.data.loaders import load_ai4i
from predmaint.eda import style
from predmaint.features.ai4i import ENGINEERED_NAMES, engineer_features
from predmaint.preprocessing import quality
from predmaint.preprocessing.outliers import any_outlier_mask, outlier_summary

LABEL = schemas.AI4I_LABEL
SENSOR_TITLES = {
    "air_temperature_k": "Air temperature (K)",
    "process_temperature_k": "Process temperature (K)",
    "rotational_speed_rpm": "Rotational speed (rpm)",
    "torque_nm": "Torque (Nm)",
    "tool_wear_min": "Tool wear (min)",
}


def _cell(table: pd.DataFrame, row: str, column: str) -> float:
    """One value of a labelled table, rounded for reporting."""
    return round(float(table[column].to_dict()[row]), 4)


def _two_sided_auc(target: pd.Series[int], values: pd.Series[float]) -> float:
    """How well a single feature ranks failures above non-failures, in either
    direction, and at either extreme: AUC of the distance from the median."""
    direct = roc_auc_score(target, values)
    distance = roc_auc_score(target, (values - values.median()).abs())
    return float(max(direct, 1 - direct, distance))


def _class_balance(frame: pd.DataFrame, out: Path) -> Path:
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.9), width_ratios=(1, 1.5))
    counts = frame[LABEL].value_counts().reindex([0, 1])
    bars = left.barh(
        ["No failure", "Failure"],
        counts.to_numpy(),
        color=[style.NORMAL_COLOR, style.FAILURE_COLOR],
        height=0.55,
    )
    for bar, count in zip(bars, counts, strict=True):
        left.text(
            bar.get_width() + 150,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({count / len(frame):.1%})",
            va="center",
            fontsize=9.5,
        )
    left.set_xlim(0, len(frame) * 1.32)
    left.invert_yaxis()
    left.set_title("Target: machine failure")
    left.set_xlabel("Rows")
    left.grid(axis="y", visible=False)

    modes = frame[list(schemas.AI4I_MODE_LABELS)].sum().sort_values(ascending=False)
    names = [f"{schemas.AI4I_MODE_NAMES[m]} ({m.upper()})" for m in modes.index]
    bars = right.barh(names, modes.to_numpy(), color=style.FAILURE_COLOR, height=0.55)
    for bar, count in zip(bars, modes, strict=True):
        right.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            str(int(count)),
            va="center",
            fontsize=9.5,
        )
    right.invert_yaxis()
    right.set_xlim(0, modes.max() * 1.15)
    right.set_title("Failure modes (a row can have more than one)")
    right.set_xlabel("Rows with this failure mode")
    right.grid(axis="y", visible=False)
    return style.finish(
        figure,
        out / "01_class_balance.png",
        title="AI4I: failures are rare",
        subtitle=f"{int(counts[1])} failures in {len(frame):,} rows. A model that always predicts 'no failure' is {counts[0] / len(frame):.1%} accurate.",
    )


def _sensor_distributions(frame: pd.DataFrame, out: Path) -> Path:
    figure, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    failed = frame[LABEL] == 1
    for axis, column in zip(axes.flat, schemas.AI4I_SENSORS, strict=False):
        bins = np.histogram_bin_edges(frame[column], bins=40)
        axis.hist(
            frame.loc[~failed, column],
            bins=bins,
            density=True,
            color=style.NORMAL_COLOR,
            alpha=0.35,
            label="No failure",
        )
        axis.hist(
            frame.loc[failed, column],
            bins=bins,
            density=True,
            histtype="step",
            color=style.FAILURE_COLOR,
            linewidth=1.8,
            label="Failure",
        )
        axis.set_title(SENSOR_TITLES[column])
        axis.set_yticks([])
        axis.grid(axis="y", visible=False)
    legend_axis = axes.flat[5]
    legend_axis.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend_axis.legend(handles, labels, loc="center left", fontsize=10)
    legend_axis.text(
        0.0,
        0.25,
        "Each distribution is scaled to\nunit area so the rare failure\nclass is visible.",
        transform=legend_axis.transAxes,
        fontsize=9,
        color=style.INK_SECONDARY,
        va="top",
    )
    return style.finish(
        figure,
        out / "02_sensor_distributions.png",
        title="AI4I: sensor distributions, failures against normal operation",
        subtitle="Failures concentrate at high torque, low speed, and high tool wear; temperatures alone barely separate them.",
    )


def _correlation(
    features: pd.DataFrame, target: pd.Series[int], out: Path
) -> tuple[Path, pd.DataFrame]:
    table = features.assign(machine_failure=target).corr()
    labels = [c.replace("_", " ") for c in table.columns]
    figure, axis = plt.subplots(figsize=(10.5, 8.6))
    matrix = table.to_numpy(dtype="float64")
    image = axis.imshow(matrix, cmap=style.DIVERGING, vmin=-1, vmax=1)
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.grid(visible=False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = float(matrix[i, j])
            axis.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="#ffffff" if abs(value) > 0.6 else style.INK,
            )
    bar = figure.colorbar(image, ax=axis, shrink=0.75, pad=0.02)
    bar.set_label("Pearson correlation")
    bar.outline.set_visible(False)
    path = style.finish(
        figure,
        out / "03_correlation.png",
        title="AI4I: correlation between sensors, engineered features and the target",
        subtitle="Torque and speed are strongly anti-correlated; air and process temperature move together.",
    )
    return path, table


def _torque_speed(frame: pd.DataFrame, out: Path) -> Path:
    figure, axis = plt.subplots(figsize=(9.5, 6))
    failed = frame[LABEL] == 1
    axis.scatter(
        frame.loc[~failed, "rotational_speed_rpm"],
        frame.loc[~failed, "torque_nm"],
        s=6,
        color=style.NORMAL_COLOR,
        alpha=0.25,
        linewidths=0,
        label="No failure",
    )
    axis.scatter(
        frame.loc[failed, "rotational_speed_rpm"],
        frame.loc[failed, "torque_nm"],
        s=18,
        color=style.FAILURE_COLOR,
        edgecolors=style.SURFACE,
        linewidths=0.5,
        label="Failure",
    )
    speeds = np.linspace(
        frame["rotational_speed_rpm"].min(), frame["rotational_speed_rpm"].max(), 200
    )
    for power in (3500, 9000):
        torque = power / (speeds * 2 * np.pi / 60)
        visible = (torque >= frame["torque_nm"].min()) & (torque <= frame["torque_nm"].max())
        axis.plot(speeds[visible], torque[visible], color=style.INK_MUTED, linewidth=1)
        index = np.flatnonzero(visible)[-1]
        axis.annotate(
            f"{power / 1000:g} kW",
            (speeds[index], torque[index]),
            xytext=(-4, 7),
            textcoords="offset points",
            ha="right",
            fontsize=8.5,
            color=style.INK_SECONDARY,
        )
    axis.set_xlabel("Rotational speed (rpm)")
    axis.set_ylabel("Torque (Nm)")
    axis.legend(loc="upper right", markerscale=1.8)
    return style.finish(
        figure,
        out / "04_torque_vs_speed.png",
        title="AI4I: failures sit at the edges of the torque-speed envelope",
        subtitle="Grey curves are lines of constant mechanical power. Power failures lie outside the 3.5 to 9 kW band; most others sit in the slow, high-torque corner.",
    )


def _mechanisms(frame: pd.DataFrame, features: pd.DataFrame, out: Path) -> Path:
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    panels = (
        (
            "hdf",
            "rotational_speed_rpm",
            "temperature_difference_k",
            "Rotational speed (rpm)",
            "Process minus air temperature (K)",
            "Heat dissipation failures: slow and poorly cooled",
        ),
        (
            "pwf",
            "rotational_speed_rpm",
            "mechanical_power_w",
            "Rotational speed (rpm)",
            "Mechanical power (W)",
            "Power failures: too little or too much power",
        ),
        (
            "osf",
            "tool_wear_min",
            "torque_nm",
            "Tool wear (min)",
            "Torque (Nm)",
            "Overstrain failures: high torque on a worn tool",
        ),
    )
    data = pd.concat([frame, features[list(ENGINEERED_NAMES)]], axis=1)
    for axis, (mode, x, y, x_label, y_label, title) in zip(axes, panels, strict=True):
        hit = data[mode] == 1
        axis.scatter(
            data.loc[~hit, x],
            data.loc[~hit, y],
            s=5,
            color=style.NEUTRAL,
            alpha=0.35,
            linewidths=0,
            label="Other rows",
        )
        axis.scatter(
            data.loc[hit, x],
            data.loc[hit, y],
            s=18,
            color=style.FAILURE_COLOR,
            edgecolors=style.SURFACE,
            linewidths=0.5,
            label=f"{schemas.AI4I_MODE_NAMES[mode]} failure",
        )
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        axis.set_title(title, fontsize=10)
        axis.legend(loc="best", markerscale=1.6, fontsize=8.5)
    return style.finish(
        figure,
        out / "05_failure_mechanisms.png",
        title="AI4I: each failure mode occupies its own region of operating conditions",
        subtitle="These regions motivate the engineered features: temperature difference, mechanical power, and wear times torque.",
    )


def _type_and_wear(frame: pd.DataFrame, out: Path) -> tuple[Path, dict[str, Any]]:
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    by_type = frame.groupby(schemas.AI4I_TYPE, observed=True)[LABEL].agg(["mean", "sum", "size"])
    names = {"L": "Low", "M": "Medium", "H": "High"}
    bars = left.bar(
        [names[t] for t in by_type.index], by_type["mean"] * 100, color=style.BLUE, width=0.55
    )
    for bar, (_, row) in zip(bars, by_type.iterrows(), strict=True):
        left.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            f"{row['mean']:.2%}\n{int(row['sum'])} of {int(row['size']):,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    left.set_ylim(0, by_type["mean"].max() * 100 * 1.35)
    left.set_ylabel("Failure rate (%)")
    left.set_xlabel("Product quality type")
    left.set_title("Failure rate by product quality")
    left.grid(axis="x", visible=False)

    edges = np.arange(0, 275, 25)
    binned = frame.groupby(
        pd.cut(frame["tool_wear_min"], edges.tolist(), include_lowest=True), observed=True
    )[LABEL].agg(["mean", "size"])
    centres = [interval.mid for interval in binned.index]
    right.plot(centres, binned["mean"] * 100, color=style.BLUE, marker="o", markersize=5)
    right.set_xlabel("Tool wear (min), 25-minute bins")
    right.set_ylabel("Failure rate (%)")
    right.set_title("Failure rate by tool wear")
    right.set_ylim(bottom=0)

    table = pd.crosstab(frame[schemas.AI4I_TYPE], frame[LABEL])
    chi2, p_value, dof, _ = chi2_contingency(table)
    stats = {
        "failure_rate_by_type": {str(k): round(float(v), 5) for k, v in by_type["mean"].items()},
        "chi_square": {
            "statistic": round(float(chi2), 3),
            "dof": int(dof),
            "p_value": float(p_value),
        },
        "failure_rate_by_tool_wear_bin": {
            str(k): round(float(v), 5) for k, v in binned["mean"].items()
        },
    }
    path = style.finish(
        figure,
        out / "06_failure_rate_by_type_and_wear.png",
        title="AI4I: lower-quality products and worn tools fail more often",
        subtitle=f"Product type and failure are not independent (chi-square p = {p_value:.2g}); risk rises sharply beyond 200 minutes of wear.",
    )
    return path, stats


def _outliers(frame: pd.DataFrame, out: Path) -> tuple[Path, pd.DataFrame]:
    summary = outlier_summary(frame, schemas.AI4I_SENSORS, target=LABEL)
    figure, axes = plt.subplots(1, 5, figsize=(13.5, 4.2))
    failed = frame[LABEL] == 1
    for axis, column in zip(axes, schemas.AI4I_SENSORS, strict=True):
        boxes = axis.boxplot(
            [frame.loc[~failed, column], frame.loc[failed, column]],
            widths=0.55,
            patch_artist=True,
            medianprops={"color": style.INK, "linewidth": 1.2},
            flierprops={
                "marker": "o",
                "markersize": 2.5,
                "markerfacecolor": style.INK_MUTED,
                "markeredgewidth": 0,
                "alpha": 0.5,
            },
            whiskerprops={"color": style.INK_MUTED},
            capprops={"color": style.INK_MUTED},
        )
        for patch, color in zip(
            boxes["boxes"], (style.NORMAL_COLOR, style.FAILURE_COLOR), strict=True
        ):
            patch.set(facecolor=color, alpha=0.55, edgecolor=color)
        low, high = summary.loc[column, ["lower_fence", "upper_fence"]]
        for fence in (low, high):
            if frame[column].min() <= fence <= frame[column].max():
                axis.axhline(fence, color=style.INK_MUTED, linewidth=0.8)
        axis.set_xticks([1, 2], ["No failure", "Failure"])
        axis.set_title(SENSOR_TITLES[column], fontsize=9.5)
        axis.grid(axis="x", visible=False)
    path = style.finish(
        figure,
        out / "07_outliers.png",
        title="AI4I: the outliers are where the failures are",
        subtitle="Horizontal lines are the Tukey fences (1.5 x IQR) of all rows. Extreme speed and torque readings are far likelier to be failures, so outliers are kept.",
    )
    return path, summary


def run(raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Run the AI4I analysis; returns the summary that is also written to disk."""
    style.apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = load_ai4i(raw_dir)
    features = engineer_features(frame)
    report = quality.check_ai4i(frame)

    figures = [_class_balance(frame, out_dir), _sensor_distributions(frame, out_dir)]
    correlation_path, correlation = _correlation(features, frame[LABEL], out_dir)
    figures += [
        correlation_path,
        _torque_speed(frame, out_dir),
        _mechanisms(frame, features, out_dir),
    ]
    type_path, type_stats = _type_and_wear(frame, out_dir)
    outlier_path, outliers = _outliers(frame, out_dir)
    figures += [type_path, outlier_path]

    flagged = any_outlier_mask(frame, schemas.AI4I_SENSORS)
    modes = frame[list(schemas.AI4I_MODE_LABELS)]
    numeric = frame[list(schemas.AI4I_SENSORS)]
    summary: dict[str, Any] = {
        "dataset": "ai4i",
        "data_origin": "synthetic",
        "rows": len(frame),
        "columns": frame.shape[1],
        "dtypes": {str(k): str(v) for k, v in frame.dtypes.items()},
        "missing_values": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.drop(columns=["udi", "product_id"]).duplicated().sum()),
        "sensor_statistics": numeric.describe().round(3).to_dict(),
        "sensor_skewness": numeric.skew().round(3).to_dict(),
        "class_balance": {
            "failures": int(frame[LABEL].sum()),
            "failure_rate": round(float(frame[LABEL].mean()), 5),
            "imbalance_ratio": round(float((1 - frame[LABEL].mean()) / frame[LABEL].mean()), 2),
        },
        "failure_modes": {
            "counts": {k: int(v) for k, v in modes.sum().items()},
            "rows_with_multiple_modes": int((modes.sum(axis=1) > 1).sum()),
            "failures_without_mode": int(((frame[LABEL] == 1) & (modes.sum(axis=1) == 0)).sum()),
            "modes_without_failure": int(((frame[LABEL] == 0) & (modes.sum(axis=1) > 0)).sum()),
        },
        "product_type": type_stats,
        "correlation_with_target": correlation[LABEL]
        .drop(LABEL)
        .round(4)
        .sort_values(key=abs, ascending=False)
        .to_dict(),
        "strongest_feature_correlations": {
            "torque_vs_speed": _cell(correlation, "torque_nm", "rotational_speed_rpm"),
            "air_vs_process_temperature": _cell(
                correlation, "air_temperature_k", "process_temperature_k"
            ),
            "power_vs_torque": _cell(correlation, "mechanical_power_w", "torque_nm"),
        },
        "single_feature_separation_auc": {
            column: round(_two_sided_auc(frame[LABEL], features[column]), 4)
            for column in features.columns
        },
        "outliers": {
            "method": "Tukey fences, 1.5 x IQR, per sensor",
            "rows_flagged_any_sensor": int(flagged.sum()),
            "failure_rate_flagged": round(float(frame.loc[flagged, LABEL].mean()), 5),
            "failure_rate_not_flagged": round(float(frame.loc[~flagged, LABEL].mean()), 5),
            "share_of_failures_flagged": round(
                float(frame.loc[flagged, LABEL].sum() / frame[LABEL].sum()), 5
            ),
            "per_sensor": outliers.round(5).to_dict(orient="index"),
        },
        "quality": report.to_dict(),
        "figures": [path.name for path in figures],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "SUMMARY.md").write_text(_markdown(summary), encoding="utf-8")
    return summary


def _markdown(summary: dict[str, Any]) -> str:
    balance, modes, outliers = (
        summary["class_balance"],
        summary["failure_modes"],
        summary["outliers"],
    )
    auc = summary["single_feature_separation_auc"]
    ranked = sorted(auc.items(), key=lambda item: item[1], reverse=True)
    lines = [
        "# AI4I 2020: exploratory analysis",
        "",
        "Generated by `predmaint-pipeline eda ai4i`. The dataset is **synthetic**.",
        "",
        "## Shape and quality",
        "",
        f"- {summary['rows']:,} rows, {summary['columns']} columns, {summary['missing_values']} missing values, "
        f"{summary['duplicate_rows']} duplicate rows (ignoring identifiers).",
        f"- Quality checks: {summary['quality']['checks_run']} run, {summary['quality']['errors']} errors, "
        f"{summary['quality']['warnings']} warnings.",
        "",
        "## Class imbalance",
        "",
        f"- {balance['failures']} failures ({balance['failure_rate']:.2%}); "
        f"{balance['imbalance_ratio']} non-failures for every failure.",
        f"- Failure modes: {', '.join(f'{k.upper()} {v}' for k, v in modes['counts'].items())}; "
        f"{modes['rows_with_multiple_modes']} rows have more than one.",
        f"- Label inconsistencies in the published data: {modes['failures_without_mode']} failures with no mode, "
        f"{modes['modes_without_failure']} rows with a mode but no failure.",
        "",
        "## Single-feature separation of failures",
        "",
        "AUC of each feature used alone to rank failures (0.5 is chance; the better of the "
        "raw value, its inverse, and its distance from the median).",
        "",
        "| Feature | AUC |",
        "|---|---:|",
        *(f"| `{name}` | {value:.3f} |" for name, value in ranked),
        "",
        "## Outliers",
        "",
        f"- {outliers['rows_flagged_any_sensor']} rows are outside the Tukey fences of at least one sensor.",
        f"- Their failure rate is {outliers['failure_rate_flagged']:.1%}, against "
        f"{outliers['failure_rate_not_flagged']:.1%} for the other rows.",
        f"- Removing them would discard {outliers['share_of_failures_flagged']:.1%} of all failures, so they are kept.",
        "",
        "## Figures",
        "",
        *(f"- `{name}`" for name in summary["figures"]),
        "",
    ]
    return "\n".join(lines)
