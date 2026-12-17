"""Automated data-quality checks.

Each check inspects a DataFrame and returns a :class:`CheckResult`; nothing
here modifies data. Checks have a severity: an ``ERROR`` means the data cannot
be trusted and pipelines stop, a ``WARNING`` records a known or tolerable
irregularity that is reported and carried into the dataset metadata.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from predmaint.data import schemas
from predmaint.data.errors import DatasetError


class DataQualityError(DatasetError):
    """One or more ERROR-severity quality checks failed."""


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    message: str
    severity: Severity = Severity.ERROR
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "severity": self.severity.value,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class QualityReport:
    """The outcome of every check run against one dataset."""

    dataset: str
    checks: list[CheckResult] = field(default_factory=list)

    def add(self, *results: CheckResult) -> None:
        self.checks.extend(results)

    @property
    def errors(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed and c.severity is Severity.ERROR]

    @property
    def warnings(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed and c.severity is Severity.WARNING]

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_for_errors(self) -> None:
        if self.errors:
            summary = "; ".join(f"{c.name}: {c.message}" for c in self.errors)
            raise DataQualityError(f"{self.dataset}: data quality checks failed: {summary}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "ok": self.ok,
            "checks_run": len(self.checks),
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "checks": [c.to_dict() for c in self.checks],
        }


def _result(
    name: str,
    passed: bool,
    ok_message: str,
    fail_message: str,
    severity: Severity = Severity.ERROR,
    **details: Any,
) -> CheckResult:
    return CheckResult(name, passed, ok_message if passed else fail_message, severity, details)


# --- Generic checks --------------------------------------------------------------


def check_columns(
    frame: pd.DataFrame, expected: Sequence[str], name: str = "columns"
) -> CheckResult:
    """Exactly the expected columns, in the expected order."""
    actual = list(frame.columns)
    missing = [c for c in expected if c not in actual]
    extra = [c for c in actual if c not in expected]
    passed = actual == list(expected)
    return _result(
        name,
        passed,
        f"{len(actual)} columns as expected",
        f"column mismatch (missing {missing}, unexpected {extra})"
        if missing or extra
        else "columns are in an unexpected order",
        missing=missing,
        unexpected=extra,
    )


def check_missing_values(frame: pd.DataFrame, name: str = "missing_values") -> CheckResult:
    counts = frame.isna().sum()
    affected = {str(k): int(v) for k, v in counts.items() if v > 0}
    return _result(
        name,
        not affected,
        "no missing values",
        f"missing values in {len(affected)} column(s): {affected}",
        columns=affected,
    )


_KIND_TESTS = {
    "integer": pd.api.types.is_integer_dtype,
    "float": pd.api.types.is_float_dtype,
    "numeric": pd.api.types.is_numeric_dtype,
}


def check_dtypes(
    frame: pd.DataFrame, expected: Mapping[str, str], name: str = "dtypes"
) -> CheckResult:
    """Each column has the expected kind: ``integer``, ``float`` or ``numeric``."""
    wrong = {
        column: str(frame[column].dtype)
        for column, kind in expected.items()
        if column in frame.columns and not _KIND_TESTS[kind](frame[column].dtype)
    }
    absent = [column for column in expected if column not in frame.columns]
    return _result(
        name,
        not wrong and not absent,
        f"{len(expected)} columns have the expected types",
        f"invalid types {wrong}" + (f", absent columns {absent}" if absent else ""),
        invalid=wrong,
        absent=absent,
    )


def check_finite(
    frame: pd.DataFrame, columns: Iterable[str] | None = None, name: str = "finite_values"
) -> CheckResult:
    """No ``inf`` or ``-inf`` in numeric columns (NaN is the missing-value check's job)."""
    selected = frame[list(columns)] if columns is not None else frame.select_dtypes("number")
    values = selected.to_numpy(dtype="float64", na_value=np.nan)
    counts = np.isinf(values).sum(axis=0)
    affected = {str(c): int(n) for c, n in zip(selected.columns, counts, strict=True) if n > 0}
    return _result(
        name,
        not affected,
        "no infinite values",
        f"infinite values in {affected}",
        columns=affected,
    )


def check_duplicates(
    frame: pd.DataFrame,
    subset: Sequence[str] | None = None,
    *,
    name: str = "duplicate_rows",
    severity: Severity = Severity.ERROR,
) -> CheckResult:
    """No two rows are identical on ``subset`` (default: all columns)."""
    cols = [c for c in subset if c in frame.columns] if subset is not None else None
    if subset is not None and not cols:
        return _result(
            name,
            False,
            "no duplicate rows",
            f"none of the duplicate-check columns exist: {list(subset)}",
            severity,
        )
    duplicated = frame.duplicated(subset=cols, keep=False)
    count = int(duplicated.sum())
    return _result(
        name,
        count == 0,
        "no duplicate rows",
        f"{count} rows share values with another row",
        severity,
        duplicate_rows=count,
        on=list(subset) if subset is not None else "all columns",
    )


def check_allowed_values(
    frame: pd.DataFrame, column: str, allowed: Iterable[Any], name: str | None = None
) -> CheckResult:
    if column not in frame.columns:
        return _result(
            name or f"allowed_values[{column}]",
            False,
            f"{column} only holds allowed values",
            f"missing column {column}",
        )
    allowed_set = set(allowed)
    bad = frame.loc[~frame[column].isin(list(allowed_set)), column]
    examples = sorted({str(v) for v in bad.head(20)})
    return _result(
        name or f"allowed_values[{column}]",
        bad.empty,
        f"{column} only holds allowed values",
        f"{len(bad)} rows of {column} outside {sorted(map(str, allowed_set))}: {examples}",
        invalid_rows=len(bad),
    )


def check_range(
    frame: pd.DataFrame,
    column: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_minimum: bool = False,
    severity: Severity = Severity.ERROR,
) -> CheckResult:
    bounds = f"{'(' if exclusive_minimum else '['}{minimum}, {maximum}]"
    if column not in frame.columns or not pd.api.types.is_numeric_dtype(frame[column]):
        return _result(
            f"range[{column}]",
            False,
            f"{column} within {bounds}",
            f"{column} is missing or non-numeric",
            severity,
        )
    values = frame[column]
    bad = pd.Series(False, index=frame.index)
    if minimum is not None:
        bad |= (values <= minimum) if exclusive_minimum else (values < minimum)
    if maximum is not None:
        bad |= values > maximum
    count = int(bad.sum())
    return _result(
        f"range[{column}]",
        count == 0,
        f"{column} within {bounds}",
        f"{count} rows of {column} outside {bounds}",
        severity,
        invalid_rows=count,
    )


def check_schema_match(
    train: pd.DataFrame, test: pd.DataFrame, name: str = "train_test_schema"
) -> CheckResult:
    """Train and test frames have the same columns, order, and dtypes."""
    problems: list[str] = []
    if list(train.columns) != list(test.columns):
        only_train = [c for c in train.columns if c not in test.columns]
        only_test = [c for c in test.columns if c not in train.columns]
        problems.append(f"columns differ (train only {only_train}, test only {only_test})")
    else:
        differing = {
            str(c): (str(train[c].dtype), str(test[c].dtype))
            for c in train.columns
            if train[c].dtype != test[c].dtype
        }
        if differing:
            problems.append(f"dtypes differ {differing}")
    return _result(
        name,
        not problems,
        "train and test schemas match",
        "; ".join(problems),
        problems=problems,
    )


def check_disjoint(
    groups: Mapping[str, Iterable[Any]], name: str = "split_disjoint"
) -> CheckResult:
    """No identifier appears in more than one split."""
    sets = {label: set(values) for label, values in groups.items()}
    labels = list(sets)
    overlaps = {
        f"{a}&{b}": len(sets[a] & sets[b])
        for i, a in enumerate(labels)
        for b in labels[i + 1 :]
        if sets[a] & sets[b]
    }
    return _result(
        name,
        not overlaps,
        f"splits {labels} share no identifiers",
        f"identifiers shared between splits: {overlaps}",
        overlaps=overlaps,
    )


def check_feature_matrix(
    frame: pd.DataFrame, feature_columns: Sequence[str], name: str = "feature_matrix"
) -> list[CheckResult]:
    """A model-ready matrix: numeric, complete, and finite."""
    features = frame[list(feature_columns)]
    non_numeric = [c for c in features.columns if not pd.api.types.is_numeric_dtype(features[c])]
    return [
        _result(
            f"{name}.numeric",
            not non_numeric,
            f"all {len(feature_columns)} features are numeric",
            f"non-numeric features: {non_numeric}",
        ),
        check_missing_values(features, f"{name}.missing_values"),
        check_finite(features, name=f"{name}.finite_values"),
    ]


def check_no_forbidden_features(
    feature_columns: Iterable[str], forbidden: Iterable[str], name: str = "target_leakage"
) -> CheckResult:
    """None of the model inputs is a known leakage column."""
    leaked = sorted(set(feature_columns) & set(forbidden))
    return _result(
        name,
        not leaked,
        "no target, label, or identifier column among the features",
        f"leakage columns used as features: {leaked}",
        leaked=leaked,
    )


# --- AI4I ------------------------------------------------------------------------


def check_ai4i(frame: pd.DataFrame) -> QualityReport:
    """All quality checks for the loaded AI4I frame."""
    report = QualityReport("ai4i")
    labels = (schemas.AI4I_LABEL, *schemas.AI4I_MODE_LABELS)
    report.add(
        check_columns(frame, list(schemas.AI4I_RENAME.values())),
        check_missing_values(frame),
        check_dtypes(
            frame,
            {
                **dict.fromkeys(schemas.AI4I_SENSORS, "float"),
                **dict.fromkeys(("udi", *labels), "integer"),
            },
        ),
        check_finite(frame),
        check_duplicates(frame, ["udi"], name="duplicate_udi"),
        # Identical sensor readings with identical labels are possible in
        # principle, so repeated measurement rows are reported, not fatal.
        check_duplicates(
            frame,
            [schemas.AI4I_TYPE, *schemas.AI4I_SENSORS, *labels],
            name="duplicate_observations",
            severity=Severity.WARNING,
        ),
        check_allowed_values(frame, schemas.AI4I_TYPE, schemas.AI4I_TYPE_ORDER),
        *(check_allowed_values(frame, label, (0, 1)) for label in labels),
        check_range(frame, "air_temperature_k", minimum=0, exclusive_minimum=True),
        check_range(frame, "process_temperature_k", minimum=0, exclusive_minimum=True),
        check_range(frame, "rotational_speed_rpm", minimum=0, exclusive_minimum=True),
        check_range(frame, "torque_nm", minimum=0),
        check_range(frame, "tool_wear_min", minimum=0),
        *check_ai4i_target_consistency(frame),
    )
    return report


def check_ai4i_target_consistency(frame: pd.DataFrame) -> list[CheckResult]:
    """How the failure flag relates to the failure-mode flags.

    In the published data the two are not perfectly consistent. That is a
    property of the dataset, so both directions are warnings: they are counted
    and recorded, and the published ``machine_failure`` label is used as is.
    """
    any_mode = frame[list(schemas.AI4I_MODE_LABELS)].sum(axis=1) > 0
    failed = frame[schemas.AI4I_LABEL] == 1
    unexplained = int((failed & ~any_mode).sum())
    unflagged = int((~failed & any_mode).sum())
    return [
        _result(
            "target_consistency.failure_without_mode",
            unexplained == 0,
            "every failure has a failure mode",
            f"{unexplained} rows have machine_failure=1 but no failure mode set",
            Severity.WARNING,
            rows=unexplained,
        ),
        _result(
            "target_consistency.mode_without_failure",
            unflagged == 0,
            "every failure mode is reflected in machine_failure",
            f"{unflagged} rows have a failure mode set but machine_failure=0",
            Severity.WARNING,
            rows=unflagged,
        ),
    ]


# --- C-MAPSS ---------------------------------------------------------------------


def check_engine_cycle_order(frame: pd.DataFrame, name: str = "engine_cycle_order") -> CheckResult:
    """Engines are numbered 1..N in order and each engine's cycles run 1, 2, 3, ...

    This is what makes a file a set of complete, time-ordered series. Rolling
    features, RUL, and windowing all assume it.
    """
    unit = frame[schemas.CMAPSS_UNIT].to_numpy()
    cycle = frame[schemas.CMAPSS_CYCLE].to_numpy()
    problems: list[str] = []
    if len(frame) == 0:
        problems.append("no rows")
    else:
        same_unit = unit[1:] == unit[:-1]
        next_unit = unit[1:] == unit[:-1] + 1
        continues = same_unit & (cycle[1:] == cycle[:-1] + 1)
        starts = next_unit & (cycle[1:] == 1)
        bad = int((~(continues | starts)).sum())
        if unit[0] != 1 or cycle[0] != 1:
            problems.append(f"first row is unit {unit[0]} cycle {cycle[0]}, expected 1/1")
        if bad:
            first = int(np.flatnonzero(~(continues | starts))[0]) + 1
            problems.append(f"{bad} out-of-sequence rows (first at row index {first})")
    return _result(
        name,
        not problems,
        "engines and cycles are contiguous and ordered",
        "; ".join(problems),
        problems=problems,
    )


def check_rul_file(rul: pd.Series[int], test: pd.DataFrame, name: str = "rul_file") -> CheckResult:
    """The RUL file has exactly one non-negative value per test engine."""
    test_units = sorted(test[schemas.CMAPSS_UNIT].unique().tolist())
    problems: list[str] = []
    if list(rul.index) != test_units:
        problems.append(f"{len(rul)} RUL values for {len(test_units)} test engines")
    if rul.isna().any():
        problems.append("missing RUL values")
    if (rul < 0).any():
        problems.append(f"{int((rul < 0).sum())} negative RUL values")
    return _result(
        name,
        not problems,
        f"{len(rul)} RUL values, one per test engine, all non-negative",
        "; ".join(problems),
        problems=problems,
    )


def check_cmapss(
    train: pd.DataFrame, test: pd.DataFrame, rul: pd.Series[int], subset: str
) -> QualityReport:
    """All quality checks for one raw C-MAPSS subset."""
    report = QualityReport(f"nasa_cmapss/{subset}")
    key = [schemas.CMAPSS_UNIT, schemas.CMAPSS_CYCLE]
    kinds = {
        **dict.fromkeys(key, "integer"),
        **dict.fromkeys((*schemas.CMAPSS_SETTING_COLUMNS, *schemas.CMAPSS_SENSOR_COLUMNS), "float"),
    }
    for label, frame in (("train", train), ("test", test)):
        report.add(
            check_columns(frame, schemas.CMAPSS_COLUMNS, f"{label}.columns"),
            check_missing_values(frame, f"{label}.missing_values"),
            check_dtypes(frame, kinds, f"{label}.dtypes"),
            check_finite(frame, name=f"{label}.finite_values"),
            check_duplicates(frame, key, name=f"{label}.duplicate_engine_cycles"),
            check_engine_cycle_order(frame, f"{label}.engine_cycle_order"),
        )
    report.add(check_schema_match(train, test), check_rul_file(rul, test))
    return report


def check_rul_target(
    frame: pd.DataFrame,
    *,
    column: str = "rul",
    ends_at_zero: bool,
    name: str = "rul_target",
) -> list[CheckResult]:
    """Validity of a computed per-row RUL target.

    RUL must be present, non-negative, and fall by exactly one per cycle
    within each engine. For run-to-failure (training) data the last cycle of
    every engine must be 0.
    """
    rul = frame[column]
    results = [
        _result(
            f"{name}.present",
            not rul.isna().any(),
            "RUL is defined for every row",
            f"{int(rul.isna().sum())} rows have no RUL",
        ),
        _result(
            f"{name}.non_negative",
            bool((rul.dropna() >= 0).all()),
            "RUL is non-negative",
            f"{int((rul < 0).sum())} rows have negative RUL",
        ),
    ]
    step = frame.groupby(schemas.CMAPSS_UNIT, sort=False)[column].diff().dropna()
    wrong_steps = int((step != -1).sum())
    results.append(
        _result(
            f"{name}.decreases_by_one",
            wrong_steps == 0,
            "RUL decreases by exactly 1 per cycle within every engine",
            f"{wrong_steps} cycle-to-cycle RUL steps are not -1",
        )
    )
    if ends_at_zero:
        last = frame.groupby(schemas.CMAPSS_UNIT, sort=False)[column].last()
        non_zero = int((last != 0).sum())
        results.append(
            _result(
                f"{name}.ends_at_zero",
                non_zero == 0,
                "every run-to-failure engine ends at RUL 0",
                f"{non_zero} engines do not end at RUL 0",
            )
        )
    return results


def check_engine_cycle_order_within(frame: pd.DataFrame, name: str = "cycle_order") -> CheckResult:
    """Each engine is one contiguous block whose cycles run 1, 2, 3, ...

    Unlike :func:`check_engine_cycle_order` this does not require engines to
    be numbered 1..N, so it also applies to a split that holds a subset of
    engines.
    """
    unit = frame[schemas.CMAPSS_UNIT].to_numpy()
    cycle = frame[schemas.CMAPSS_CYCLE].to_numpy()
    problems: list[str] = []
    if len(frame):
        new_engine = np.concatenate(([True], unit[1:] != unit[:-1]))
        if int(new_engine.sum()) != len(np.unique(unit)):
            problems.append("rows of an engine are not contiguous")
        if (cycle[new_engine] != 1).any():
            problems.append("an engine does not start at cycle 1")
        steps = cycle[1:] - cycle[:-1]
        if (steps[~new_engine[1:]] != 1).any():
            problems.append("cycles within an engine are not consecutive")
    return _result(
        name,
        not problems,
        "each engine's cycles are contiguous and consecutive",
        "; ".join(problems),
        problems=problems,
    )
