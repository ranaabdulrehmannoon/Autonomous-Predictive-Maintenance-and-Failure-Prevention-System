"""Content validation of extracted raw datasets.

Checksums prove the files are the bytes that were published; these validators
prove the files are *readable and shaped as the rest of the system expects*
(columns, row counts, value domains). They use only the standard library so
verification stays cheap and has no heavy dependencies.

Each validator takes the directory holding a dataset's extracted files and
returns a :class:`ValidationOutcome`. Validators report problems; they never
raise for bad data and never modify files.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from predmaint.data import schemas

_MAX_ISSUES_PER_FILE = 5


@dataclass
class ValidationOutcome:
    """Problems found in a dataset plus descriptive statistics about it."""

    issues: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.issues


Validator = Callable[[Path], ValidationOutcome]


class _IssueLog:
    """Collects issues for one file, capping repeats so reports stay readable."""

    def __init__(self, outcome: ValidationOutcome, filename: str) -> None:
        self._outcome = outcome
        self._filename = filename
        self._count = 0

    def add(self, message: str) -> None:
        self._count += 1
        if self._count <= _MAX_ISSUES_PER_FILE:
            self._outcome.issues.append(f"{self._filename}: {message}")
        elif self._count == _MAX_ISSUES_PER_FILE + 1:
            self._outcome.issues.append(f"{self._filename}: further issues suppressed")

    @property
    def clean(self) -> bool:
        return self._count == 0


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


# --- AI4I 2020 ---------------------------------------------------------------


def validate_ai4i(extracted_dir: Path) -> ValidationOutcome:
    """Check the AI4I CSV: header, row count, numeric sensors, binary labels."""
    outcome = ValidationOutcome()
    path = extracted_dir / schemas.AI4I_FILENAME
    log = _IssueLog(outcome, schemas.AI4I_FILENAME)
    if not path.is_file():
        log.add("file is missing")
        return outcome

    label_columns = (schemas.AI4I_TARGET, *schemas.AI4I_FAILURE_MODES)
    positives: Counter[str] = Counter()
    types: Counter[str] = Counter()
    rows = 0
    try:
        # utf-8-sig: the published file starts with a byte-order mark.
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            header = tuple(reader.fieldnames or ())
            if header != schemas.AI4I_COLUMNS:
                log.add(f"unexpected columns {list(header)}; expected {list(schemas.AI4I_COLUMNS)}")
                return outcome
            for line_no, row in enumerate(reader, start=2):
                rows += 1
                if None in row or any(value is None for value in row.values()):
                    log.add(f"line {line_no}: wrong number of fields")
                    continue
                for column in schemas.AI4I_SENSOR_FEATURES:
                    if not _is_number(row[column]):
                        log.add(f"line {line_no}: non-numeric {column!r}: {row[column]!r}")
                for column in label_columns:
                    if row[column] not in ("0", "1"):
                        log.add(f"line {line_no}: {column!r} is not 0/1: {row[column]!r}")
                    elif row[column] == "1":
                        positives[column] += 1
                if row["Type"] not in schemas.AI4I_TYPE_VALUES:
                    log.add(f"line {line_no}: unknown Type {row['Type']!r}")
                types[row["Type"]] += 1
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        log.add(f"unreadable: {exc}")
        return outcome

    if rows != schemas.AI4I_ROW_COUNT:
        log.add(f"expected {schemas.AI4I_ROW_COUNT} rows, found {rows}")

    outcome.stats = {
        "rows": rows,
        "columns": len(schemas.AI4I_COLUMNS),
        "target": schemas.AI4I_TARGET,
        "failures": positives[schemas.AI4I_TARGET],
        "failure_rate": round(positives[schemas.AI4I_TARGET] / rows, 4) if rows else None,
        "failure_modes": {mode: positives[mode] for mode in schemas.AI4I_FAILURE_MODES},
        "type_counts": dict(sorted(types.items())),
    }
    return outcome


# --- NASA C-MAPSS --------------------------------------------------------------


def _scan_cmapss_trajectories(path: Path, log: _IssueLog) -> tuple[int, int]:
    """Validate one train/test file; return ``(rows, units)``.

    Every line must hold 26 numbers. Units must be numbered 1..N without gaps
    and each unit's cycles must count 1, 2, 3, ... which is what makes the
    file a set of complete, ordered time series.
    """
    rows = 0
    unit = 0
    cycle = 0
    width = len(schemas.CMAPSS_COLUMNS)
    try:
        with path.open(encoding="ascii") as handle:
            for line_no, line in enumerate(handle, start=1):
                fields = line.split()
                if not fields:
                    continue
                rows += 1
                if len(fields) != width:
                    log.add(f"line {line_no}: expected {width} columns, found {len(fields)}")
                    continue
                if not all(_is_number(value) for value in fields):
                    log.add(f"line {line_no}: non-numeric value")
                    continue
                row_unit, row_cycle = int(float(fields[0])), int(float(fields[1]))
                if row_unit == unit and row_cycle == cycle + 1:
                    cycle = row_cycle
                elif row_unit == unit + 1 and row_cycle == 1:
                    unit, cycle = row_unit, 1
                else:
                    log.add(
                        f"line {line_no}: out-of-sequence unit/cycle {row_unit}/{row_cycle} "
                        f"after {unit}/{cycle}"
                    )
                    unit, cycle = row_unit, row_cycle
    except (OSError, UnicodeDecodeError) as exc:
        log.add(f"unreadable: {exc}")
    return rows, unit


def _scan_cmapss_rul(path: Path, log: _IssueLog) -> int:
    """Validate a RUL file (one non-negative integer per test unit); return its length."""
    count = 0
    try:
        with path.open(encoding="ascii") as handle:
            for line_no, line in enumerate(handle, start=1):
                value = line.strip()
                if not value:
                    continue
                count += 1
                if not value.isdigit():
                    log.add(f"line {line_no}: RUL is not a non-negative integer: {value!r}")
    except (OSError, UnicodeDecodeError) as exc:
        log.add(f"unreadable: {exc}")
    return count


def validate_cmapss(extracted_dir: Path) -> ValidationOutcome:
    """Check all four C-MAPSS subsets: shape, ordering, and train/test/RUL consistency."""
    outcome = ValidationOutcome()
    subsets: dict[str, dict[str, int]] = {}

    for subset in schemas.CMAPSS_SUBSETS:
        counts: dict[str, int] = {}
        for split, filename, expected_units in (
            ("train", subset.train_file, subset.train_units),
            ("test", subset.test_file, subset.test_units),
        ):
            log = _IssueLog(outcome, filename)
            path = extracted_dir / filename
            if not path.is_file():
                log.add("file is missing")
                continue
            rows, units = _scan_cmapss_trajectories(path, log)
            if log.clean and units != expected_units:
                log.add(f"expected {expected_units} units, found {units}")
            counts[f"{split}_rows"] = rows
            counts[f"{split}_units"] = units

        log = _IssueLog(outcome, subset.rul_file)
        rul_path = extracted_dir / subset.rul_file
        if not rul_path.is_file():
            log.add("file is missing")
        else:
            rul_values = _scan_cmapss_rul(rul_path, log)
            counts["rul_values"] = rul_values
            if "test_units" in counts and rul_values != counts["test_units"]:
                log.add(
                    f"{rul_values} RUL values but {counts['test_units']} test units in "
                    f"{subset.test_file}"
                )
        subsets[subset.name] = counts

    outcome.stats = {
        "columns": len(schemas.CMAPSS_COLUMNS),
        "sensors": len(schemas.CMAPSS_SENSOR_COLUMNS),
        "operational_settings": len(schemas.CMAPSS_SETTING_COLUMNS),
        "target": schemas.CMAPSS_RUL_COLUMN,
        "subsets": subsets,
        "total_rows": sum(
            counts.get("train_rows", 0) + counts.get("test_rows", 0) for counts in subsets.values()
        ),
    }
    return outcome


# --- FEMTO-ST / PRONOSTIA ------------------------------------------------------


def _check_femto_recording(path: Path, columns: int, rows: int | None, log: _IssueLog) -> None:
    """Parse one recording file fully: delimiter, column count, numeric values."""
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        log.add(f"{path.name} unreadable: {exc}")
        return
    if not lines:
        log.add(f"{path.name} is empty")
        return
    delimiter = next((d for d in schemas.FEMTO_DELIMITERS if d in lines[0]), None)
    if delimiter is None:
        log.add(f"{path.name}: no known delimiter in first line")
        return
    if rows is not None and len(lines) != rows:
        log.add(f"{path.name}: expected {rows} rows, found {len(lines)}")
    for line_no, line in enumerate(lines, start=1):
        fields = line.split(delimiter)
        if len(fields) != columns or not all(_is_number(value) for value in fields):
            log.add(f"{path.name} line {line_no}: expected {columns} numeric fields")
            return


def validate_femto(extracted_dir: Path) -> ValidationOutcome:
    """Check the FEMTO bearing tree: every set and bearing, and recording counts.

    The dataset has about 43,500 files, so parsing all of them on every
    verification would be slow. The directory structure and per-bearing file
    counts are checked exhaustively; the first vibration and temperature file
    of each bearing is parsed in full as a format check. Byte-level integrity
    of every file is covered separately by the manifest checksums.
    """
    outcome = ValidationOutcome()
    acc_total = temp_total = 0
    for set_name, bearings in schemas.FEMTO_RECORDINGS.items():
        for bearing, (expected_acc, expected_temp) in bearings.items():
            log = _IssueLog(outcome, f"{set_name}/{bearing}")
            directory = extracted_dir / set_name / bearing
            if not directory.is_dir():
                log.add("directory is missing")
                continue
            names = sorted(entry.name for entry in directory.iterdir() if entry.is_file())
            acc = [name for name in names if name.startswith("acc_") and name.endswith(".csv")]
            temp = [name for name in names if name.startswith("temp_") and name.endswith(".csv")]
            acc_total += len(acc)
            temp_total += len(temp)
            if len(acc) != expected_acc:
                log.add(f"expected {expected_acc} acc files, found {len(acc)}")
            if len(temp) != expected_temp:
                log.add(f"expected {expected_temp} temp files, found {len(temp)}")
            if acc:
                _check_femto_recording(
                    directory / acc[0],
                    len(schemas.FEMTO_ACC_COLUMNS),
                    schemas.FEMTO_ACC_ROWS_PER_FILE,
                    log,
                )
            if temp:
                _check_femto_recording(
                    directory / temp[0], len(schemas.FEMTO_TEMP_COLUMNS), None, log
                )

    outcome.stats = {
        "sets": {name: len(bearings) for name, bearings in schemas.FEMTO_RECORDINGS.items()},
        "bearing_recordings": sum(len(b) for b in schemas.FEMTO_RECORDINGS.values()),
        "vibration_files": acc_total,
        "temperature_files": temp_total,
        "vibration_columns": list(schemas.FEMTO_ACC_COLUMNS),
        "rows_per_vibration_file": schemas.FEMTO_ACC_ROWS_PER_FILE,
        "sampling_rate_hz": schemas.FEMTO_SAMPLING_RATE_HZ,
    }
    return outcome
