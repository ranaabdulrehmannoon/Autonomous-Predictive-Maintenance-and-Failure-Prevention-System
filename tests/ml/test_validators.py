"""Content validators, exercised on generated files with the real schemas."""

from __future__ import annotations

from pathlib import Path

import pytest

from predmaint.data import schemas
from predmaint.data.validators import validate_ai4i, validate_cmapss, validate_femto

# --- AI4I ----------------------------------------------------------------------


def ai4i_row(index: int, *, failure: bool = False) -> list[str]:
    kind = "LMH"[index % 3]
    flag = "1" if failure else "0"
    return [
        str(index), f"{kind}{10000 + index}", kind,
        "298.1", "308.6", "1551", "42.8", str(index % 250),
        flag, flag, "0", "0", "0", "0",
    ]  # fmt: skip


def write_ai4i(directory: Path, rows: list[list[str]], header: list[str] | None = None) -> None:
    lines = [",".join(header or schemas.AI4I_COLUMNS)] + [",".join(row) for row in rows]
    # Mirror the published file: UTF-8 BOM and CRLF line endings.
    (directory / schemas.AI4I_FILENAME).write_bytes(
        b"\xef\xbb\xbf" + "\r\n".join(lines).encode() + b"\r\n"
    )


def valid_ai4i_rows() -> list[list[str]]:
    return [ai4i_row(i, failure=i <= 300) for i in range(1, schemas.AI4I_ROW_COUNT + 1)]


def test_valid_ai4i_file_passes_and_reports_statistics(tmp_path: Path) -> None:
    write_ai4i(tmp_path, valid_ai4i_rows())

    outcome = validate_ai4i(tmp_path)

    assert outcome.issues == []
    assert outcome.stats["rows"] == 10_000
    assert outcome.stats["failures"] == 300
    assert outcome.stats["failure_rate"] == 0.03
    assert outcome.stats["failure_modes"]["TWF"] == 300
    assert sum(outcome.stats["type_counts"].values()) == 10_000


def test_ai4i_missing_file_is_reported(tmp_path: Path) -> None:
    assert validate_ai4i(tmp_path).issues == ["ai4i2020.csv: file is missing"]


def test_ai4i_renamed_column_is_reported(tmp_path: Path) -> None:
    header = [c if c != "Torque [Nm]" else "Torque" for c in schemas.AI4I_COLUMNS]
    write_ai4i(tmp_path, valid_ai4i_rows(), header=header)

    (issue,) = validate_ai4i(tmp_path).issues
    assert "unexpected columns" in issue


def test_ai4i_truncated_file_is_reported(tmp_path: Path) -> None:
    write_ai4i(tmp_path, valid_ai4i_rows()[:9_000])

    assert validate_ai4i(tmp_path).issues == ["ai4i2020.csv: expected 10000 rows, found 9000"]


@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [
        ("Torque [Nm]", "n/a", "non-numeric 'Torque [Nm]'"),
        ("Machine failure", "2", "'Machine failure' is not 0/1"),
        ("Type", "X", "unknown Type 'X'"),
    ],
)
def test_ai4i_bad_values_are_reported_with_line_numbers(
    tmp_path: Path, column: str, value: str, expected: str
) -> None:
    rows = valid_ai4i_rows()
    rows[4][schemas.AI4I_COLUMNS.index(column)] = value
    write_ai4i(tmp_path, rows)

    (issue,) = validate_ai4i(tmp_path).issues
    assert "line 6" in issue
    assert expected in issue


def test_ai4i_short_row_is_reported(tmp_path: Path) -> None:
    rows = valid_ai4i_rows()
    rows[0] = rows[0][:10]
    write_ai4i(tmp_path, rows)

    (issue,) = validate_ai4i(tmp_path).issues
    assert "line 2: wrong number of fields" in issue


def test_ai4i_repeated_issues_are_capped(tmp_path: Path) -> None:
    rows = valid_ai4i_rows()
    for row in rows[:50]:
        row[schemas.AI4I_COLUMNS.index("Torque [Nm]")] = "bad"
    write_ai4i(tmp_path, rows)

    issues = validate_ai4i(tmp_path).issues
    assert len(issues) == 6
    assert issues[-1].endswith("further issues suppressed")


def test_ai4i_binary_garbage_is_reported_not_raised(tmp_path: Path) -> None:
    (tmp_path / schemas.AI4I_FILENAME).write_bytes(b"\xff\xfe\x00\x81" * 100)

    issues = validate_ai4i(tmp_path).issues
    assert issues
    assert issues[0].startswith("ai4i2020.csv:")


# --- C-MAPSS ---------------------------------------------------------------------


def cmapss_line(unit: int, cycle: int) -> str:
    values = [str(unit), str(cycle), "-0.0007", "-0.0004", "100.0"] + ["518.67"] * 21
    return " ".join(values) + "  \n"  # the real files end lines with trailing spaces


def write_trajectories(path: Path, units: int, cycles: int = 2) -> None:
    path.write_text(
        "".join(cmapss_line(u, c) for u in range(1, units + 1) for c in range(1, cycles + 1)),
        encoding="ascii",
    )


def write_cmapss(directory: Path) -> None:
    for subset in schemas.CMAPSS_SUBSETS:
        write_trajectories(directory / subset.train_file, subset.train_units)
        write_trajectories(directory / subset.test_file, subset.test_units)
        (directory / subset.rul_file).write_text("112 \n" * subset.test_units, encoding="ascii")


def test_valid_cmapss_passes_and_reports_statistics(tmp_path: Path) -> None:
    write_cmapss(tmp_path)

    outcome = validate_cmapss(tmp_path)

    assert outcome.issues == []
    assert outcome.stats["columns"] == 26
    assert outcome.stats["sensors"] == 21
    assert outcome.stats["subsets"]["FD002"] == {
        "train_rows": 520,
        "train_units": 260,
        "test_rows": 518,
        "test_units": 259,
        "rul_values": 259,
    }
    assert set(outcome.stats["subsets"]) == {"FD001", "FD002", "FD003", "FD004"}


def test_cmapss_missing_files_are_each_reported(tmp_path: Path) -> None:
    write_cmapss(tmp_path)
    (tmp_path / "train_FD003.txt").unlink()
    (tmp_path / "RUL_FD001.txt").unlink()

    assert sorted(validate_cmapss(tmp_path).issues) == [
        "RUL_FD001.txt: file is missing",
        "train_FD003.txt: file is missing",
    ]


def test_cmapss_wrong_column_count_is_reported(tmp_path: Path) -> None:
    write_cmapss(tmp_path)
    path = tmp_path / "train_FD001.txt"
    lines = path.read_text(encoding="ascii").splitlines(keepends=True)
    lines[2] = " ".join(lines[2].split()[:25]) + "\n"
    path.write_text("".join(lines), encoding="ascii")

    issues = validate_cmapss(tmp_path).issues
    assert "train_FD001.txt: line 3: expected 26 columns, found 25" in issues


def test_cmapss_non_numeric_value_is_reported(tmp_path: Path) -> None:
    write_cmapss(tmp_path)
    path = tmp_path / "test_FD004.txt"
    path.write_text(path.read_text(encoding="ascii").replace("518.67", "NaN?", 1), encoding="ascii")

    assert "test_FD004.txt: line 1: non-numeric value" in validate_cmapss(tmp_path).issues


def test_cmapss_gap_in_cycles_is_reported(tmp_path: Path) -> None:
    write_cmapss(tmp_path)
    path = tmp_path / "train_FD001.txt"
    lines = path.read_text(encoding="ascii").splitlines(keepends=True)
    del lines[0]  # unit 1 now starts at cycle 2
    path.write_text("".join(lines), encoding="ascii")

    issues = validate_cmapss(tmp_path).issues
    assert any("train_FD001.txt: line 1: out-of-sequence unit/cycle 1/2" in i for i in issues)


def test_cmapss_missing_units_are_reported(tmp_path: Path) -> None:
    write_cmapss(tmp_path)
    write_trajectories(tmp_path / "train_FD001.txt", units=90)

    assert "train_FD001.txt: expected 100 units, found 90" in validate_cmapss(tmp_path).issues


def test_cmapss_rul_count_must_match_test_units(tmp_path: Path) -> None:
    write_cmapss(tmp_path)
    (tmp_path / "RUL_FD001.txt").write_text("50\n" * 99, encoding="ascii")

    assert (
        "RUL_FD001.txt: 99 RUL values but 100 test units in test_FD001.txt"
        in validate_cmapss(tmp_path).issues
    )


def test_cmapss_rul_must_be_non_negative_integers(tmp_path: Path) -> None:
    write_cmapss(tmp_path)
    (tmp_path / "RUL_FD003.txt").write_text("-5\n" + "50\n" * 99, encoding="ascii")

    issues = validate_cmapss(tmp_path).issues
    assert "RUL_FD003.txt: line 1: RUL is not a non-negative integer: '-5'" in issues


# --- Schemas ---------------------------------------------------------------------


def test_schema_constants_are_consistent() -> None:
    assert len(schemas.AI4I_COLUMNS) == 14
    assert len(set(schemas.AI4I_COLUMNS)) == 14
    assert schemas.AI4I_TARGET not in schemas.AI4I_SENSOR_FEATURES
    assert not set(schemas.AI4I_FAILURE_MODES) & set(schemas.AI4I_SENSOR_FEATURES)
    assert len(schemas.CMAPSS_COLUMNS) == 26
    assert schemas.CMAPSS_SENSOR_COLUMNS[0] == "sensor_1"
    assert schemas.CMAPSS_SENSOR_COLUMNS[-1] == "sensor_21"
    assert [s.name for s in schemas.CMAPSS_SUBSETS] == ["FD001", "FD002", "FD003", "FD004"]


# --- FEMTO -----------------------------------------------------------------------

ACC_ROW = "9,39,39,65664,0.552,-0.146"
TEMP_ROW = "9,40,47,5,70.378"


SMALL_FEMTO: dict[str, dict[str, tuple[int, int]]] = {
    "Learning_set": {"Bearing1_1": (4, 2), "Bearing2_2": (3, 0)},
    "Test_set": {"Bearing1_3": (2, 0)},
    "Full_Test_Set": {"Bearing1_3": (5, 1)},
}


@pytest.fixture
def small_femto(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shrink the pinned layout so tests need a handful of files, not 43,592.

    The validator logic is identical; only the expected counts are smaller.
    The real counts are checked against the real dataset in the integration
    tests and against the published totals below.
    """
    monkeypatch.setattr(schemas, "FEMTO_RECORDINGS", SMALL_FEMTO)


def write_femto(root: Path, *, delimiter: str = ",") -> None:
    acc_body = "\n".join([ACC_ROW.replace(",", delimiter)] * schemas.FEMTO_ACC_ROWS_PER_FILE)
    temp_body = "\n".join([TEMP_ROW.replace(",", delimiter)] * 600)
    for set_name, bearings in SMALL_FEMTO.items():
        for bearing, (acc_count, temp_count) in bearings.items():
            directory = root / set_name / bearing
            directory.mkdir(parents=True)
            for kind, count, body in (
                ("acc", acc_count, acc_body),
                ("temp", temp_count, temp_body),
            ):
                for index in range(1, count + 1):
                    (directory / f"{kind}_{index:05d}.csv").write_text(body, encoding="ascii")


@pytest.mark.usefixtures("small_femto")
def test_valid_femto_tree_passes_and_reports_statistics(tmp_path: Path) -> None:
    write_femto(tmp_path)

    outcome = validate_femto(tmp_path)

    assert outcome.issues == []
    assert outcome.stats["sets"] == {"Learning_set": 2, "Test_set": 1, "Full_Test_Set": 1}
    assert outcome.stats["bearing_recordings"] == 4
    assert outcome.stats["vibration_files"] == 14
    assert outcome.stats["temperature_files"] == 3


@pytest.mark.usefixtures("small_femto")
def test_femto_problems_are_reported_per_bearing(tmp_path: Path) -> None:
    write_femto(tmp_path)
    for file in (tmp_path / "Test_set" / "Bearing1_3").iterdir():
        file.unlink()
    (tmp_path / "Test_set" / "Bearing1_3").rmdir()
    (tmp_path / "Learning_set" / "Bearing2_2" / "acc_00003.csv").unlink()
    first = tmp_path / "Learning_set" / "Bearing1_1" / "acc_00001.csv"
    first.write_text(
        first.read_text(encoding="ascii").replace("0.552", "oops", 1), encoding="ascii"
    )
    short = tmp_path / "Full_Test_Set" / "Bearing1_3" / "acc_00001.csv"
    short.write_text("\n".join([ACC_ROW] * 100), encoding="ascii")
    (tmp_path / "Full_Test_Set" / "Bearing1_3" / "temp_00001.csv").write_text("", encoding="ascii")

    assert sorted(validate_femto(tmp_path).issues) == [
        "Full_Test_Set/Bearing1_3: acc_00001.csv: expected 2560 rows, found 100",
        "Full_Test_Set/Bearing1_3: temp_00001.csv is empty",
        "Learning_set/Bearing1_1: acc_00001.csv line 1: expected 6 numeric fields",
        "Learning_set/Bearing2_2: expected 3 acc files, found 2",
        "Test_set/Bearing1_3: directory is missing",
    ]


@pytest.mark.usefixtures("small_femto")
def test_femto_semicolon_delimited_files_are_accepted(tmp_path: Path) -> None:
    write_femto(tmp_path, delimiter=";")

    assert validate_femto(tmp_path).issues == []


def test_femto_recording_counts_match_the_published_totals() -> None:
    files = {
        name: sum(acc + temp for acc, temp in bearings.values())
        for name, bearings in schemas.FEMTO_RECORDINGS.items()
    }
    # File counts of the three published archives (Test_set.zip minus its two
    # embedded duplicate archives).
    assert files == {"Learning_set": 8384, "Test_set": 15685, "Full_Test_Set": 19523}
