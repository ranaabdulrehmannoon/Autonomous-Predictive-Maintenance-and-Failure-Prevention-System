"""Loaders, data-quality checks, outlier analysis, splits and transformers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predmaint.data import schemas
from predmaint.data.loaders import DataLoadError, load_ai4i, load_cmapss, load_cmapss_rul
from predmaint.preprocessing import quality
from predmaint.preprocessing.outliers import any_outlier_mask, iqr_bounds, outlier_summary
from predmaint.preprocessing.quality import DataQualityError, Severity
from predmaint.preprocessing.splits import split_units, stratified_three_way_split
from predmaint.preprocessing.transformers import (
    ConditionScaler,
    CorrelationFilter,
    NotFittedError,
    OperatingConditionEncoder,
    select_informative_columns,
)

from . import fake_raw

UNIT, CYCLE, CONDITION = schemas.CMAPSS_UNIT, schemas.CMAPSS_CYCLE, schemas.CMAPSS_CONDITION


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("raw")
    fake_raw.write_ai4i(root)
    fake_raw.write_cmapss(root, subsets=("FD001", "FD002"))
    return root


@pytest.fixture
def ai4i(raw_dir: Path) -> pd.DataFrame:
    return load_ai4i(raw_dir)


@pytest.fixture
def train(raw_dir: Path) -> pd.DataFrame:
    return load_cmapss(raw_dir, "FD001", "train")


def failed(report: quality.QualityReport) -> set[str]:
    return {check.name for check in report.checks if not check.passed}


# --- Loaders ---------------------------------------------------------------------


def test_ai4i_loader_returns_typed_snake_case_columns(ai4i: pd.DataFrame) -> None:
    assert list(ai4i.columns) == list(schemas.AI4I_RENAME.values())
    assert all(ai4i[c].dtype == "float64" for c in schemas.AI4I_SENSORS)
    assert all(ai4i[c].dtype == "int64" for c in ("udi", "machine_failure", "twf"))
    assert list(ai4i["type"].cat.categories) == ["L", "M", "H"]
    assert ai4i["type"].cat.ordered


def test_cmapss_loader_names_columns_and_types(train: pd.DataFrame) -> None:
    assert tuple(train.columns) == schemas.CMAPSS_COLUMNS
    assert train[UNIT].dtype == "int64"
    assert train[CYCLE].dtype == "int64"
    assert train["sensor_21"].dtype == "float64"


def test_rul_loader_is_indexed_by_engine_starting_at_one(raw_dir: Path) -> None:
    rul = load_cmapss_rul(raw_dir, "FD001")

    assert list(rul.index) == [1, 2, 3, 4, 5, 6]
    assert rul.index.name == UNIT
    assert rul.dtype == "int64"


def test_loaders_report_missing_files_and_unknown_subsets(tmp_path: Path, raw_dir: Path) -> None:
    with pytest.raises(DataLoadError, match="predmaint-data download"):
        load_ai4i(tmp_path)
    with pytest.raises(DataLoadError, match="Unknown C-MAPSS subset"):
        load_cmapss(raw_dir, "FD009", "train")
    with pytest.raises(DataLoadError, match="Raw file not found"):
        load_cmapss(raw_dir, "FD003", "train")


def test_cmapss_loader_rejects_wrong_column_count(tmp_path: Path) -> None:
    directory = tmp_path / "nasa_cmapss" / "extracted"
    directory.mkdir(parents=True)
    (directory / "train_FD001.txt").write_text("1 1 0.5 0.5\n1 2 0.5 0.5\n", encoding="ascii")

    with pytest.raises(DataLoadError, match="expected 26 columns, found 4"):
        load_cmapss(tmp_path, "FD001", "train")


# --- AI4I quality ----------------------------------------------------------------


def test_clean_ai4i_has_no_errors(ai4i: pd.DataFrame) -> None:
    report = quality.check_ai4i(ai4i)

    assert report.ok
    assert report.errors == []
    report.raise_for_errors()


def test_missing_values_are_detected(ai4i: pd.DataFrame) -> None:
    ai4i.loc[3, "torque_nm"] = np.nan
    report = quality.check_ai4i(ai4i)

    assert "missing_values" in failed(report)
    with pytest.raises(DataQualityError, match="missing_values"):
        report.raise_for_errors()


def test_infinite_values_are_detected(ai4i: pd.DataFrame) -> None:
    ai4i.loc[3, "torque_nm"] = np.inf

    assert "finite_values" in failed(quality.check_ai4i(ai4i))


def test_invalid_types_are_detected(ai4i: pd.DataFrame) -> None:
    ai4i["torque_nm"] = ai4i["torque_nm"].astype(str)

    assert "dtypes" in failed(quality.check_ai4i(ai4i))


def test_duplicate_identifiers_are_errors_and_duplicate_observations_warnings(
    ai4i: pd.DataFrame,
) -> None:
    doubled = pd.concat([ai4i, ai4i.iloc[[0]]], ignore_index=True)
    report = quality.check_ai4i(doubled)

    assert "duplicate_udi" in {c.name for c in report.errors}
    assert "duplicate_observations" in {c.name for c in report.warnings}


def test_invalid_labels_and_categories_are_detected(ai4i: pd.DataFrame) -> None:
    ai4i.loc[0, "machine_failure"] = 2
    ai4i["type"] = ai4i["type"].astype(object)
    ai4i.loc[1, "type"] = "X"
    names = failed(quality.check_ai4i(ai4i))

    assert "allowed_values[machine_failure]" in names
    assert "allowed_values[type]" in names


def test_physically_impossible_readings_are_detected(ai4i: pd.DataFrame) -> None:
    ai4i.loc[0, "rotational_speed_rpm"] = 0.0
    ai4i.loc[1, "tool_wear_min"] = -5.0
    names = failed(quality.check_ai4i(ai4i))

    assert {"range[rotational_speed_rpm]", "range[tool_wear_min]"} <= names


def test_target_inconsistencies_are_counted_as_warnings(ai4i: pd.DataFrame) -> None:
    clean = ai4i.copy()
    clean["rnf"] = 0
    assert [c.passed for c in quality.check_ai4i_target_consistency(clean)] == [True, True]

    broken = clean.copy()
    no_failure = broken.index[broken["machine_failure"] == 0][:3]
    failure = broken.index[broken["machine_failure"] == 1][:2]
    broken.loc[no_failure, "osf"] = 1
    broken.loc[failure, list(schemas.AI4I_MODE_LABELS)] = 0
    without_mode, without_failure = quality.check_ai4i_target_consistency(broken)

    assert (without_mode.passed, without_mode.details["rows"]) == (False, 2)
    assert (without_failure.passed, without_failure.details["rows"]) == (False, 3)
    assert without_mode.severity is Severity.WARNING


def test_unexpected_columns_are_detected(ai4i: pd.DataFrame) -> None:
    report = quality.check_ai4i(ai4i.rename(columns={"torque_nm": "torque"}))

    assert "columns" in failed(report)


# --- C-MAPSS quality -------------------------------------------------------------


def test_clean_cmapss_has_no_errors(raw_dir: Path, train: pd.DataFrame) -> None:
    test = load_cmapss(raw_dir, "FD001", "test")
    report = quality.check_cmapss(train, test, load_cmapss_rul(raw_dir, "FD001"), "FD001")

    assert report.ok
    assert failed(report) == set()


def test_engine_cycle_ordering_problems_are_detected(train: pd.DataFrame) -> None:
    assert quality.check_engine_cycle_order(train).passed

    gap = train.drop(index=5).reset_index(drop=True)
    shuffled = train.sample(frac=1, random_state=0).reset_index(drop=True)
    no_first = train[train[UNIT] > 1].reset_index(drop=True)

    assert not quality.check_engine_cycle_order(gap).passed
    assert not quality.check_engine_cycle_order(shuffled).passed
    assert "first row is unit 2" in quality.check_engine_cycle_order(no_first).message
    # A subset of engines is fine for the within-engine variant...
    assert quality.check_engine_cycle_order_within(no_first).passed
    # ...but gaps and shuffling are not.
    assert not quality.check_engine_cycle_order_within(gap).passed
    assert not quality.check_engine_cycle_order_within(shuffled).passed


def test_duplicate_engine_cycles_are_detected(raw_dir: Path, train: pd.DataFrame) -> None:
    doubled = pd.concat([train.iloc[:10], train.iloc[[9]], train.iloc[10:]], ignore_index=True)
    test = load_cmapss(raw_dir, "FD001", "test")
    report = quality.check_cmapss(doubled, test, load_cmapss_rul(raw_dir, "FD001"), "FD001")

    assert "train.duplicate_engine_cycles" in failed(report)


def test_train_test_schema_mismatch_is_detected(train: pd.DataFrame) -> None:
    assert quality.check_schema_match(train, train.copy()).passed

    missing_column = quality.check_schema_match(train, train.drop(columns="sensor_3"))
    wrong_type = quality.check_schema_match(train, train.astype({"sensor_3": "float32"}))

    assert "train only ['sensor_3']" in missing_column.message
    assert "dtypes differ" in wrong_type.message


def test_rul_file_must_cover_exactly_the_test_engines(raw_dir: Path) -> None:
    test = load_cmapss(raw_dir, "FD001", "test")
    rul = load_cmapss_rul(raw_dir, "FD001")
    assert quality.check_rul_file(rul, test).passed

    assert "5 RUL values for 6 test engines" in quality.check_rul_file(rul.iloc[:5], test).message
    negative = rul.copy()
    negative.iloc[0] = -3
    assert "negative RUL" in quality.check_rul_file(negative, test).message


def test_invalid_rul_targets_are_detected() -> None:
    frame = pd.DataFrame({UNIT: [1, 1, 1, 2, 2], CYCLE: [1, 2, 3, 1, 2], "rul": [2, 1, 0, 1, 0]})
    assert all(c.passed for c in quality.check_rul_target(frame, ends_at_zero=True))

    def names(rul: list[float]) -> set[str]:
        checks = quality.check_rul_target(frame.assign(rul=rul), ends_at_zero=True)
        return {c.name for c in checks if not c.passed}

    assert "rul_target.non_negative" in names([1, 0, -1, 1, 0])
    assert "rul_target.present" in names([2, np.nan, 0, 1, 0])
    assert "rul_target.decreases_by_one" in names([4, 2, 0, 1, 0])
    assert "rul_target.ends_at_zero" in names([3, 2, 1, 1, 0])
    # A truncated (test) engine legitimately ends above zero.
    truncated = quality.check_rul_target(frame.assign(rul=[9, 8, 7, 5, 4]), ends_at_zero=False)
    assert all(c.passed for c in truncated)


# --- Generic checks --------------------------------------------------------------


def test_feature_matrix_check_rejects_nan_inf_and_text() -> None:
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.inf, 1.0], "c": ["x", "y"]})
    results = {c.name: c.passed for c in quality.check_feature_matrix(frame, ["a", "b", "c"])}

    assert results == {
        "feature_matrix.numeric": False,
        "feature_matrix.missing_values": False,
        "feature_matrix.finite_values": False,
    }
    clean = pd.DataFrame({"a": [1.0, 2.0]})
    assert all(c.passed for c in quality.check_feature_matrix(clean, ["a"]))


def test_forbidden_feature_check_names_the_leaking_columns() -> None:
    result = quality.check_no_forbidden_features(
        ["torque_nm", "twf", "udi"], schemas.AI4I_LEAKAGE_COLUMNS
    )

    assert not result.passed
    assert result.details["leaked"] == ["twf", "udi"]
    assert quality.check_no_forbidden_features(["torque_nm"], schemas.AI4I_LEAKAGE_COLUMNS).passed


def test_disjoint_check_reports_overlap_sizes() -> None:
    assert quality.check_disjoint({"train": [1, 2], "val": [3], "test": [4]}).passed

    result = quality.check_disjoint({"train": [1, 2, 3], "val": [3, 4], "test": [1, 2]})

    assert result.details["overlaps"] == {"train&val": 1, "train&test": 2}


def test_report_serialises_and_separates_errors_from_warnings() -> None:
    report = quality.QualityReport("demo")
    report.add(
        quality.CheckResult("ok", True, "fine"),
        quality.CheckResult("warn", False, "hmm", Severity.WARNING),
    )
    assert len(report.errors) == 0

    report.add(quality.CheckResult("bad", False, "broken"))
    summary = report.to_dict()

    assert len(report.errors) == 1
    assert (summary["checks_run"], summary["errors"], summary["warnings"]) == (3, 1, 1)


# --- Outliers --------------------------------------------------------------------


def test_iqr_bounds_match_a_hand_calculation() -> None:
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 100.0])  # Q1 = 3, Q3 = 7

    assert iqr_bounds(values) == (-3.0, 13.0)
    assert any_outlier_mask(pd.DataFrame({"v": values}), ["v"]).tolist() == [False] * 8 + [True]


def test_outlier_summary_shows_what_removal_would_cost() -> None:
    frame = pd.DataFrame(
        {"speed": [10.0] * 5 + [11.0] * 5 + [500.0, 600.0], "failure": [0] * 9 + [1, 1, 1]}
    )
    row = outlier_summary(frame, ["speed"], target="failure").loc["speed"]

    assert row["outliers"] == 2
    assert row["target_rate_outliers"] == 1.0
    assert row["target_rate_inliers"] == pytest.approx(0.1)
    assert row["share_of_positives_lost_if_removed"] == pytest.approx(2 / 3)
    assert len(frame) == 12  # analysis only: nothing was removed


# --- Splits ----------------------------------------------------------------------


def test_stratified_split_is_complete_disjoint_and_keeps_class_shares() -> None:
    labels = pd.Series([1] * 40 + [0] * 960)
    split = stratified_three_way_split(labels, val_fraction=0.15, test_fraction=0.15, seed=7)
    parts = split.as_dict()

    assert sorted(np.concatenate(list(parts.values())).tolist()) == list(range(1000))
    assert {name: len(index) for name, index in parts.items()} == {
        "train": 700,
        "val": 150,
        "test": 150,
    }
    assert {name: int(labels.iloc[index].sum()) for name, index in parts.items()} == {
        "train": 28,
        "val": 6,
        "test": 6,
    }


def test_stratified_split_is_reproducible_and_seed_dependent() -> None:
    labels = pd.Series([1] * 40 + [0] * 960)

    def split(seed: int) -> np.ndarray:
        return stratified_three_way_split(
            labels, val_fraction=0.15, test_fraction=0.15, seed=seed
        ).test

    assert np.array_equal(split(7), split(7))
    assert not np.array_equal(split(7), split(8))


@pytest.mark.parametrize(("val", "test"), [(0.0, 0.2), (0.6, 0.5), (0.2, 1.0)])
def test_stratified_split_rejects_invalid_fractions(val: float, test: float) -> None:
    with pytest.raises(ValueError, match="must be in"):
        stratified_three_way_split([0, 1] * 50, val_fraction=val, test_fraction=test, seed=0)


def test_unit_split_keeps_engines_whole_and_is_reproducible() -> None:
    units = np.repeat(np.arange(1, 101), 30)  # 100 engines, 30 rows each
    train_units, val_units = split_units(units, val_fraction=0.2, seed=42)

    assert len(train_units) == 80
    assert len(val_units) == 20
    assert set(train_units) & set(val_units) == set()
    assert set(train_units) | set(val_units) == set(range(1, 101))
    again = split_units(units, val_fraction=0.2, seed=42)
    assert np.array_equal(again[1], val_units)
    assert not np.array_equal(split_units(units, val_fraction=0.2, seed=43)[1], val_units)


def test_unit_split_edge_cases() -> None:
    train_units, val_units = split_units([1, 2], val_fraction=0.01, seed=0)
    assert (len(train_units), len(val_units)) == (1, 1)  # never an empty side

    with pytest.raises(ValueError, match="at least two engines"):
        split_units([5, 5, 5], val_fraction=0.2, seed=0)
    with pytest.raises(ValueError, match="val_fraction"):
        split_units([1, 2, 3], val_fraction=1.5, seed=0)


# --- Transformers ----------------------------------------------------------------


def test_correlation_filter_drops_constants_and_near_duplicates_keeping_the_first() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    frame = pd.DataFrame(
        {
            "a": a,
            "a_copy": a * 3 + rng.normal(scale=0.01, size=500),
            "independent": rng.normal(size=500),
            "constant": 1.0,
        }
    )
    selector = CorrelationFilter(0.95).fit(frame, ["a", "a_copy", "independent", "constant"])

    assert selector.kept == ["a", "independent"]
    assert selector.dropped_["constant"] == "constant in the training split"
    assert "with a (threshold 0.95)" in selector.dropped_["a_copy"]
    # Order decides which of a correlated pair survives.
    assert CorrelationFilter(0.95).fit(frame, ["a_copy", "a"]).kept == ["a_copy"]


def test_unfitted_transformers_raise() -> None:
    with pytest.raises(NotFittedError):
        _ = CorrelationFilter().kept
    with pytest.raises(NotFittedError):
        ConditionScaler().transform(pd.DataFrame())
    with pytest.raises(NotFittedError):
        OperatingConditionEncoder().transform(pd.DataFrame())


def test_condition_encoder_finds_one_regime_and_six_regimes(raw_dir: Path) -> None:
    single = load_cmapss(raw_dir, "FD001", "train")
    multi = load_cmapss(raw_dir, "FD002", "train")

    assert OperatingConditionEncoder().fit(single).n_conditions == 1
    encoder = OperatingConditionEncoder().fit(multi)
    assert encoder.conditions_ == fake_raw.CONDITIONS
    ids = encoder.transform(multi)
    assert sorted(ids.unique()) == [0, 1, 2, 3, 4, 5]
    assert ids.index.equals(multi.index)


def test_condition_encoder_rejects_an_unseen_regime(train: pd.DataFrame) -> None:
    encoder = OperatingConditionEncoder().fit(train)
    strange = train.head(3).assign(op_setting_1=77.0)

    with pytest.raises(ValueError, match="not seen during fit"):
        encoder.transform(strange)


def test_condition_scaler_standardises_within_each_condition() -> None:
    frame = pd.DataFrame(
        {
            CONDITION: [0, 0, 0, 1, 1, 1],
            "s": [10.0, 20.0, 30.0, 1000.0, 2000.0, 3000.0],
            "flat": [5.0, 5.0, 5.0, 9.0, 9.0, 9.0],
        }
    )
    scaled = ConditionScaler().fit(frame, ["s", "flat"], condition=CONDITION).transform(frame)

    expected = [-1.2247449, 0.0, 1.2247449]
    assert scaled["s"].tolist() == pytest.approx(expected * 2)
    assert scaled["flat"].tolist() == [0.0] * 6  # constant within a condition -> 0, not NaN


def test_condition_scaler_uses_fit_statistics_for_new_data() -> None:
    fit = pd.DataFrame({CONDITION: [0, 0], "s": [0.0, 10.0]})  # mean 5, std 5
    new = pd.DataFrame({CONDITION: [0], "s": [20.0]}, index=[99])
    scaler = ConditionScaler().fit(fit, ["s"], condition=CONDITION)

    assert scaler.transform(new)["s"].tolist() == [3.0]
    assert scaler.transform(new).index.tolist() == [99]
    with pytest.raises(ValueError, match="not seen during fit"):
        scaler.transform(pd.DataFrame({CONDITION: [4], "s": [1.0]}))


def test_uninformative_sensor_selection(train: pd.DataFrame) -> None:
    frame = train.assign(**{CONDITION: 0})
    frame["sensor_3"] = np.where(frame[CYCLE] % 2 == 0, 21.60, 21.61)  # two quantisation levels
    kept, dropped = select_informative_columns(
        frame, schemas.CMAPSS_SENSOR_COLUMNS, condition=CONDITION
    )

    expected_dropped = {f"sensor_{n}" for n in fake_raw.CONSTANT_SENSORS} | {"sensor_3"}
    assert set(dropped) == expected_dropped
    assert set(kept) == set(schemas.CMAPSS_SENSOR_COLUMNS) - expected_dropped
    assert "at most 2 distinct value(s)" in dropped["sensor_3"]
