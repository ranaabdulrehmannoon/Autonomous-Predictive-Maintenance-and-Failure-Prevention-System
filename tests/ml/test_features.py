"""Feature engineering: AI4I features, C-MAPSS targets and time-series features, windows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from predmaint.data import schemas
from predmaint.features import cmapss as cf
from predmaint.features.ai4i import (
    ENGINEERED_NAMES,
    TYPE_FEATURES,
    Ai4iPreprocessor,
    encode_type,
    engineer_features,
)
from predmaint.features.sequences import make_windows
from predmaint.preprocessing.transformers import NotFittedError

UNIT, CYCLE = schemas.CMAPSS_UNIT, schemas.CMAPSS_CYCLE


def ai4i_rows(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    air = 300 + rng.normal(0, 2, n)
    frame = pd.DataFrame(
        {
            "udi": np.arange(1, n + 1),
            "product_id": [f"L{i}" for i in range(n)],
            "type": pd.Categorical(rng.choice(["L", "M", "H"], n), categories=["L", "M", "H"]),
            "air_temperature_k": air,
            "process_temperature_k": air + 10 + rng.normal(0, 1, n),
            "rotational_speed_rpm": 1500 + rng.gamma(2.0, 90.0, n),
            "torque_nm": 40 + rng.normal(0, 10, n),
            "tool_wear_min": rng.integers(0, 250, n).astype(float),
            "machine_failure": rng.integers(0, 2, n),
        }
    )
    for mode in schemas.AI4I_MODE_LABELS:
        frame[mode] = rng.integers(0, 2, n)
    return frame


def engines(lengths: dict[int, int], seed: int = 0) -> pd.DataFrame:
    """Engine rows with two noisy, drifting sensors."""
    rng = np.random.default_rng(seed)
    parts = []
    for unit, length in lengths.items():
        t = np.arange(1, length + 1)
        parts.append(
            pd.DataFrame(
                {
                    UNIT: unit,
                    CYCLE: t,
                    "a": 0.05 * t + rng.normal(0, 0.3, length),
                    "b": -0.02 * t + rng.normal(0, 0.3, length),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


# --- AI4I engineered features ------------------------------------------------------


def test_engineered_features_match_hand_calculations() -> None:
    row = pd.DataFrame(
        {
            "air_temperature_k": [298.0],
            "process_temperature_k": [308.5],
            "rotational_speed_rpm": [1500.0],
            "torque_nm": [40.0],
            "tool_wear_min": [100.0],
        }
    )
    out = engineer_features(row).iloc[0]

    assert out["temperature_difference_k"] == pytest.approx(10.5)
    assert out["mechanical_power_w"] == pytest.approx(6283.185307)  # 40 Nm * 157.0796 rad/s
    assert out["tool_strain_min_nm"] == pytest.approx(4000.0)
    assert out["heat_dissipation_index"] == pytest.approx(15750.0)
    assert out["torque_per_krpm"] == pytest.approx(26.6666667)
    assert out["tool_wear_squared"] == pytest.approx(10000.0)
    assert out["tool_wear_log1p"] == pytest.approx(np.log(101.0))
    assert list(out.index) == [*schemas.AI4I_SENSORS, *ENGINEERED_NAMES]


def test_engineering_handles_a_brand_new_tool_without_nan_or_inf() -> None:
    frame = ai4i_rows(5)
    frame["tool_wear_min"] = 0.0
    out = engineer_features(frame)

    assert np.isfinite(out.to_numpy()).all()
    assert (out["tool_wear_log1p"] == 0).all()


def test_engineering_only_needs_sensor_columns() -> None:
    frame = ai4i_rows(20)
    sensors_only = frame[list(schemas.AI4I_SENSORS)]

    pd.testing.assert_frame_equal(engineer_features(frame), engineer_features(sensors_only))
    with pytest.raises(KeyError, match="torque_nm"):
        engineer_features(frame.drop(columns="torque_nm"))


def test_type_encoding_is_one_hot_and_rejects_unknown_values() -> None:
    frame = pd.DataFrame({"type": ["L", "H", "M", "L"]})
    encoded = encode_type(frame)

    assert list(encoded.columns) == list(TYPE_FEATURES)
    assert encoded.to_numpy().tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]]
    with pytest.raises(ValueError, match="unknown or missing"):
        encode_type(pd.DataFrame({"type": ["L", "Z"]}))
    with pytest.raises(ValueError, match="unknown or missing"):
        encode_type(pd.DataFrame({"type": ["L", None]}))


# --- AI4I leakage ------------------------------------------------------------------


def test_features_do_not_depend_on_labels_or_identifiers() -> None:
    """Scrambling every label and identifier must leave the features unchanged."""
    frame = ai4i_rows(300)
    preprocessor = Ai4iPreprocessor().fit(frame)
    original = preprocessor.transform(frame)

    scrambled = frame.copy()
    rng = np.random.default_rng(1)
    for column in ("machine_failure", *schemas.AI4I_MODE_LABELS):
        scrambled[column] = rng.permutation(scrambled[column].to_numpy())
    scrambled["udi"] = rng.permutation(scrambled["udi"].to_numpy())
    scrambled["product_id"] = "X"
    refit = Ai4iPreprocessor().fit(scrambled).transform(scrambled)

    pd.testing.assert_frame_equal(original, refit)
    no_labels = frame.drop(
        columns=["machine_failure", *schemas.AI4I_MODE_LABELS, "udi", "product_id"]
    )
    pd.testing.assert_frame_equal(original, preprocessor.transform(no_labels))


def test_no_leakage_column_is_ever_a_feature() -> None:
    preprocessor = Ai4iPreprocessor().fit(ai4i_rows(300))

    assert set(preprocessor.feature_names) & schemas.AI4I_LEAKAGE_COLUMNS == set()
    assert "type" not in preprocessor.feature_names


def test_preprocessor_statistics_come_from_the_fit_data_only() -> None:
    frame = ai4i_rows(400)
    train, held_out = frame.iloc[:300], frame.iloc[300:]
    preprocessor = Ai4iPreprocessor().fit(train)

    numeric = preprocessor.numeric_features
    scaled_train = preprocessor.transform(train)[numeric]
    assert scaled_train.mean().abs().max() < 1e-9
    assert scaled_train.std(ddof=0).sub(1).abs().max() < 1e-9

    # Extreme held-out rows must not move what was learned from training.
    extreme = held_out.assign(torque_nm=held_out["torque_nm"] * 100)
    before = preprocessor.scaling_parameters()
    preprocessor.transform(extreme)
    assert preprocessor.scaling_parameters() == before
    expected = engineer_features(train)["torque_nm"]
    assert before["torque_nm"]["mean"] == pytest.approx(expected.mean())
    assert before["torque_nm"]["std"] == pytest.approx(expected.std(ddof=0))


def test_preprocessor_selection_and_type_option() -> None:
    frame = ai4i_rows(400)
    strict = Ai4iPreprocessor(correlation_threshold=0.5).fit(frame)
    loose = Ai4iPreprocessor(correlation_threshold=1.0).fit(frame)

    assert len(strict.numeric_features) < len(loose.numeric_features)
    assert set(strict.dropped_features) | set(strict.numeric_features) == {
        *schemas.AI4I_SENSORS,
        *ENGINEERED_NAMES,
    }
    # Raw sensors are preferred over derived features when two are near-duplicates.
    assert "tool_wear_min" in strict.numeric_features
    without_type = Ai4iPreprocessor(include_type=False).fit(frame)
    assert not set(TYPE_FEATURES) & set(without_type.feature_names)
    assert list(without_type.transform(frame).columns) == without_type.feature_names


def test_unfitted_preprocessor_raises() -> None:
    with pytest.raises(NotFittedError):
        Ai4iPreprocessor().transform(ai4i_rows(5))


# --- C-MAPSS RUL -------------------------------------------------------------------


def test_run_to_failure_rul_counts_down_to_zero_per_engine() -> None:
    frame = pd.DataFrame({UNIT: [1, 1, 1, 1, 2, 2], CYCLE: [1, 2, 3, 4, 1, 2]})

    assert cf.run_to_failure_rul(frame).tolist() == [3, 2, 1, 0, 1, 0]


def test_truncated_rul_adds_the_published_remaining_life() -> None:
    # Engine 1 is seen for 3 cycles and has 10 left; engine 2 for 2 cycles with 0 left.
    frame = pd.DataFrame({UNIT: [1, 1, 1, 2, 2], CYCLE: [1, 2, 3, 1, 2]})
    rul_at_end = pd.Series([10, 0], index=pd.Index([1, 2], name=UNIT))

    assert cf.truncated_rul(frame, rul_at_end).tolist() == [12, 11, 10, 1, 0]


def test_truncated_rul_aligns_by_engine_number_not_row_order() -> None:
    frame = pd.DataFrame({UNIT: [2, 2, 1], CYCLE: [1, 2, 1]})
    rul_at_end = pd.Series([50, 7], index=pd.Index([1, 2], name=UNIT))

    assert cf.truncated_rul(frame, rul_at_end).tolist() == [8, 7, 50]


def test_truncated_rul_rejects_mismatched_engines() -> None:
    frame = pd.DataFrame({UNIT: [1, 2], CYCLE: [1, 1]})

    with pytest.raises(ValueError, match="do not match"):
        cf.truncated_rul(frame, pd.Series([5], index=[1]))
    with pytest.raises(ValueError, match="do not match"):
        cf.truncated_rul(frame, pd.Series([5, 6], index=[1, 3]))


def test_rul_clipping_is_configurable() -> None:
    rul = pd.Series([300, 126, 125, 124, 0])

    assert cf.clip_rul(rul, 125).tolist() == [125.0, 125.0, 125.0, 124.0, 0.0]
    assert cf.clip_rul(rul, 50).tolist() == [50.0, 50.0, 50.0, 50.0, 0.0]
    assert cf.clip_rul(rul, None).tolist() == [300.0, 126.0, 125.0, 124.0, 0.0]
    assert cf.clip_rul(rul, 125).name == cf.RUL_TARGET
    with pytest.raises(ValueError, match="positive"):
        cf.clip_rul(rul, 0)


# --- C-MAPSS time-series features --------------------------------------------------


def test_rolling_features_match_a_manual_calculation() -> None:
    frame = pd.DataFrame(
        {
            UNIT: [1] * 4 + [2] * 2,
            CYCLE: [1, 2, 3, 4, 1, 2],
            "a": [1.0, 3.0, 5.0, 9.0, 100.0, 200.0],
        }
    )
    out = cf.rolling_features(frame, ["a"], [3])

    assert out["a_mean_3"].tolist() == pytest.approx([1.0, 2.0, 3.0, 17 / 3, 100.0, 150.0])
    assert out["a_std_3"].tolist() == pytest.approx(
        [0.0, 1.0, np.std([1, 3, 5]), np.std([3, 5, 9]), 0.0, 50.0]
    )
    assert out.index.equals(frame.index)


def test_trend_matches_least_squares_slope_on_every_row() -> None:
    frame = engines({1: 40, 2: 25})
    window = 8
    out = cf.trend_features(frame, ["a", "b"], window)

    for unit, block in frame.groupby(UNIT):
        for column in ("a", "b"):
            values = block[column].to_numpy()
            for i in range(len(values)):
                recent = values[max(0, i - window + 1) : i + 1]
                expected = (
                    np.polyfit(np.arange(len(recent)), recent, 1)[0] if len(recent) > 1 else 0.0
                )
                assert out.loc[block.index[i], f"{column}_slope_{window}"] == pytest.approx(
                    expected, abs=1e-9
                ), (unit, column, i)


def test_trend_of_a_straight_line_is_its_slope() -> None:
    frame = pd.DataFrame({UNIT: 1, CYCLE: np.arange(1, 31), "a": 2.5 * np.arange(1, 31) + 7})
    slope = cf.trend_features(frame, ["a"], 10)["a_slope_10"]

    assert slope.iloc[0] == 0.0
    assert slope.iloc[1:].to_numpy() == pytest.approx(2.5)


def test_time_series_features_are_causal() -> None:
    """Changing an engine's later cycles must not change features of earlier cycles."""
    frame = engines({1: 40})
    changed = frame.copy()
    changed.loc[changed[CYCLE] > 25, ["a", "b"]] += 1000.0

    def roll(f: pd.DataFrame) -> pd.DataFrame:
        return cf.rolling_features(f, ["a", "b"], [5, 20])

    def trend(f: pd.DataFrame) -> pd.DataFrame:
        return cf.trend_features(f, ["a", "b"], 20)

    for build in (roll, trend):
        before, after = build(frame), build(changed)
        early = frame[CYCLE] <= 25
        pd.testing.assert_frame_equal(before[early], after[early])
        assert not before[~early].equals(after[~early])


def test_time_series_features_do_not_cross_engines() -> None:
    """An engine's features are the same whether or not other engines are present."""
    both = engines({1: 30, 2: 30})
    alone = both[both[UNIT] == 2].reset_index(drop=True)

    def roll(f: pd.DataFrame) -> pd.DataFrame:
        return cf.rolling_features(f, ["a"], [5])

    def trend(f: pd.DataFrame) -> pd.DataFrame:
        return cf.trend_features(f, ["a"], 5)

    for build in (roll, trend):
        together = build(both)[both[UNIT] == 2].reset_index(drop=True)
        pd.testing.assert_frame_equal(together, build(alone))


@pytest.mark.parametrize("window", [0, 1])
def test_windows_shorter_than_two_cycles_are_rejected(window: int) -> None:
    frame = engines({1: 5})

    with pytest.raises(ValueError, match="at least 2"):
        cf.rolling_features(frame, ["a"], [window])
    with pytest.raises(ValueError, match="at least 2"):
        cf.trend_features(frame, ["a"], window)


def test_condition_indicators() -> None:
    out = cf.condition_indicators(pd.Series([0, 2, 1, 2]), 3)

    assert list(out.columns) == ["condition_0", "condition_1", "condition_2"]
    assert out.to_numpy().tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]]


# --- Sliding windows ---------------------------------------------------------------


def sequence_frame(lengths: dict[int, int]) -> pd.DataFrame:
    """Rows whose features encode (engine, cycle), so alignment is checkable by value."""
    parts = []
    for unit, length in lengths.items():
        t = np.arange(1, length + 1)
        parts.append(
            pd.DataFrame({UNIT: unit, CYCLE: t, "f1": unit * 1000 + t, "f2": -t, "rul": length - t})
        )
    return pd.concat(parts, ignore_index=True)


def test_window_shapes_and_counts() -> None:
    frame = sequence_frame({1: 10, 2: 7})
    windows = make_windows(frame, ["f1", "f2"], "rul", window=4)

    assert windows.x.shape == (7 + 4, 4, 2)  # (10 - 4 + 1) + (7 - 4 + 1) windows
    assert windows.x.dtype == np.float32
    assert windows.y.shape == windows.unit.shape == windows.cycle.shape == (11,)
    assert len(windows) == 11
    assert (windows.length == 4).all()


def test_each_window_holds_consecutive_cycles_of_one_engine_and_its_final_target() -> None:
    frame = sequence_frame({1: 10, 2: 7})
    windows = make_windows(frame, ["f1", "f2"], "rul", window=4)
    lifetimes = {1: 10, 2: 7}

    for i in range(len(windows)):
        unit, last = int(windows.unit[i]), int(windows.cycle[i])
        expected_cycles = np.arange(last - 3, last + 1)
        assert windows.x[i, :, 0].tolist() == (unit * 1000 + expected_cycles).tolist()
        assert windows.x[i, :, 1].tolist() == (-expected_cycles).tolist()
        assert windows.y[i] == lifetimes[unit] - last
    # First window of engine 2 starts at engine 2's first cycle, not engine 1's tail.
    first_of_two = int(np.flatnonzero(windows.unit == 2)[0])
    assert windows.x[first_of_two, 0, 0] == 2001
    assert windows.cycle[first_of_two] == 4


def test_last_mode_yields_one_window_per_engine_at_its_final_cycle() -> None:
    frame = sequence_frame({1: 10, 2: 7, 3: 4})
    windows = make_windows(frame, ["f1"], "rul", window=4, mode="last")

    assert windows.unit.tolist() == [1, 2, 3]
    assert windows.cycle.tolist() == [10, 7, 4]
    assert windows.y.tolist() == [0.0, 0.0, 0.0]
    assert windows.x[0, :, 0].tolist() == [1007, 1008, 1009, 1010]


def test_short_engines_are_left_padded_with_their_first_cycle() -> None:
    frame = sequence_frame({1: 10, 2: 2})
    windows = make_windows(frame, ["f1"], "rul", window=4, mode="last")

    assert windows.unit.tolist() == [1, 2]
    assert windows.length.tolist() == [4, 2]
    assert windows.x[1, :, 0].tolist() == [2001, 2001, 2001, 2002]
    assert windows.y[1] == 0.0
    # In "all" mode a short engine still contributes exactly its padded final window.
    everything = make_windows(frame, ["f1"], "rul", window=4)
    assert (everything.unit == 2).sum() == 1


def test_short_engines_can_be_skipped() -> None:
    frame = sequence_frame({1: 10, 2: 2})
    windows = make_windows(frame, ["f1"], "rul", window=4, pad_short=False)

    assert set(windows.unit.tolist()) == {1}
    empty = make_windows(sequence_frame({1: 2}), ["f1"], "rul", window=4, pad_short=False)
    assert empty.x.shape == (0, 4, 1)
    assert len(empty) == 0


def test_window_equal_to_engine_length_gives_exactly_one_window() -> None:
    windows = make_windows(sequence_frame({1: 4}), ["f1"], "rul", window=4)

    assert len(windows) == 1
    assert windows.length.tolist() == [4]


def test_window_of_one_cycle_reproduces_the_rows() -> None:
    frame = sequence_frame({1: 3, 2: 2})
    windows = make_windows(frame, ["f1"], "rul", window=1)

    assert windows.x[:, 0, 0].tolist() == frame["f1"].tolist()
    with pytest.raises(ValueError, match="at least 1"):
        make_windows(frame, ["f1"], "rul", window=0)
