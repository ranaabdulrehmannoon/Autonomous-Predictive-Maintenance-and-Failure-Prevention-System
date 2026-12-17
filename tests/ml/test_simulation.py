"""Tests for the synthetic machine simulator, scenarios, fleets, and C-MAPSS replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from predmaint.simulation import (
    DATA_ORIGIN,
    SCENARIOS,
    MachineConfig,
    MachineSimulator,
    OperatingState,
    Phase,
    Scenario,
    ScenarioRunner,
    build_fleet,
    get_scenario,
    machine_seeds,
)

S = OperatingState
SENSOR_KEYS = {
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "vibration_mm_s",
    "pressure_bar",
    "operating_hours",
}

# Plausible physical envelopes of the simulated CNC machine. Every reading of
# every scenario, for several seeds, must stay inside them.
ENVELOPE = {
    "air_temperature_k": (290.0, 315.0),
    "process_temperature_k": (300.0, 325.0),
    "rotational_speed_rpm": (900.0, 2200.0),
    "torque_nm": (10.0, 90.0),
    "tool_wear_min": (0.0, 400.0),
    "vibration_mm_s": (0.05, 20.0),
    "pressure_bar": (2.5, 7.0),
}


def _hold(
    state: OperatingState, steps: int, *, seed: int = 1, **config: object
) -> list[dict[str, Any]]:
    """Readings of a machine held in one state (after 40 normal warm-up steps)."""
    machine = MachineSimulator(MachineConfig(machine_id="T-1", seed=seed, **config))  # type: ignore[arg-type]
    for _ in range(40):
        machine.step(S.NORMAL)
    return [
        {**r.sensors, **r.truth}
        for r in (machine.step(state, progress=(i + 1) / steps) for i in range(steps))
    ]


def _mean(rows: list[dict[str, Any]], key: str, last: int | None = None) -> float:
    values = [float(r[key]) for r in rows]
    return float(np.mean(values[-last:] if last else values))


# --- configuration and labelling ---------------------------------------------------


def test_every_reading_is_labelled_simulated_and_keeps_truth_out_of_sensors() -> None:
    runner = ScenarioRunner(MachineConfig(machine_id="CNC-9", seed=4), get_scenario("normal"))
    reading = runner.next()
    message = runner.stream_message(reading)

    assert DATA_ORIGIN == "simulated"
    assert message["source"] == "simulated"
    assert message["context"]["data_origin"] == "simulated"
    assert message["context"]["simulator"]["scenario"] == "normal"
    assert message["context"]["simulator"]["seed"] == 4
    assert message["machine"] == "CNC-9" and message["seq"] == 1
    assert set(message["snapshot"]) == SENSOR_KEYS
    # Hidden state is metadata only: none of it leaks into the sensor snapshot.
    assert not set(reading.truth) & set(reading.sensors)
    json.dumps(message)  # serialisable as a WebSocket text frame


def test_machine_config_validates_operating_characteristics() -> None:
    with pytest.raises(ValueError):
        MachineConfig(machine_id="", seed=0)
    with pytest.raises(ValueError):
        MachineConfig(machine_id="X", nominal_speed_rpm=-5)
    with pytest.raises(ValueError):
        MachineConfig(machine_id="X", product_type="Z")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MachineConfig(machine_id="X", unknown_field=1)  # type: ignore[call-arg]


# --- ranges and temporal behaviour ----------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_all_scenarios_stay_within_physical_envelopes(seed: int) -> None:
    for scenario in SCENARIOS.values():
        runner = ScenarioRunner(MachineConfig(machine_id="R", seed=seed), scenario)
        previous_hours = -1.0
        for reading in runner.run():
            for channel, (low, high) in ENVELOPE.items():
                value = float(reading.sensors[channel])
                assert low <= value <= high, (scenario.name, reading.step, channel, value)
                assert np.isfinite(value)
            hours = float(reading.sensors["operating_hours"])
            assert hours > previous_hours  # operating hours only move forward
            previous_hours = hours


def test_readings_are_autocorrelated_not_independent_noise() -> None:
    rows = _hold(S.NORMAL, 400)
    for channel, minimum in (
        ("air_temperature_k", 0.9),
        ("process_temperature_k", 0.8),
        ("torque_nm", 0.6),
        ("vibration_mm_s", 0.5),
    ):
        x = np.array([float(r[channel]) for r in rows])
        lag1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
        assert lag1 > minimum, (channel, lag1)


def test_channels_are_physically_correlated_through_load() -> None:
    rows = _hold(S.NORMAL, 400)
    load = np.array([r["load"] for r in rows], dtype=float)
    torque = np.array([r["torque_nm"] for r in rows], dtype=float)
    speed = np.array([r["rotational_speed_rpm"] for r in rows], dtype=float)
    assert np.corrcoef(load, torque)[0, 1] > 0.7  # more load, more torque
    assert np.corrcoef(load, speed)[0, 1] < -0.7  # motor droop: more load, less speed


def test_zero_noise_machine_is_deterministic_and_steady() -> None:
    rows = _hold(S.NORMAL, 50, noise_scale=0.0, tool_change_at_min=None)
    speeds = {r["rotational_speed_rpm"] for r in rows}
    assert speeds == {1500.0}
    wear = [r["tool_wear_min"] for r in rows]
    assert wear == sorted(wear) and wear[-1] > wear[0]  # tool wear only accumulates


# --- every operating state -----------------------------------------------------------


def test_normal_operation_sits_at_the_nominal_operating_point() -> None:
    rows = _hold(S.NORMAL, 300)
    assert abs(_mean(rows, "rotational_speed_rpm") - 1500) < 40
    assert abs(_mean(rows, "torque_nm") - 40) < 3
    assert _mean(rows, "vibration_mm_s") < 2.5
    assert _mean(rows, "pressure_bar") > 5.8


def test_increased_load_raises_torque_and_lowers_speed() -> None:
    normal, loaded = _hold(S.NORMAL, 100), _hold(S.INCREASED_LOAD, 100)
    assert _mean(loaded, "torque_nm", 60) > _mean(normal, "torque_nm") + 10
    assert _mean(loaded, "rotational_speed_rpm", 60) < _mean(normal, "rotational_speed_rpm") - 150


def test_excessive_temperature_heats_air_and_narrows_the_dissipation_margin() -> None:
    normal, hot = _hold(S.EXCESSIVE_TEMPERATURE, 1), _hold(S.EXCESSIVE_TEMPERATURE, 150)
    assert _mean(hot, "air_temperature_k", 40) > _mean(normal, "air_temperature_k") + 3
    margin_normal = _mean(normal, "process_temperature_k") - _mean(normal, "air_temperature_k")
    margin_hot = _mean(hot, "process_temperature_k", 40) - _mean(hot, "air_temperature_k", 40)
    assert margin_hot < margin_normal - 1.5  # the AI4I heat-dissipation failure mechanism


def test_abnormal_vibration_raises_vibration_only() -> None:
    normal, shaking = _hold(S.NORMAL, 100), _hold(S.ABNORMAL_VIBRATION, 100)
    assert _mean(shaking, "vibration_mm_s", 50) > 2 * _mean(normal, "vibration_mm_s")
    assert abs(_mean(shaking, "torque_nm") - _mean(normal, "torque_nm")) < 3


def test_bearing_degradation_is_gradual_and_accelerating() -> None:
    rows = _hold(S.BEARING_DEGRADATION, 300)
    damage = [r["bearing_damage"] for r in rows]
    assert damage == sorted(damage)  # monotone: bearings do not heal themselves
    first, middle, last = (_mean(rows[i : i + 50], "vibration_mm_s") for i in (0, 125, 250))
    assert first < middle < last
    assert (last - middle) > (middle - first)  # accelerating wear


def test_tool_wear_progression_accelerates_wear_and_skips_routine_tool_change() -> None:
    normal = _hold(S.NORMAL, 100, initial_tool_wear_min=0.0, tool_change_at_min=1000.0)
    worn = _hold(S.TOOL_WEAR_PROGRESSION, 100, initial_tool_wear_min=0.0, tool_change_at_min=150.0)
    normal_rate = normal[-1]["tool_wear_min"] - normal[0]["tool_wear_min"]
    worn_rate = worn[-1]["tool_wear_min"] - worn[0]["tool_wear_min"]
    assert worn_rate > 1.8 * normal_rate
    assert worn[-1]["tool_wear_min"] > 150.0  # change overdue: the tool stays in
    assert not any(r["tool_changed"] for r in worn)


def test_failure_development_degrades_several_channels_together() -> None:
    rows = _hold(S.FAILURE_DEVELOPMENT, 60)
    assert rows[-1]["bearing_damage"] > 0.9
    assert _mean(rows, "vibration_mm_s", 10) > 7.1  # past the default alarm limit
    assert _mean(rows, "pressure_bar", 10) < 4.6
    assert _mean(rows, "torque_nm", 10) > _mean(rows[:5], "torque_nm")


def test_maintenance_recovery_restores_a_degraded_machine() -> None:
    machine = MachineSimulator(MachineConfig(machine_id="M", seed=7))
    for i in range(200):
        machine.step(S.BEARING_DEGRADATION, progress=(i + 1) / 200)
    for i in range(60):
        degraded = machine.step(S.FAILURE_DEVELOPMENT, progress=(i + 1) / 60)
    assert float(degraded.truth["bearing_damage"]) > 0.9

    first = machine.step(S.MAINTENANCE_RECOVERY, progress=0.05)
    assert first.truth["bearing_damage"] == 0.0
    assert first.sensors["tool_wear_min"] < 2.0  # new tool (reset to 0 + one step of cutting)
    recovered = [machine.step(S.MAINTENANCE_RECOVERY, progress=(i + 2) / 30) for i in range(29)]
    recovered += [machine.step(S.NORMAL) for _ in range(30)]
    vib = float(np.mean([r.sensors["vibration_mm_s"] for r in recovered[-30:]]))
    pressure = float(np.mean([r.sensors["pressure_bar"] for r in recovered[-30:]]))
    assert vib < 2.5 and pressure > 5.7
    assert vib < degraded.sensors["vibration_mm_s"] / 3


def test_routine_tool_change_happens_during_normal_operation() -> None:
    rows = _hold(S.NORMAL, 300, initial_tool_wear_min=180.0, tool_change_at_min=200.0)
    assert any(r["tool_changed"] for r in rows)
    assert max(r["tool_wear_min"] for r in rows) < 205.0


# --- scenarios and reproducibility -----------------------------------------------------


def test_scenarios_cover_every_operating_state() -> None:
    covered = {phase.state for s in SCENARIOS.values() for phase in s.phases}
    assert covered == set(OperatingState)
    for name in ("bearing_degradation", "thermal_overload", "torque_overload", "tool_wear"):
        assert name in SCENARIOS
    with pytest.raises(ValueError, match="Unknown scenario"):
        get_scenario("does-not-exist")


def test_scenario_phase_lookup_scaling_and_tail() -> None:
    scenario = Scenario(
        name="t",
        description="t",
        phases=(Phase(state=S.NORMAL, steps=4), Phase(state=S.INCREASED_LOAD, steps=2)),
    )
    assert scenario.total_steps == 6
    assert scenario.phase_at(0) == (scenario.phases[0], 0.25)
    assert scenario.phase_at(5) == (scenario.phases[1], 1.0)
    assert scenario.phase_at(99)[0].state is S.NORMAL  # normal after the script ends
    half = scenario.scaled(0.5)
    assert [p.steps for p in half.phases] == [2, 1]
    with pytest.raises(ValueError):
        scenario.scaled(0)


def test_same_seed_reproduces_identical_streams_and_different_seeds_differ() -> None:
    def stream(seed: int) -> list[dict[str, Any]]:
        runner = ScenarioRunner(
            MachineConfig(machine_id="R", seed=seed), get_scenario("full_lifecycle")
        )
        return [r.sensors for r in runner.run()]

    assert stream(11) == stream(11)
    assert stream(11) != stream(12)


def test_fleet_has_unique_ids_varied_characteristics_and_independent_seeds() -> None:
    fleet = build_fleet(6, ["normal", "bearing_degradation"], base_seed=5)
    ids = [r.config.machine_id for r in fleet]
    assert ids == [f"SIM-CNC-{i:03d}" for i in range(1, 7)]
    assert len({r.config.seed for r in fleet}) == 6
    assert len({r.config.nominal_speed_rpm for r in fleet}) == 6
    assert [r.scenario.name for r in fleet[:3]] == ["normal", "bearing_degradation", "normal"]

    # Adding machines does not change the existing ones (SeedSequence spawning).
    assert machine_seeds(5, 3) == machine_seeds(5, 6)[:3]
    again = build_fleet(6, ["normal", "bearing_degradation"], base_seed=5)
    for a, b in zip(fleet, again, strict=True):
        assert [x.sensors for x in a.run(20)] == [y.sensors for y in b.run(20)]


def test_fleet_machines_run_simultaneously_without_interference() -> None:
    fleet = build_fleet(3, ["normal"], base_seed=9)
    interleaved: dict[str, list[dict[str, Any]]] = {r.config.machine_id: [] for r in fleet}
    for _ in range(30):
        for runner in fleet:
            interleaved[runner.config.machine_id].append(runner.next().sensors)
    alone = build_fleet(3, ["normal"], base_seed=9)
    for runner in alone:
        assert [r.sensors for r in runner.run(30)] == interleaved[runner.config.machine_id]


def test_fleet_validation() -> None:
    with pytest.raises(ValueError):
        build_fleet(0, ["normal"])
    with pytest.raises(ValueError):
        build_fleet(2, [])
    scaled = build_fleet(1, ["normal"], scale=0.1)
    assert scaled[0].scenario.total_steps == 40


# --- C-MAPSS replay ----------------------------------------------------------------


def test_engine_replay_streams_recorded_cycles_with_provenance(repo_root: Path) -> None:
    from predmaint.config import load_settings
    from predmaint.data.loaders import DataLoadError
    from predmaint.simulation import EngineReplay

    raw_dir = load_settings(repo_root).raw_dir
    try:
        replay = EngineReplay(raw_dir, "ENG-1", subset="FD001", unit=1)
    except DataLoadError:
        pytest.skip("C-MAPSS data is not downloaded")
    assert replay.total_cycles == 192  # FD001 training engine 1 fails at cycle 192
    messages = list(replay.run(5))
    assert [m["seq"] for m in messages] == [1, 2, 3, 4, 5]
    first = messages[0]
    assert first["source"] == "dataset_replay"
    assert first["context"]["replay"]["true_rul"] == 191
    assert len(first["cycle"]["sensors"]) == 21
    assert len(list(replay.run())) == 187  # the rest of the engine
    with pytest.raises(StopIteration):
        replay.next()
    with pytest.raises(ValueError, match="has no engine"):
        EngineReplay(raw_dir, "ENG-X", subset="FD001", unit=10_000)
