"""Scenarios: scripted sequences of operating states, and fleets of machines.

A scenario is a list of phases ("run normally for 60 steps, then degrade the
bearing over 300 steps, then maintain"). Scenarios are plain data, so new ones
can be defined in code or loaded from JSON without touching the simulator.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from predmaint.simulation.machine import (
    MachineConfig,
    MachineSimulator,
    OperatingState,
    SimulatedReading,
)

S = OperatingState


class Phase(BaseModel):
    """One operating state held for a number of steps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: OperatingState
    steps: int = Field(ge=1)
    intensity: float = Field(default=1.0, gt=0, le=3)
    """Severity of the state; 1 is the default severity."""


class Scenario(BaseModel):
    """A named sequence of phases. After the last phase the machine runs normally."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    phases: tuple[Phase, ...] = Field(min_length=1)

    @property
    def total_steps(self) -> int:
        return sum(phase.steps for phase in self.phases)

    def scaled(self, factor: float) -> Scenario:
        """The same scenario with every phase ``factor`` times as long (at least 1 step)."""
        if factor <= 0:
            raise ValueError("scale factor must be positive")
        phases = tuple(
            phase.model_copy(update={"steps": max(1, round(phase.steps * factor))})
            for phase in self.phases
        )
        return self.model_copy(update={"phases": phases})

    def phase_at(self, step: int) -> tuple[Phase, float]:
        """Phase active at 0-based ``step`` and progress through it (0 to 1).

        Beyond the scripted phases the machine is in normal operation.
        """
        start = 0
        for phase in self.phases:
            if step < start + phase.steps:
                done = step - start + 1
                return phase, done / phase.steps
            start += phase.steps
        return Phase(state=S.NORMAL, steps=1), 0.0


def _scenario(
    name: str,
    description: str,
    *phases: tuple[OperatingState, int] | tuple[OperatingState, int, float],
) -> Scenario:
    return Scenario(
        name=name,
        description=description,
        phases=tuple(
            Phase(state=p[0], steps=p[1], intensity=p[2] if len(p) > 2 else 1.0) for p in phases
        ),
    )


SCENARIOS: dict[str, Scenario] = {
    scenario.name: scenario
    for scenario in (
        _scenario("normal", "Healthy operation with routine tool changes.", (S.NORMAL, 400)),
        _scenario(
            "increased_load",
            "A period of heavier cutting, then back to normal.",
            (S.NORMAL, 60),
            (S.INCREASED_LOAD, 120),
            (S.NORMAL, 60),
        ),
        _scenario(
            "torque_overload",
            "Excessive mechanical torque that develops into a failure, then maintenance.",
            (S.NORMAL, 60),
            (S.INCREASED_LOAD, 120, 1.5),
            (S.FAILURE_DEVELOPMENT, 50),
            (S.MAINTENANCE_RECOVERY, 30),
            (S.NORMAL, 60),
        ),
        _scenario(
            "thermal_overload",
            "Loss of cooling: the enclosure heats up and heat dissipation margin shrinks.",
            (S.NORMAL, 60),
            (S.EXCESSIVE_TEMPERATURE, 180, 1.2),
            (S.MAINTENANCE_RECOVERY, 40),
            (S.NORMAL, 60),
        ),
        _scenario(
            "abnormal_vibration",
            "Sudden imbalance or looseness, corrected by maintenance.",
            (S.NORMAL, 60),
            (S.ABNORMAL_VIBRATION, 120),
            (S.MAINTENANCE_RECOVERY, 20),
            (S.NORMAL, 60),
        ),
        _scenario(
            "bearing_degradation",
            "Gradual bearing deterioration ending in failure development, then maintenance.",
            (S.NORMAL, 60),
            (S.BEARING_DEGRADATION, 300),
            (S.FAILURE_DEVELOPMENT, 60),
            (S.MAINTENANCE_RECOVERY, 30),
            (S.NORMAL, 60),
        ),
        _scenario(
            "tool_wear",
            "Accelerated tool wear with the tool change overdue, then a new tool.",
            (S.NORMAL, 40),
            (S.TOOL_WEAR_PROGRESSION, 90),
            (S.MAINTENANCE_RECOVERY, 20),
            (S.NORMAL, 60),
        ),
        _scenario(
            "full_lifecycle",
            "Every operating state in turn, with maintenance after each fault.",
            (S.NORMAL, 50),
            (S.INCREASED_LOAD, 60),
            (S.NORMAL, 30),
            (S.EXCESSIVE_TEMPERATURE, 120, 1.2),
            (S.MAINTENANCE_RECOVERY, 30),
            (S.ABNORMAL_VIBRATION, 60),
            (S.MAINTENANCE_RECOVERY, 20),
            (S.TOOL_WEAR_PROGRESSION, 90),
            (S.MAINTENANCE_RECOVERY, 20),
            (S.BEARING_DEGRADATION, 200),
            (S.FAILURE_DEVELOPMENT, 50),
            (S.MAINTENANCE_RECOVERY, 30),
            (S.NORMAL, 60),
        ),
    )
}


def get_scenario(name: str) -> Scenario:
    try:
        return SCENARIOS[name]
    except KeyError:
        known = ", ".join(sorted(SCENARIOS))
        raise ValueError(f"Unknown scenario {name!r}. Known scenarios: {known}") from None


class ScenarioRunner:
    """Drives one machine through one scenario."""

    def __init__(self, config: MachineConfig, scenario: Scenario) -> None:
        self.config = config
        self.scenario = scenario
        self._machine = MachineSimulator(config)

    @property
    def step_count(self) -> int:
        return self._machine.step_count

    def next(self) -> SimulatedReading:
        phase, progress = self.scenario.phase_at(self._machine.step_count)
        return self._machine.step(phase.state, progress=progress, intensity=phase.intensity)

    def run(self, steps: int | None = None) -> Iterator[SimulatedReading]:
        """Yield readings: the whole scenario by default, or exactly ``steps``."""
        for _ in range(self.scenario.total_steps if steps is None else steps):
            yield self.next()

    def stream_message(self, reading: SimulatedReading) -> dict[str, Any]:
        return reading.to_stream_message(scenario=self.scenario.name, seed=self.config.seed)


def machine_seeds(base_seed: int, count: int) -> list[int]:
    """Independent, reproducible seeds for ``count`` machines.

    Derived with NumPy's ``SeedSequence`` so the machines' random streams are
    statistically independent, and adding a machine does not change the others.
    """
    children = np.random.SeedSequence(base_seed).spawn(count)
    return [int(child.generate_state(1)[0]) for child in children]


def build_fleet(
    count: int,
    scenario_names: Sequence[str],
    *,
    base_seed: int = 0,
    id_prefix: str = "SIM-CNC",
    scale: float = 1.0,
    step_seconds: float = 60.0,
    **overrides: Any,
) -> list[ScenarioRunner]:
    """Create ``count`` machines with unique ids and slightly different characteristics.

    Scenarios are assigned in rotation. Each machine's nominal operating point
    is varied a little around the defaults (drawn from its own seed), as
    individual machines of one model differ in practice.
    """
    if count < 1:
        raise ValueError("a fleet needs at least one machine")
    if not scenario_names:
        raise ValueError("at least one scenario is required")
    runners = []
    for index, seed in enumerate(machine_seeds(base_seed, count)):
        rng = np.random.default_rng(seed)
        characteristics: dict[str, Any] = {
            "product_type": str(rng.choice(["L", "M", "H"], p=[0.5, 0.3, 0.2])),
            "nominal_speed_rpm": round(float(rng.normal(1500, 25)), 1),
            "nominal_torque_nm": round(float(rng.normal(40, 1.5)), 2),
            "ambient_temperature_k": round(float(rng.normal(299.5, 0.6)), 2),
            "nominal_vibration_mm_s": round(float(rng.normal(1.8, 0.12)), 3),
            "nominal_pressure_bar": round(float(rng.normal(6.0, 0.08)), 3),
            "initial_tool_wear_min": round(float(rng.uniform(0, 120)), 1),
            "initial_operating_hours": round(float(rng.uniform(200, 6000)), 1),
        }
        characteristics.update(overrides)
        config = MachineConfig(
            machine_id=f"{id_prefix}-{index + 1:03d}",
            seed=seed,
            step_seconds=step_seconds,
            **characteristics,
        )
        scenario = get_scenario(scenario_names[index % len(scenario_names)])
        runners.append(ScenarioRunner(config, scenario.scaled(scale) if scale != 1.0 else scenario))
    return runners
