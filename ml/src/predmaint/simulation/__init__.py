"""Synthetic industrial sensor data: machine simulator, scenarios, dataset replay.

Everything produced here is simulated (or, for engines, replayed from a
simulated dataset) and is labelled as such. It exists to exercise the system
end to end, not to stand in for measurements from real equipment.
"""

from predmaint.simulation.machine import (
    DATA_ORIGIN,
    MachineConfig,
    MachineSimulator,
    OperatingState,
    SimulatedReading,
)
from predmaint.simulation.replay import EngineReplay
from predmaint.simulation.scenarios import (
    SCENARIOS,
    Phase,
    Scenario,
    ScenarioRunner,
    build_fleet,
    get_scenario,
    machine_seeds,
)

__all__ = [
    "DATA_ORIGIN",
    "SCENARIOS",
    "EngineReplay",
    "MachineConfig",
    "MachineSimulator",
    "OperatingState",
    "Phase",
    "Scenario",
    "ScenarioRunner",
    "SimulatedReading",
    "build_fleet",
    "get_scenario",
    "machine_seeds",
]
