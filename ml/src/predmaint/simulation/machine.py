"""A simulated CNC machine: correlated sensor channels driven by hidden physical state.

Everything this module produces is **synthetic**. It is a simplified,
physically motivated model for exercising the system end to end; it is not a
validated digital twin and its output must never be presented as measurements
from real equipment.

How it works
------------
Each machine carries a small hidden state (mechanical load, ambient and process
temperature, bearing damage, rotor imbalance, tool wear, hydraulic pressure
loss). An operating state decides where that hidden state is heading; the
sensors are computed *from* the hidden state. That is what makes the channels
correlated with each other and smooth in time:

* load raises torque and, through motor droop, lowers speed;
* process temperature follows air temperature and load with thermal lag;
* vibration scales with speed and load and grows with bearing damage;
* tool wear accumulates faster under load, and a worn tool needs more torque.

Noise is autocorrelated (Ornstein-Uhlenbeck), not independent per reading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

DATA_ORIGIN = "simulated"
"""Label attached to everything the simulator emits."""


class OperatingState(StrEnum):
    NORMAL = "normal"
    INCREASED_LOAD = "increased_load"
    EXCESSIVE_TEMPERATURE = "excessive_temperature"
    ABNORMAL_VIBRATION = "abnormal_vibration"
    BEARING_DEGRADATION = "bearing_degradation"
    TOOL_WEAR_PROGRESSION = "tool_wear_progression"
    FAILURE_DEVELOPMENT = "failure_development"
    MAINTENANCE_RECOVERY = "maintenance_recovery"


class MachineConfig(BaseModel):
    """Operating characteristics of one simulated machine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    machine_id: str = Field(min_length=1, max_length=64)
    """Unique identifier; used as the asset tag when streaming to the API."""
    product_type: Literal["L", "M", "H"] = "M"
    """Quality variant of the product being machined (low, medium, high)."""
    nominal_speed_rpm: float = Field(default=1500.0, gt=0)
    nominal_torque_nm: float = Field(default=40.0, gt=0)
    ambient_temperature_k: float = Field(default=299.5, gt=200, lt=400)
    process_offset_k: float = Field(default=10.0, gt=0)
    """Steady-state process temperature above ambient at nominal load."""
    nominal_vibration_mm_s: float = Field(default=1.8, gt=0)
    """Vibration velocity (RMS) of a healthy machine at nominal speed and load."""
    nominal_pressure_bar: float = Field(default=6.0, gt=0)
    """Hydraulic supply pressure of a healthy machine."""
    tool_wear_rate: float = Field(default=1.0, gt=0)
    """Minutes of tool wear accumulated per minute of cutting at nominal load."""
    tool_change_at_min: float | None = Field(default=200.0, gt=0)
    """Wear at which the tool is replaced during ordinary operation (None: never)."""
    initial_tool_wear_min: float = Field(default=0.0, ge=0)
    initial_operating_hours: float = Field(default=0.0, ge=0)
    step_seconds: float = Field(default=60.0, gt=0)
    """Machine time that passes between two consecutive readings."""
    noise_scale: float = Field(default=1.0, ge=0)
    """Multiplier on all random variation; 0 gives a deterministic machine."""
    seed: int = Field(default=0, ge=0)
    """Seed of this machine's random number generator."""


@dataclass(frozen=True)
class SimulatedReading:
    """One simulated observation: the sensor values and the hidden truth behind them."""

    machine_id: str
    step: int
    elapsed_seconds: float
    state: OperatingState
    sensors: dict[str, Any]
    """What a real machine's sensors would report. This is all a model may see."""
    truth: dict[str, float | bool | str]
    """Hidden simulator state, for verification and demonstration only.
    Never a model input: on real equipment it would not be observable."""

    def to_stream_message(
        self, *, scenario: str | None = None, seed: int | None = None
    ) -> dict[str, Any]:
        """The message this reading becomes on the ingestion WebSocket."""
        return {
            "type": "reading",
            "machine": self.machine_id,
            "seq": self.step,
            "source": DATA_ORIGIN,
            "snapshot": dict(self.sensors),
            "context": {
                "data_origin": DATA_ORIGIN,
                "simulator": {
                    "state": self.state.value,
                    "scenario": scenario,
                    "seed": seed,
                    "step": self.step,
                    "elapsed_seconds": self.elapsed_seconds,
                    "truth": dict(self.truth),
                },
            },
        }


class _Noise:
    """Ornstein-Uhlenbeck noise: zero-mean, stationary, correlated over ``memory`` steps."""

    def __init__(self, rng: np.random.Generator, sigma: float, memory: float) -> None:
        self._rng = rng
        self._sigma = sigma
        self._phi = math.exp(-1.0 / memory) if memory > 0 else 0.0
        # Start from the stationary distribution so there is no warm-up drift.
        self.value = float(rng.normal(0.0, sigma)) if sigma > 0 else 0.0

    def step(self) -> float:
        if self._sigma <= 0:
            return 0.0
        innovation = self._sigma * math.sqrt(1 - self._phi**2)
        self.value = self._phi * self.value + float(self._rng.normal(0.0, innovation))
        return self.value


def _approach(current: float, target: float, time_constant: float) -> float:
    """Move ``current`` towards ``target`` with first-order lag (in steps)."""
    return current + (target - current) * (1 - math.exp(-1.0 / time_constant))


@dataclass
class _Hidden:
    """The state a real machine has but does not report directly."""

    load: float = 1.0
    air_offset_k: float = 0.0
    """Enclosure heating above normal ambient (cooling or ventilation loss)."""
    process_temperature_k: float = 0.0
    bearing_damage: float = 0.0
    """0 healthy to 1 seized."""
    imbalance_mm_s: float = 0.0
    """Extra vibration from imbalance or looseness."""
    pressure_loss_bar: float = 0.0
    tool_wear_min: float = 0.0
    operating_hours: float = 0.0
    phase_start: dict[str, float] = field(default_factory=dict)
    """Values captured when the current phase began; ramps start from them."""


class MachineSimulator:
    """Step-by-step generator of readings for one machine.

    The caller chooses the operating state for every step (normally through a
    :class:`~predmaint.simulation.scenarios.ScenarioRunner`), together with how
    far that state has progressed and how severe it is. The same configuration
    and the same sequence of calls always produce the same readings.
    """

    def __init__(self, config: MachineConfig) -> None:
        self.config = config
        self._rng = np.random.default_rng(config.seed)
        scale = config.noise_scale
        self._hidden = _Hidden(
            process_temperature_k=config.ambient_temperature_k + config.process_offset_k,
            tool_wear_min=config.initial_tool_wear_min,
            operating_hours=config.initial_operating_hours,
        )
        rng = self._rng
        # (sigma, memory in steps): slow drifts have long memory, sensor noise short.
        self._load_noise = _Noise(rng, 0.07 * scale, 12)  # job-to-job variation in cutting load
        self._ambient_noise = _Noise(rng, 0.45 * scale, 90)  # shop-floor temperature drift
        self._process_noise = _Noise(rng, 0.18 * scale, 6)
        self._speed_noise = _Noise(rng, 14.0 * scale, 3)
        self._torque_noise = _Noise(rng, 0.9 * scale, 2)
        self._vibration_noise = _Noise(rng, 0.055 * scale, 4)  # multiplicative (log scale)
        self._pressure_noise = _Noise(rng, 0.045 * scale, 5)
        self._step = 0
        self._state: OperatingState | None = None

    @property
    def step_count(self) -> int:
        return self._step

    def _enter(self, state: OperatingState) -> None:
        """Called once when the operating state changes."""
        hidden = self._hidden
        if state is OperatingState.MAINTENANCE_RECOVERY:
            # Maintenance replaces the bearing and the tool, rebalances the
            # rotor and restores cooling and hydraulics. Temperatures are not
            # reset: they relax back through thermal lag over the next steps.
            hidden.bearing_damage = 0.0
            hidden.imbalance_mm_s = 0.0
            hidden.pressure_loss_bar = 0.0
            hidden.tool_wear_min = 0.0
        hidden.phase_start = {
            "bearing_damage": hidden.bearing_damage,
            "pressure_loss_bar": hidden.pressure_loss_bar,
        }
        self._state = state

    def step(
        self, state: OperatingState, *, progress: float = 0.0, intensity: float = 1.0
    ) -> SimulatedReading:
        """Advance the machine by one step and return its reading.

        Args:
            state: Operating state during this step.
            progress: How far through the current phase the machine is, 0 to 1.
                Gradual states (bearing degradation, failure development) use
                it to set how far the fault has developed.
            intensity: Severity multiplier of the state (1 is the default severity).
        """
        if state is not self._state:
            self._enter(state)
        config, hidden = self.config, self._hidden
        progress = min(max(progress, 0.0), 1.0)
        minutes = config.step_seconds / 60.0
        state_is = state.__eq__

        # --- where the hidden state is heading -------------------------------------
        load_target = 1.0
        air_target = 0.0
        imbalance_target = 0.0
        wear_factor = 1.0
        if state_is(OperatingState.INCREASED_LOAD):
            load_target = 1.0 + 0.42 * intensity
        elif state_is(OperatingState.EXCESSIVE_TEMPERATURE):
            # Loss of cooling or ventilation: the enclosure heats up, the
            # process sheds heat less well, and the drive is derated slightly.
            air_target = 4.2 * intensity
            load_target = 1.0 + 0.22 * intensity
        elif state_is(OperatingState.ABNORMAL_VIBRATION):
            imbalance_target = 3.4 * intensity
        elif state_is(OperatingState.BEARING_DEGRADATION):
            start = hidden.phase_start["bearing_damage"]
            target = min(1.0, max(start, 0.72 * intensity))
            # Slow at first, then accelerating: the usual shape of bearing wear.
            hidden.bearing_damage = start + (target - start) * progress**2
        elif state_is(OperatingState.TOOL_WEAR_PROGRESSION):
            wear_factor = 2.2 * intensity
            load_target = 1.0 + 0.12 * intensity * progress
        elif state_is(OperatingState.FAILURE_DEVELOPMENT):
            start = hidden.phase_start["bearing_damage"]
            hidden.bearing_damage = start + (1.0 - start) * progress * min(intensity, 1.0)
            load_target = 1.0 + 0.5 * intensity * progress
            air_target = 2.5 * intensity * progress
            wear_factor = 1.6
            loss_start = hidden.phase_start["pressure_loss_bar"]
            hidden.pressure_loss_bar = loss_start + (1.6 * intensity - loss_start) * progress
        elif state_is(OperatingState.MAINTENANCE_RECOVERY):
            load_target = 0.82 + 0.18 * progress  # light duty while running in

        # Friction from a damaged bearing adds load on the drive.
        load_target += 0.06 * hidden.bearing_damage
        hidden.load = _approach(hidden.load, load_target, 3.0)
        load = max(0.3, hidden.load + self._load_noise.step())
        hidden.air_offset_k = _approach(hidden.air_offset_k, air_target, 18.0)
        hidden.imbalance_mm_s = _approach(hidden.imbalance_mm_s, imbalance_target, 4.0)

        # --- sensors, computed from the hidden state --------------------------------
        air = config.ambient_temperature_k + self._ambient_noise.step() + hidden.air_offset_k
        # The process is temperature-controlled: it follows ambient only partly,
        # so a hot enclosure shrinks the margin between the two.
        process_target = (
            config.ambient_temperature_k
            + config.process_offset_k
            + 0.45 * (air - config.ambient_temperature_k)
            + 1.3 * (load - 1.0)
            + 0.8 * hidden.bearing_damage
        )
        hidden.process_temperature_k = _approach(hidden.process_temperature_k, process_target, 8.0)
        process = hidden.process_temperature_k + self._process_noise.step()

        # Motor droop: more load, less speed.
        speed = max(200.0, config.nominal_speed_rpm * load**-0.5 + self._speed_noise.step())
        dull_tool = 1.0 + 0.28 * max(0.0, (hidden.tool_wear_min - 150.0) / 100.0)
        torque = max(0.5, config.nominal_torque_nm * load * dull_tool + self._torque_noise.step())

        vibration = (
            config.nominal_vibration_mm_s
            * (speed / config.nominal_speed_rpm)
            * (1.0 + 0.25 * (load - 1.0))
            * (1.0 + 4.5 * hidden.bearing_damage**1.5)
            + hidden.imbalance_mm_s
        ) * math.exp(self._vibration_noise.step())
        pressure = max(
            0.0,
            config.nominal_pressure_bar
            - 0.35 * (load - 1.0)
            - 0.09 * hidden.air_offset_k
            - hidden.pressure_loss_bar
            + self._pressure_noise.step(),
        )

        # --- accumulation -----------------------------------------------------------
        hidden.tool_wear_min += minutes * config.tool_wear_rate * load**1.5 * wear_factor
        tool_changed = False
        # Tools are changed on schedule unless the scenario is about a tool that is
        # left in too long, or the machine is already running towards failure.
        routine = state not in (
            OperatingState.TOOL_WEAR_PROGRESSION,
            OperatingState.FAILURE_DEVELOPMENT,
        )
        if (
            routine
            and config.tool_change_at_min
            and hidden.tool_wear_min >= config.tool_change_at_min
        ):
            hidden.tool_wear_min = 0.0  # scheduled tool change
            tool_changed = True
        hidden.operating_hours += config.step_seconds / 3600.0

        self._step += 1
        return SimulatedReading(
            machine_id=config.machine_id,
            step=self._step,
            elapsed_seconds=self._step * config.step_seconds,
            state=state,
            sensors={
                "type": config.product_type,
                "air_temperature_k": round(air, 2),
                "process_temperature_k": round(process, 2),
                "rotational_speed_rpm": round(speed, 1),
                "torque_nm": round(torque, 2),
                "tool_wear_min": round(hidden.tool_wear_min, 1),
                "vibration_mm_s": round(max(0.05, vibration), 3),
                "pressure_bar": round(pressure, 3),
                "operating_hours": round(hidden.operating_hours, 4),
            },
            truth={
                "state": state.value,
                "phase_progress": round(progress, 4),
                "load": round(load, 4),
                "bearing_damage": round(hidden.bearing_damage, 4),
                "imbalance_mm_s": round(hidden.imbalance_mm_s, 4),
                "enclosure_heating_k": round(hidden.air_offset_k, 3),
                "pressure_loss_bar": round(hidden.pressure_loss_bar, 3),
                "tool_changed": tool_changed,
            },
        )
