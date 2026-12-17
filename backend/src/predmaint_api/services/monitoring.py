"""Cheap per-reading monitoring: sensor limits, change detection, inference policy.

Running the models (with their explanations) on every reading would cost
roughly a hundred milliseconds each and add nothing while a machine is steady.
This module holds the inexpensive logic that runs on every reading and decides
when the expensive inference is worth running.

It also monitors channels that no trained model uses. Vibration and pressure
are not inputs to the AI4I models, so bearing wear or a pressure loss would be
invisible to them; fixed limits are the honest way to watch those channels.
The limits are rule-based thresholds, clearly separate from model predictions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from predmaint_api.db.enums import LimitLevel

BASELINE_CHANNELS = (
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
)
"""Model inputs watched for sudden changes. Tool wear is left out: it grows
steadily by design and resets at every tool change."""

_BASELINE_ALPHA = 0.05  # weight of a new reading in the running mean and variance
_BASELINE_WARMUP = 20  # readings needed before a deviation is trusted
_MIN_SIGMA = {  # floors, so a very quiet channel does not trigger on tiny wiggles
    "air_temperature_k": 0.3,
    "process_temperature_k": 0.3,
    "rotational_speed_rpm": 15.0,
    "torque_nm": 1.0,
}


class ChannelLimit(BaseModel):
    """Warning and alarm thresholds for one sensor channel."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    channel: str
    direction: Literal["high", "low"] = "high"
    """``high``: larger values are worse. ``low``: smaller values are worse."""
    warning: float
    alarm: float
    debounce: int = Field(default=3, ge=1, le=100)
    """Consecutive readings beyond a threshold before the level changes.
    Stops a single noisy reading from raising or clearing an alert."""
    hysteresis: float = Field(default=0.05, ge=0, lt=0.5)
    """Fraction of the threshold a value must retreat past before the level
    drops, so a value hovering at the threshold does not flap."""

    @model_validator(mode="after")
    def _ordered(self) -> ChannelLimit:
        ordered = (
            self.alarm > self.warning if self.direction == "high" else self.alarm < self.warning
        )
        if not ordered:
            raise ValueError(
                f"{self.channel}: alarm must be beyond warning in the '{self.direction}' direction"
            )
        return self

    def _beyond(self, value: float, threshold: float, *, relaxed: bool) -> bool:
        """Is ``value`` at or past ``threshold``? ``relaxed`` applies the hysteresis band."""
        margin = abs(threshold) * self.hysteresis if relaxed else 0.0
        if self.direction == "high":
            return value >= threshold - margin
        return value <= threshold + margin

    def level_for(self, value: float, current: LimitLevel) -> LimitLevel:
        """The level ``value`` indicates, given the level currently held.

        Rising to a level needs the value at the threshold; staying at a level
        only needs it within the hysteresis band.
        """
        if self._beyond(value, self.alarm, relaxed=current is LimitLevel.ALARM):
            return LimitLevel.ALARM
        if self._beyond(value, self.warning, relaxed=current.rank >= LimitLevel.WARNING.rank):
            return LimitLevel.WARNING
        return LimitLevel.NORMAL


DEFAULT_SENSOR_LIMITS: tuple[ChannelLimit, ...] = (
    # Vibration velocity zones in the spirit of ISO 10816 for medium machines.
    ChannelLimit(channel="vibration_mm_s", direction="high", warning=4.5, alarm=7.1),
    ChannelLimit(channel="pressure_bar", direction="low", warning=5.0, alarm=4.2),
    ChannelLimit(channel="process_temperature_k", direction="high", warning=315.0, alarm=318.0),
)
"""Defaults that suit the simulated machine. Real equipment needs its own
limits from the manufacturer or a condition-monitoring standard."""


@dataclass(frozen=True)
class LimitTransition:
    """A channel moved from one limit level to another."""

    limit: ChannelLimit
    previous: LimitLevel
    current: LimitLevel
    value: float

    @property
    def worsened(self) -> bool:
        return self.current.rank > self.previous.rank


def evaluate_limits(
    limits: tuple[ChannelLimit, ...] | list[ChannelLimit],
    values: dict[str, Any],
    states: dict[str, Any],
) -> tuple[dict[str, Any], list[LimitTransition]]:
    """Apply one reading to the per-channel limit states.

    Args:
        limits: Configured limits.
        values: Sensor values of the reading (channels without a limit, or
            absent from the reading, are ignored).
        states: Stored state, ``{channel: {"level", "pending", "streak"}}``.

    Returns:
        ``(new states, transitions)``. A transition is reported only when a
        candidate level has held for ``debounce`` consecutive readings.
    """
    updated = dict(states)
    transitions = []
    for limit in limits:
        raw = values.get(limit.channel)
        if not isinstance(raw, int | float) or isinstance(raw, bool) or not math.isfinite(raw):
            continue
        state = updated.get(limit.channel, {})
        current = LimitLevel(state.get("level", LimitLevel.NORMAL.value))
        candidate = limit.level_for(float(raw), current)
        if candidate is current:
            updated[limit.channel] = {"level": current.value, "pending": None, "streak": 0}
            continue
        streak = state.get("streak", 0) + 1 if state.get("pending") == candidate.value else 1
        if streak >= limit.debounce:
            updated[limit.channel] = {"level": candidate.value, "pending": None, "streak": 0}
            transitions.append(LimitTransition(limit, current, candidate, float(raw)))
        else:
            updated[limit.channel] = {
                "level": current.value,
                "pending": candidate.value,
                "streak": streak,
            }
    return updated, transitions


def update_baselines(
    baselines: dict[str, Any], values: dict[str, Any], *, sigma_trigger: float
) -> tuple[dict[str, Any], list[str]]:
    """Track each model input's running mean and spread; report sudden departures.

    Returns ``(new baselines, channels that jumped)``. A channel has jumped
    when it is more than ``sigma_trigger`` standard deviations from its running
    mean (after a warm-up). The baseline then keeps adapting, so a sustained
    shift triggers once and becomes the new normal.
    """
    updated = dict(baselines)
    jumped = []
    for channel in BASELINE_CHANNELS:
        raw = values.get(channel)
        if not isinstance(raw, int | float) or isinstance(raw, bool) or not math.isfinite(raw):
            continue
        value = float(raw)
        stats = updated.get(channel)
        if stats is None:
            updated[channel] = {"mean": value, "var": 0.0, "n": 1}
            continue
        mean, variance, count = float(stats["mean"]), float(stats["var"]), int(stats["n"])
        sigma = max(math.sqrt(variance), _MIN_SIGMA[channel])
        if (
            sigma_trigger > 0
            and count >= _BASELINE_WARMUP
            and abs(value - mean) > sigma_trigger * sigma
        ):
            jumped.append(channel)
        delta = value - mean
        mean += _BASELINE_ALPHA * delta
        variance = (1 - _BASELINE_ALPHA) * (variance + _BASELINE_ALPHA * delta * delta)
        updated[channel] = {"mean": round(mean, 6), "var": round(variance, 6), "n": count + 1}
    return updated, jumped


class InferencePolicy(BaseModel):
    """When the stream processor runs the models, and which ones."""

    model_config = ConfigDict(frozen=True)

    predict_failure: bool = True
    detect_anomaly: bool = True
    predict_rul: bool = True
    update_health: bool = True
    """Combine the results into a health assessment (which updates the machine's
    risk level, raises events and may open a ticket). When false, enabled
    models still run and their results are stored, but nothing else happens."""
    assess_every_n_readings: int = Field(default=10, ge=1)
    """Routine cadence for snapshot machines."""
    rul_every_n_cycles: int = Field(default=5, ge=1)
    """Routine cadence for engines."""
    rul_min_cycles: int = Field(default=30, ge=1)
    """Engine cycles required before RUL is estimated (the model's input window)."""
    min_readings_between_inference: int = Field(default=3, ge=1)
    """Cool-down: however many triggers fire, the models never run more often than this."""
    change_trigger_sigma: float = Field(default=4.0, ge=0)
    """Run early when a model input jumps this many standard deviations (0 disables)."""

    def snapshot_models_enabled(self) -> bool:
        return self.predict_failure or self.detect_anomaly

    def due(self, *, readings_since: int, triggered: bool, cadence: int) -> str | None:
        """Why inference should run now, or ``None`` if it should not."""
        if readings_since >= cadence:
            return "scheduled"
        if triggered and readings_since >= self.min_readings_between_inference:
            return "triggered"
        return None
