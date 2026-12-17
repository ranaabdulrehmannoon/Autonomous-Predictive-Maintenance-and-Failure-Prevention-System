"""Sensor input and model output schemas."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from predmaint_api.db.enums import AssessmentMode, ReadingSource, RiskLevel
from predmaint_api.schemas.common import ApiModel, InputModel, UtcDatetime
from predmaint_api.schemas.resources import ModelVersionBrief

_SENSOR_KEY = re.compile(r"^sensor_([1-9]|1\d|2[01])$")
MAX_CYCLES_PER_REQUEST = 1000

# --- Inputs ------------------------------------------------------------------------
#
# Bounds are plausibility limits that reject unit mistakes and garbage, not the
# range the models were trained on. Readings inside the limits but outside the
# training range are accepted and flagged with a warning in the response.


MODEL_INPUT_FIELDS = (
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
)
"""The snapshot fields the failure classifier and anomaly detector were trained on."""


class SnapshotReading(InputModel):
    """One snapshot of a machining process.

    The first six fields are the AI4I 2020 sensor set and are what the models
    use. The optional channels are stored and watched against limits, but are
    not model inputs.
    """

    type: Literal["L", "M", "H"] = Field(description="Product quality variant: low, medium, high")
    air_temperature_k: float = Field(gt=200, lt=400, allow_inf_nan=False)
    process_temperature_k: float = Field(gt=200, lt=500, allow_inf_nan=False)
    rotational_speed_rpm: float = Field(gt=0, le=20_000, allow_inf_nan=False)
    torque_nm: float = Field(ge=0, le=1_000, allow_inf_nan=False)
    tool_wear_min: float = Field(ge=0, le=5_000, allow_inf_nan=False)
    vibration_mm_s: float | None = Field(
        default=None, ge=0, le=500, allow_inf_nan=False, description="Vibration velocity, RMS"
    )
    pressure_bar: float | None = Field(default=None, ge=0, le=2_000, allow_inf_nan=False)
    operating_hours: float | None = Field(default=None, ge=0, le=1e7, allow_inf_nan=False)
    recorded_at: UtcDatetime | None = Field(
        default=None, description="When the reading was taken (default: now)"
    )
    source: ReadingSource = ReadingSource.MANUAL

    def sensor_values(self) -> dict[str, Any]:
        """Every channel that was sent, as stored with the reading."""
        return self.model_dump(exclude={"recorded_at", "source"}, exclude_none=True)

    def model_inputs(self) -> dict[str, Any]:
        """Only the fields the models take."""
        return self.model_dump(include=set(MODEL_INPUT_FIELDS))


class EngineCycle(InputModel):
    """One operating cycle of a turbofan engine (the C-MAPSS layout)."""

    cycle: int = Field(ge=1, le=100_000)
    op_setting_1: float = Field(allow_inf_nan=False)
    op_setting_2: float = Field(allow_inf_nan=False)
    op_setting_3: float = Field(allow_inf_nan=False)
    sensors: dict[str, float] = Field(
        description="Sensor readings keyed sensor_1 ... sensor_21", min_length=1
    )
    recorded_at: UtcDatetime | None = None
    source: ReadingSource = ReadingSource.MANUAL

    @field_validator("sensors")
    @classmethod
    def _valid_sensors(cls, value: dict[str, float]) -> dict[str, float]:
        unknown = sorted(key for key in value if not _SENSOR_KEY.match(key))
        if unknown:
            raise ValueError(f"unknown sensor names {unknown}; expected sensor_1 ... sensor_21")
        bad = sorted(key for key, reading in value.items() if not math.isfinite(reading))
        if bad:
            raise ValueError(f"non-finite values for {bad}")
        return value

    def sensor_values(self) -> dict[str, float]:
        return {
            "op_setting_1": self.op_setting_1,
            "op_setting_2": self.op_setting_2,
            "op_setting_3": self.op_setting_3,
            **self.sensors,
        }


def _check_cycles(cycles: list[EngineCycle]) -> list[EngineCycle]:
    numbers = [cycle.cycle for cycle in cycles]
    if len(set(numbers)) != len(numbers):
        raise ValueError("cycle numbers must be unique within a request")
    return sorted(cycles, key=lambda cycle: cycle.cycle)


class SensorReadingsIn(InputModel):
    """Readings to store for a machine: snapshots or engine cycles, matching its type."""

    snapshots: list[SnapshotReading] | None = Field(default=None, min_length=1, max_length=1000)
    cycles: list[EngineCycle] | None = Field(
        default=None, min_length=1, max_length=MAX_CYCLES_PER_REQUEST
    )

    @model_validator(mode="after")
    def _exactly_one(self) -> SensorReadingsIn:
        if (self.snapshots is None) == (self.cycles is None):
            raise ValueError("provide exactly one of 'snapshots' or 'cycles'")
        if self.cycles is not None:
            self.cycles = _check_cycles(self.cycles)
        return self


class RulRequest(InputModel):
    """Remaining-useful-life request.

    New ``cycles`` are appended to the engine's stored history first; the
    prediction always uses the complete stored history. Omit ``cycles`` to
    predict from what is already stored.
    """

    cycles: list[EngineCycle] | None = Field(
        default=None, min_length=1, max_length=MAX_CYCLES_PER_REQUEST
    )

    @model_validator(mode="after")
    def _ordered(self) -> RulRequest:
        if self.cycles is not None:
            self.cycles = _check_cycles(self.cycles)
        return self


class HealthAssessmentRequest(InputModel):
    """Health assessment request: a snapshot for machining equipment, cycles for engines."""

    snapshot: SnapshotReading | None = None
    cycles: list[EngineCycle] | None = Field(
        default=None, min_length=1, max_length=MAX_CYCLES_PER_REQUEST
    )

    @model_validator(mode="after")
    def _not_both(self) -> HealthAssessmentRequest:
        if self.snapshot is not None and self.cycles is not None:
            raise ValueError("provide 'snapshot' or 'cycles', not both")
        if self.cycles is not None:
            self.cycles = _check_cycles(self.cycles)
        return self


# --- Outputs -----------------------------------------------------------------------


class SensorReadingOut(ApiModel):
    id: int
    machine_id: int
    recorded_at: datetime
    cycle: int | None
    values: dict[str, Any]
    source: ReadingSource
    context: dict[str, Any] | None = None
    created_at: datetime


class ReadingsIngestOut(ApiModel):
    stored: int
    first_id: int
    last_id: int


class PredictionBase(ApiModel):
    id: int
    machine_id: int
    created_at: datetime
    model_version: ModelVersionBrief
    sensor_reading_id: int | None
    health_assessment_id: int | None
    requested_by_id: int | None


class FailurePredictionOut(PredictionBase):
    failure_probability: float
    is_failure_predicted: bool
    decision_threshold: float
    risk_level: RiskLevel
    model_family: str
    top_factors: list[dict[str, Any]]


class AnomalyEventOut(PredictionBase):
    anomaly_score: float
    is_anomaly: bool
    anomaly_threshold: float
    top_deviating_features: list[dict[str, Any]]


class RulPredictionOut(PredictionBase):
    subset: str
    observed_cycles: int
    predicted_rul_cycles: float
    rul_upper_cap: int
    risk_level: RiskLevel
    model_family: str
    top_factors: list[dict[str, Any]]


class PredictionNotes(ApiModel):
    """Context returned with a fresh prediction (not stored)."""

    note: str = Field(description="How to interpret this output and its explanation")
    input_warnings: list[str] = Field(
        default_factory=list,
        description="Inputs outside the range the model was trained on (extrapolation)",
    )


class FailurePredictionResponse(FailurePredictionOut, PredictionNotes):
    pass


class AnomalyEventResponse(AnomalyEventOut, PredictionNotes):
    pass


class RulPredictionResponse(RulPredictionOut, PredictionNotes):
    pass


class HealthAssessmentOut(ApiModel):
    id: int
    machine_id: int
    assessed_at: datetime
    mode: AssessmentMode
    overall_risk_level: RiskLevel
    recommended_action: str
    methodology_note: str
    requested_by_id: int | None
    failure_prediction: FailurePredictionOut | None
    anomaly_event: AnomalyEventOut | None
    rul_prediction: RulPredictionOut | None


class AutoTicketOut(ApiModel):
    """What the system did about maintenance as a result of an assessment."""

    action: Literal["created", "escalated", "already_open"]
    ticket_id: int
    priority: str
    status: str


class HealthAssessmentResponse(HealthAssessmentOut):
    input_warnings: list[str] = Field(default_factory=list)
    ticket: AutoTicketOut | None = Field(
        default=None, description="Set when the assessed risk opened or updated a ticket"
    )
