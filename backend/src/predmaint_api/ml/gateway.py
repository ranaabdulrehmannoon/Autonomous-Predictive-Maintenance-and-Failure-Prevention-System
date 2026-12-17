"""The single place where the API calls the ML package.

The gateway delegates every prediction to ``predmaint.inference`` (the
engine, which loads checksum-verified artifacts and applies the preprocessing
fitted at training time). No model logic lives in the API: this module only
adapts inputs, translates errors into API errors, and reports model metadata.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any

from predmaint.config import Settings as MlSettings
from predmaint.config import load_settings as load_ml_settings
from predmaint.data import schemas as ml_schemas
from predmaint.inference import (
    AnomalyDetectionResult,
    FailurePredictionResult,
    MachineHealthAssessment,
    RulPredictionResult,
    detect_anomaly,
    predict_failure_probability,
    predict_machine_health,
    predict_remaining_useful_life,
)
from predmaint.mlops.lifecycle import task_status
from predmaint.models.registry import (
    ModelRegistryError,
    list_registered_models,
    load_model_metadata,
    load_verified_entry,
    serving_version,
)
from predmaint_api.errors import InvalidInputError, ServiceUnavailableError
from predmaint_api.metrics import INFERENCE_LATENCY, INFERENCES

logger = logging.getLogger(__name__)

AI4I_TASK = "ai4i"

INFERENCE_KINDS = {
    "predict_failure_probability": "failure",
    "detect_anomaly": "anomaly",
    "predict_remaining_useful_life": "rul",
    "predict_machine_health": "assessment",
}

AI4I_TRAINING_RANGE: dict[str, tuple[float, float]] = {
    "air_temperature_k": (295.3, 304.5),
    "process_temperature_k": (305.7, 313.8),
    "rotational_speed_rpm": (1168.0, 2886.0),
    "torque_nm": (3.8, 76.6),
    "tool_wear_min": (0.0, 253.0),
}
"""Minimum and maximum of each sensor in the AI4I 2020 dataset the classifier
and anomaly detector were trained on. A reading outside these limits makes the
models extrapolate, so the API attaches a warning to the result."""

_SUMMARY_KEYS = (
    "selected_model",
    "selected_imbalance_strategy",
    "decision_threshold",
    "anomaly_threshold",
    "rul_upper_cap",
    "subset",
    "target_column",
    "training_duration_seconds",
    "lstm_device_used",
    "all_model_test_rmse",
    "anomaly_test_summary",
)


def cmapss_task(subset: str) -> str:
    return f"cmapss_{subset.lower()}"


def training_range_warnings(snapshot: Mapping[str, Any]) -> list[str]:
    """Describe every snapshot field that lies outside the training range."""
    warnings = []
    for field, (low, high) in AI4I_TRAINING_RANGE.items():
        value = float(snapshot[field])
        if not low <= value <= high:
            warnings.append(
                f"{field} = {value:g} is outside the range seen in training ({low:g} to {high:g}); "
                "the result is an extrapolation and less reliable."
            )
    return warnings


class InferenceGateway:
    """Runs predictions through the ML package's inference engine."""

    def __init__(self, ml_settings: MlSettings | None = None) -> None:
        self.settings = ml_settings or load_ml_settings()
        self._availability: tuple[float, dict[str, bool]] | None = None

    # --- predictions ---

    def _call(self, function: Any, *args: Any, **kwargs: Any) -> Any:
        kind = INFERENCE_KINDS.get(getattr(function, "__name__", ""), "other")
        started = time.perf_counter()
        try:
            result = function(*args, settings=self.settings, **kwargs)
        except ModelRegistryError as exc:
            INFERENCES.labels(kind, "model_unavailable").inc()
            logger.error("Model unavailable: %s", exc)
            raise ServiceUnavailableError(
                "The required model is not available. Train it with `predmaint-train`.",
                details={"reason": str(exc)},
            ) from exc
        except ValueError as exc:
            INFERENCES.labels(kind, "invalid_input").inc()
            # InferenceInputError and the preprocessors' own input errors
            # (for example an operating condition never seen in training).
            raise InvalidInputError(f"The model rejected the input: {exc}") from exc
        INFERENCES.labels(kind, "ok").inc()
        INFERENCE_LATENCY.labels(kind).observe(time.perf_counter() - started)
        return result

    def predict_failure(self, snapshot: Mapping[str, Any]) -> FailurePredictionResult:
        result: FailurePredictionResult = self._call(predict_failure_probability, dict(snapshot))
        return result

    def detect_anomaly(self, snapshot: Mapping[str, Any]) -> AnomalyDetectionResult:
        result: AnomalyDetectionResult = self._call(detect_anomaly, dict(snapshot))
        return result

    def predict_rul(self, cycles: Sequence[Mapping[str, Any]], subset: str) -> RulPredictionResult:
        result: RulPredictionResult = self._call(
            predict_remaining_useful_life, list(cycles), subset=subset
        )
        return result

    def assess_health(
        self,
        *,
        snapshot: Mapping[str, Any] | None = None,
        cycles: Sequence[Mapping[str, Any]] | None = None,
        subset: str | None = None,
    ) -> MachineHealthAssessment:
        result: MachineHealthAssessment = self._call(
            predict_machine_health,
            sensor_input=dict(snapshot) if snapshot is not None else None,
            engine_cycles=list(cycles) if cycles is not None else None,
            subset=subset or "FD001",
        )
        return result

    # --- registry ---

    def registered_models(self) -> list[dict[str, Any]]:
        """Every model version on disk with its integrity status, stage and key metadata."""
        listing = list_registered_models(self.settings.registry_dir)  # verifies every bundle once
        stages: dict[tuple[str, str], str] = {}
        for task in {e["task"] for e in listing}:
            for version in task_status(self.settings, task, entries=listing)["versions"]:
                stages[(task, version["version"])] = version["stage"]
        entries = []
        for entry in listing:
            directory = self.settings.registry_dir / entry["task"] / entry["version"]
            metadata = load_model_metadata(directory)
            entries.append(
                {
                    **entry,
                    "stage": stages.get((entry["task"], entry["version"]), "candidate"),
                    "dataset_name": metadata.get("dataset_name"),
                    "metrics": {
                        "validation": metadata.get("validation_metrics", {}),
                        "test": metadata.get("test_metrics", {}),
                    },
                    "details": {
                        "feature_count": len(metadata.get("feature_columns", [])),
                        "environment": metadata.get("environment", {}),
                        **{key: metadata[key] for key in _SUMMARY_KEYS if key in metadata},
                    },
                }
            )
        return entries

    def expected_tasks(self) -> list[str]:
        return [AI4I_TASK, *(cmapss_task(name) for name in ml_schemas.CMAPSS_SUBSET_NAMES)]

    def availability(self) -> dict[str, bool]:
        """Whether each task has a model in production (cheap: no checksum pass).

        Reused for a few seconds: readiness probes call it constantly, and
        each check reads files on what may be a slow bind mount.
        """
        now = time.monotonic()
        if self._availability is not None and now - self._availability[0] < 5.0:
            return dict(self._availability[1])
        result = self._compute_availability()
        self._availability = (now, result)
        return dict(result)

    def _compute_availability(self) -> dict[str, bool]:
        result = {}
        for task in self.expected_tasks():
            try:
                version = serving_version(self.settings.registry_dir, task)
            except ModelRegistryError:
                result[task] = False
                continue
            result[task] = (self.settings.registry_dir / task / version / "metadata.json").is_file()
        return result

    def warm(self) -> None:
        """Load every production model into memory so first requests are fast."""
        for task, available in self.availability().items():
            if not available:
                continue
            try:
                load_verified_entry(self.settings.registry_dir, task)
            except ModelRegistryError as exc:
                logger.warning("Model %s failed verification during warm-up: %s", task, exc)
