"""Feature engineering for AI4I 2020.

Features are built only from the five sensor readings and the product quality
type. The target, the failure-mode indicators, and the identifiers are never
read here, so they cannot leak into model inputs.

Every engineered feature is a deterministic function of a single row
(`engineer_features`); nothing is aggregated across rows, so engineering
cannot leak information between splits. The only fitted steps (feature
selection and scaling) live in `Ai4iPreprocessor` and are fitted on the
training split alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from predmaint.data import schemas
from predmaint.preprocessing.transformers import CorrelationFilter, NotFittedError


@dataclass(frozen=True)
class FeatureDoc:
    name: str
    formula: str
    rationale: str


ENGINEERED_FEATURES: tuple[FeatureDoc, ...] = (
    FeatureDoc(
        "temperature_difference_k",
        "process_temperature_k - air_temperature_k",
        "How much hotter the process runs than its surroundings. A small difference means "
        "heat is not being carried away, the mechanism behind heat-dissipation failures.",
    ),
    FeatureDoc(
        "mechanical_power_w",
        "torque_nm * rotational_speed_rpm * 2*pi/60",
        "Shaft power (torque times angular velocity). Both too little and too much power "
        "stress the process, which a model cannot see from torque or speed alone.",
    ),
    FeatureDoc(
        "tool_strain_min_nm",
        "tool_wear_min * torque_nm",
        "Load carried by a worn tool. High torque is tolerable on a fresh tool and "
        "dangerous on a worn one; the product captures that interaction.",
    ),
    FeatureDoc(
        "heat_dissipation_index",
        "temperature_difference_k * rotational_speed_rpm",
        "Cooling capacity proxy: airflow grows with speed and heat transfer with the "
        "temperature difference. Low values mean slow rotation with little cooling margin.",
    ),
    FeatureDoc(
        "torque_per_krpm",
        "torque_nm / (rotational_speed_rpm / 1000)",
        "Load relative to speed. Separates a heavily loaded slow cut from a light fast one "
        "at the same power.",
    ),
    FeatureDoc(
        "tool_wear_squared",
        "tool_wear_min ** 2",
        "Wear damage accelerates late in tool life; the square lets linear models bend "
        "upward at high wear.",
    ),
    FeatureDoc(
        "tool_wear_log1p",
        "log(1 + tool_wear_min)",
        "Compresses the long early-life range so the first minutes of wear stay "
        "distinguishable from a brand-new tool.",
    ),
)

ENGINEERED_NAMES: tuple[str, ...] = tuple(doc.name for doc in ENGINEERED_FEATURES)
TYPE_FEATURES: tuple[str, ...] = tuple(f"type_{level}" for level in schemas.AI4I_TYPE_ORDER)


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the raw sensors plus engineered features, row for row.

    Only the five sensor columns are read. The result has the same index as
    ``frame`` and columns ``AI4I_SENSORS + ENGINEERED_NAMES``.
    """
    missing = [c for c in schemas.AI4I_SENSORS if c not in frame.columns]
    if missing:
        raise KeyError(f"missing sensor columns: {missing}")
    out = frame[list(schemas.AI4I_SENSORS)].astype("float64").copy()
    air, process = out["air_temperature_k"], out["process_temperature_k"]
    speed, torque, wear = out["rotational_speed_rpm"], out["torque_nm"], out["tool_wear_min"]

    out["temperature_difference_k"] = process - air
    out["mechanical_power_w"] = torque * speed * (2 * np.pi / 60)
    out["tool_strain_min_nm"] = wear * torque
    out["heat_dissipation_index"] = out["temperature_difference_k"] * speed
    out["torque_per_krpm"] = torque / (speed / 1000)
    out["tool_wear_squared"] = wear**2
    out["tool_wear_log1p"] = np.log1p(wear)
    return out


def encode_type(frame: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the product quality type as ``type_L``, ``type_M``, ``type_H``.

    All three levels are kept (no reference level is dropped): tree models and
    regularised linear models both handle that, and it keeps each column
    readable on its own.
    """
    values = frame[schemas.AI4I_TYPE].astype("string")
    unknown = sorted(set(values.dropna().unique()) - set(schemas.AI4I_TYPE_ORDER))
    if unknown or values.isna().any():
        raise ValueError(f"unknown or missing product type values: {unknown}")
    return pd.DataFrame(
        {f"type_{level}": (values == level).astype("float64") for level in schemas.AI4I_TYPE_ORDER},
        index=frame.index,
    )


class Ai4iPreprocessor:
    """Turns AI4I rows into the model-ready feature matrix.

    ``fit`` learns, from the training split only, which numeric features to
    keep (dropping constants and near-duplicates) and their mean and standard
    deviation. ``transform`` engineers features, applies that selection and
    scaling, and appends the one-hot product type.

    Args:
        include_type: Include the product quality type as one-hot features.
        correlation_threshold: Drop a numeric feature whose absolute
            correlation with an already-kept one exceeds this.
    """

    def __init__(self, *, include_type: bool = True, correlation_threshold: float = 0.98) -> None:
        self.include_type = include_type
        self.correlation_threshold = correlation_threshold
        self.selector_: CorrelationFilter | None = None
        self.scaler_: StandardScaler | None = None

    def fit(self, train: pd.DataFrame) -> Ai4iPreprocessor:
        engineered = engineer_features(train)
        # Raw sensors are listed first so that, of two near-duplicate columns,
        # the directly measured one is kept.
        candidates = [*schemas.AI4I_SENSORS, *ENGINEERED_NAMES]
        self.selector_ = CorrelationFilter(self.correlation_threshold).fit(engineered, candidates)
        self.scaler_ = StandardScaler().fit(engineered[self.selector_.kept].to_numpy())
        return self

    @property
    def numeric_features(self) -> list[str]:
        if self.selector_ is None:
            raise NotFittedError("Ai4iPreprocessor is not fitted")
        return self.selector_.kept

    @property
    def feature_names(self) -> list[str]:
        return [*self.numeric_features, *(TYPE_FEATURES if self.include_type else ())]

    @property
    def dropped_features(self) -> dict[str, str]:
        if self.selector_ is None:
            raise NotFittedError("Ai4iPreprocessor is not fitted")
        return dict(self.selector_.dropped_)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Model-ready features for ``frame`` (same index, ``feature_names`` columns)."""
        if self.selector_ is None or self.scaler_ is None:
            raise NotFittedError("Ai4iPreprocessor is not fitted")
        numeric = self.numeric_features
        engineered = engineer_features(frame)
        scaled = pd.DataFrame(
            self.scaler_.transform(engineered[numeric].to_numpy()),
            index=frame.index,
            columns=numeric,
        )
        if self.include_type:
            scaled = pd.concat([scaled, encode_type(frame)], axis=1)
        return scaled

    def scaling_parameters(self) -> dict[str, dict[str, float]]:
        """Mean and standard deviation learned for each kept numeric feature."""
        if self.scaler_ is None:
            raise NotFittedError("Ai4iPreprocessor is not fitted")
        return {
            name: {"mean": float(mean), "std": float(std)}
            for name, mean, std in zip(
                self.numeric_features, self.scaler_.mean_, self.scaler_.scale_, strict=True
            )
        }
