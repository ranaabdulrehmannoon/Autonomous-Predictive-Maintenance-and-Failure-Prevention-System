"""NASA C-MAPSS Remaining Useful Life tabular regression models.

Trains and compares:
- Random Forest Regressor
- XGBoost Regressor

All models train on the engine-level training split only, validate on held-out
validation engines (both all-cycle trajectories and last-cycle snapshots), and
are evaluated on the official test engines at their final observed cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from predmaint.evaluation.metrics import evaluate_rul_regression

RegressorKind = Literal["random_forest", "xgboost"]
REGRESSOR_KINDS: tuple[RegressorKind, ...] = ("random_forest", "xgboost")


class CmapssRegressionConfig(BaseModel):
    """Configuration for tabular C-MAPSS RUL regression."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    rul_clip: float | None = Field(default=125.0, gt=0.0)
    rf_n_estimators: int = Field(default=200, ge=10)
    rf_max_depth: int = Field(default=14, ge=2)
    rf_min_samples_leaf: int = Field(default=4, ge=1)
    xgb_n_estimators: int = Field(default=350, ge=10)
    xgb_max_depth: int = Field(default=6, ge=2)
    xgb_learning_rate: float = Field(default=0.04, gt=0.0, le=1.0)
    xgb_subsample: float = Field(default=0.8, gt=0.0, le=1.0)
    xgb_colsample_bytree: float = Field(default=0.8, gt=0.0, le=1.0)


@dataclass
class FittedRulRegressor:
    """A trained tabular RUL regressor with post-prediction non-negative clipping."""

    name: str
    estimator: Any
    feature_columns: list[str]
    rul_clip: float | None

    def predict(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict remaining useful life in cycles (non-negative, capped at ``rul_clip``)."""
        matrix = (
            features[self.feature_columns].to_numpy(dtype=np.float32)
            if isinstance(features, pd.DataFrame)
            else np.asarray(features, dtype=np.float32)
        )
        raw: np.ndarray = self.estimator.predict(matrix)
        preds = np.maximum(np.asarray(raw, dtype=np.float64), 0.0)
        if self.rul_clip is not None:
            preds = np.minimum(preds, self.rul_clip)
        return preds


def _build_regressor(kind: RegressorKind, config: CmapssRegressionConfig) -> Any:
    if kind == "random_forest":
        return RandomForestRegressor(
            n_estimators=config.rf_n_estimators,
            max_depth=config.rf_max_depth,
            min_samples_leaf=config.rf_min_samples_leaf,
            max_features="sqrt",
            random_state=config.seed,
            n_jobs=-1,
        )
    if kind == "xgboost":
        return XGBRegressor(
            n_estimators=config.xgb_n_estimators,
            max_depth=config.xgb_max_depth,
            learning_rate=config.xgb_learning_rate,
            subsample=config.xgb_subsample,
            colsample_bytree=config.xgb_colsample_bytree,
            reg_lambda=2.0,
            objective="reg:squarederror",
            random_state=config.seed,
            n_jobs=4,
            tree_method="hist",
        )
    raise ValueError(f"Unknown regressor kind: {kind!r}")


def fit_rul_regressor(
    kind: RegressorKind,
    x_train: pd.DataFrame,
    y_train: pd.Series[float] | np.ndarray,
    *,
    config: CmapssRegressionConfig | None = None,
) -> FittedRulRegressor:
    """Fit one tabular RUL regressor on training engine cycles."""
    config = config or CmapssRegressionConfig()
    feature_columns = list(x_train.columns)
    matrix = x_train.to_numpy(dtype=np.float32)
    targets = np.asarray(y_train, dtype=np.float32)

    estimator = _build_regressor(kind, config)
    estimator.fit(matrix, targets)
    return FittedRulRegressor(
        name=kind,
        estimator=estimator,
        feature_columns=feature_columns,
        rul_clip=config.rul_clip,
    )


def evaluate_tabular_rul_model(
    model: FittedRulRegressor,
    *,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    target_column: str = "rul_target",
    unclipped_column: str = "rul",
) -> dict[str, Any]:
    """Evaluate a tabular RUL model across train, validation, and official test splits.

    On test engines, the official benchmark evaluates the **last observed cycle**
    of each engine (`is_last_cycle == True`), where the true RUL comes from
    `RUL_FD00x.txt`. Both capped (`rul_target`) and unclipped (`rul`) test
    metrics are reported alongside per-engine breakdowns.
    """
    features = model.feature_columns
    train_preds = model.predict(train_frame[features])
    val_preds = model.predict(val_frame[features])

    last_test = test_frame.loc[test_frame["is_last_cycle"]].reset_index(drop=True)
    test_last_preds = model.predict(last_test[features])
    test_units = last_test["unit_number"].to_numpy(dtype=np.int64)

    return {
        "train": evaluate_rul_regression(train_frame[target_column].to_numpy(), train_preds),
        "val": evaluate_rul_regression(val_frame[target_column].to_numpy(), val_preds),
        "test": evaluate_rul_regression(
            last_test[target_column].to_numpy(), test_last_preds, units=test_units
        ),
        "test_unclipped": evaluate_rul_regression(
            last_test[unclipped_column].to_numpy(), test_last_preds, units=test_units
        ),
    }
