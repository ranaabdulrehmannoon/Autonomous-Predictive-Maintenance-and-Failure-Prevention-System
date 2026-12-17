"""AI4I 2020 machine-failure classification models and imbalance comparison.

Trains and compares:
- Logistic Regression (baseline)
- Random Forest Classifier
- XGBoost Classifier

And compares imbalance strategies:
- ``unweighted`` (uniform sample weights)
- ``class_weighted`` (inverse class frequency / ``scale_pos_weight``)
- ``minority_oversampled`` (random minority oversampling on the training split only)

Decision thresholds are tuned on the validation split via precision-recall F1
optimization; the test split is held out for final evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]
from xgboost import XGBClassifier

from predmaint.evaluation.metrics import (
    ThresholdOptimization,
    evaluate_classification,
    optimize_probability_threshold,
    select_best_classifier,
)

ImbalanceStrategy = Literal["class_weighted", "unweighted", "minority_oversampled"]
ClassifierKind = Literal["logistic_regression", "random_forest", "xgboost"]
CLASSIFIER_KINDS: tuple[ClassifierKind, ...] = (
    "logistic_regression",
    "random_forest",
    "xgboost",
)


class Ai4iClassificationConfig(BaseModel):
    """Configuration for AI4I failure classification training."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    imbalance_strategy: ImbalanceStrategy = "class_weighted"
    compare_imbalance_strategies: bool = True
    threshold_beta: float = Field(default=1.0, gt=0.0)
    rf_n_estimators: int = Field(default=300, ge=10)
    rf_max_depth: int = Field(default=12, ge=2)
    xgb_n_estimators: int = Field(default=250, ge=10)
    xgb_max_depth: int = Field(default=5, ge=2)
    xgb_learning_rate: float = Field(default=0.05, gt=0.0, le=1.0)


@dataclass
class FittedClassifier:
    """A trained binary classifier paired with its validation-tuned threshold."""

    name: str
    estimator: Any
    threshold: float
    threshold_optimization: ThresholdOptimization
    imbalance_strategy: ImbalanceStrategy
    feature_columns: list[str]

    def predict_proba(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Probability of ``machine_failure == 1`` for each row."""
        matrix = (
            features[self.feature_columns].to_numpy(dtype=np.float64)
            if isinstance(features, pd.DataFrame)
            else np.asarray(features, dtype=np.float64)
        )
        probs: np.ndarray = self.estimator.predict_proba(matrix)[:, 1]
        return np.asarray(probs, dtype=np.float64)

    def predict(
        self, features: pd.DataFrame | np.ndarray, *, threshold: float | None = None
    ) -> np.ndarray:
        cutoff = self.threshold if threshold is None else threshold
        return (self.predict_proba(features) >= cutoff).astype(np.int64)


def _oversample_minority(
    x_train: np.ndarray, y_train: np.ndarray, *, target_ratio: float = 0.25, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Duplicate minority-class training rows to reach ``target_ratio`` of majority."""
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return x_train, y_train
    target_pos = max(len(pos_idx), round(len(neg_idx) * target_ratio))
    if target_pos <= len(pos_idx):
        return x_train, y_train
    rng = np.random.default_rng(seed)
    extra = rng.choice(pos_idx, size=target_pos - len(pos_idx), replace=True)
    combined = np.concatenate([np.arange(len(y_train)), extra])
    rng.shuffle(combined)
    return x_train[combined], y_train[combined]


def _build_estimator(
    kind: ClassifierKind,
    strategy: ImbalanceStrategy,
    *,
    neg_pos_ratio: float,
    config: Ai4iClassificationConfig,
) -> Any:
    balanced = strategy == "class_weighted"
    if kind == "logistic_regression":
        return LogisticRegression(
            C=1.0,
            class_weight="balanced" if balanced else None,
            max_iter=1000,
            random_state=config.seed,
        )
    if kind == "random_forest":
        return RandomForestClassifier(
            n_estimators=config.rf_n_estimators,
            max_depth=config.rf_max_depth,
            min_samples_leaf=2,
            class_weight="balanced_subsample" if balanced else None,
            random_state=config.seed,
            n_jobs=-1,
        )
    if kind == "xgboost":
        return XGBClassifier(
            n_estimators=config.xgb_n_estimators,
            max_depth=config.xgb_max_depth,
            learning_rate=config.xgb_learning_rate,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            scale_pos_weight=neg_pos_ratio if balanced else 1.0,
            eval_metric="aucpr",
            random_state=config.seed,
            n_jobs=1,
            tree_method="hist",
        )
    raise ValueError(f"Unknown classifier kind: {kind!r}")


def fit_single_classifier(
    kind: ClassifierKind,
    x_train: pd.DataFrame,
    y_train: pd.Series[int] | np.ndarray,
    x_val: pd.DataFrame,
    y_val: pd.Series[int] | np.ndarray,
    *,
    config: Ai4iClassificationConfig,
    strategy: ImbalanceStrategy | None = None,
) -> FittedClassifier:
    """Fit one classifier on training data and tune its threshold on validation data."""
    chosen_strategy = strategy or config.imbalance_strategy
    feature_columns = list(x_train.columns)
    train_matrix = x_train.to_numpy(dtype=np.float64)
    train_labels = np.asarray(y_train, dtype=np.int64)
    val_matrix = x_val[feature_columns].to_numpy(dtype=np.float64)
    val_labels = np.asarray(y_val, dtype=np.int64)

    if chosen_strategy == "minority_oversampled":
        train_matrix, train_labels = _oversample_minority(
            train_matrix, train_labels, seed=config.seed
        )

    positives = max(int(np.sum(train_labels == 1)), 1)
    negatives = max(int(np.sum(train_labels == 0)), 1)
    neg_pos_ratio = negatives / positives

    estimator = _build_estimator(kind, chosen_strategy, neg_pos_ratio=neg_pos_ratio, config=config)
    estimator.fit(train_matrix, train_labels)

    val_probs = np.asarray(estimator.predict_proba(val_matrix)[:, 1], dtype=np.float64)
    opt = optimize_probability_threshold(val_labels, val_probs, beta=config.threshold_beta)
    return FittedClassifier(
        name=kind,
        estimator=estimator,
        threshold=opt.threshold,
        threshold_optimization=opt,
        imbalance_strategy=chosen_strategy,
        feature_columns=feature_columns,
    )


def train_and_compare_ai4i(
    x_train: pd.DataFrame,
    y_train: pd.Series[int] | np.ndarray,
    x_val: pd.DataFrame,
    y_val: pd.Series[int] | np.ndarray,
    x_test: pd.DataFrame,
    y_test: pd.Series[int] | np.ndarray,
    *,
    config: Ai4iClassificationConfig | None = None,
) -> dict[str, Any]:
    """Train Logistic Regression, Random Forest, and XGBoost, compare imbalance
    approaches, select the best model on validation PR-AUC, and evaluate on test.

    BLAS is limited to one thread while training: logistic regression's solver
    sums floating-point numbers through BLAS, and a different thread count
    (which other libraries in the process may change) changes the last bits of
    the result. With one thread the same data and configuration always give
    the same model.
    """
    with threadpool_limits(limits=1, user_api="blas"):
        return _train_and_compare_ai4i(
            x_train, y_train, x_val, y_val, x_test, y_test, config=config
        )


def _train_and_compare_ai4i(
    x_train: pd.DataFrame,
    y_train: pd.Series[int] | np.ndarray,
    x_val: pd.DataFrame,
    y_val: pd.Series[int] | np.ndarray,
    x_test: pd.DataFrame,
    y_test: pd.Series[int] | np.ndarray,
    *,
    config: Ai4iClassificationConfig | None = None,
) -> dict[str, Any]:
    config = config or Ai4iClassificationConfig()
    models: dict[str, FittedClassifier] = {}
    evaluations: dict[str, dict[str, Any]] = {}
    y_train_arr = np.asarray(y_train, dtype=np.int64)
    y_val_arr = np.asarray(y_val, dtype=np.int64)
    y_test_arr = np.asarray(y_test, dtype=np.int64)

    for kind in CLASSIFIER_KINDS:
        fitted = fit_single_classifier(kind, x_train, y_train_arr, x_val, y_val_arr, config=config)
        models[kind] = fitted

        train_probs = fitted.predict_proba(x_train)
        val_probs = fitted.predict_proba(x_val)
        test_probs = fitted.predict_proba(x_test)

        evaluations[kind] = {
            "imbalance_strategy": fitted.imbalance_strategy,
            "threshold_optimization": fitted.threshold_optimization.to_dict(),
            "val_default_0_5": evaluate_classification(y_val_arr, val_probs, threshold=0.5),
            "train": evaluate_classification(y_train_arr, train_probs, threshold=fitted.threshold),
            "val": evaluate_classification(y_val_arr, val_probs, threshold=fitted.threshold),
            "test": evaluate_classification(y_test_arr, test_probs, threshold=fitted.threshold),
        }

    imbalance_comparison: dict[str, dict[str, Any]] = {}
    if config.compare_imbalance_strategies:
        for strategy in ("unweighted", "class_weighted", "minority_oversampled"):
            imbalance_comparison[strategy] = {}
            for kind in CLASSIFIER_KINDS:
                if strategy == config.imbalance_strategy:
                    val_metrics = evaluations[kind]["val"]
                    default_metrics = evaluations[kind]["val_default_0_5"]
                else:
                    alt = fit_single_classifier(
                        kind,
                        x_train,
                        y_train_arr,
                        x_val,
                        y_val_arr,
                        config=config,
                        strategy=strategy,
                    )
                    val_probs = alt.predict_proba(x_val)
                    val_metrics = evaluate_classification(
                        y_val_arr, val_probs, threshold=alt.threshold
                    )
                    default_metrics = evaluate_classification(y_val_arr, val_probs, threshold=0.5)
                imbalance_comparison[strategy][kind] = {
                    "val_pr_auc": val_metrics["pr_auc"],
                    "val_roc_auc": val_metrics["roc_auc"],
                    "val_f1_tuned": val_metrics["f1"],
                    "val_precision_tuned": val_metrics["precision"],
                    "val_recall_tuned": val_metrics["recall"],
                    "tuned_threshold": val_metrics["threshold"],
                    "val_f1_at_0_5": default_metrics["f1"],
                    "val_recall_at_0_5": default_metrics["recall"],
                }

    selected_name, selection_summary = select_best_classifier(evaluations)
    return {
        "config": config.model_dump(mode="json"),
        "models": models,
        "evaluations": evaluations,
        "imbalance_comparison": imbalance_comparison,
        "selected_model": selected_name,
        "selection": selection_summary,
    }
