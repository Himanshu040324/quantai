"""XGBoost trend classifier and volatility regressor (Step 4.4).

Pure model code: arrays in, fitted models and predictions out. No I/O except
`save_model`. The tabular features are summaries of the same scaled
(lookback x features) windows the LSTM sees, so both model families share one
leak-safe split.

Volatility is modelled as a correction to 20-day persistence:
    target = log(fwd_vol) - log(vol_20d)
    prediction = vol_20d * exp(model output)
so a model that learns nothing collapses to persistence, and predictions are
always positive.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import xgboost as xgb

from modules.forecasting.internal.training_config import (
    VOL_FLOOR,
    XGB_COLSAMPLE_BYTREE,
    XGB_EARLY_STOPPING_ROUNDS,
    XGB_LEARNING_RATE,
    XGB_MAX_DEPTH,
    XGB_MIN_CHILD_WEIGHT,
    XGB_N_ESTIMATORS,
    XGB_REG_LAMBDA,
    XGB_SUBSAMPLE,
)

WINDOW_SUMMARIES = ("last", "mean", "std")


class XgbModelError(ValueError):
    """Raised when an XGBoost model cannot be trained or applied safely."""


@dataclass(frozen=True)
class XgbParams:
    n_estimators: int = XGB_N_ESTIMATORS
    learning_rate: float = XGB_LEARNING_RATE
    max_depth: int = XGB_MAX_DEPTH
    min_child_weight: float = XGB_MIN_CHILD_WEIGHT
    subsample: float = XGB_SUBSAMPLE
    colsample_bytree: float = XGB_COLSAMPLE_BYTREE
    reg_lambda: float = XGB_REG_LAMBDA
    early_stopping_rounds: int = XGB_EARLY_STOPPING_ROUNDS
    seed: int = 42

    def as_kwargs(self) -> dict:
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_lambda": self.reg_lambda,
            "early_stopping_rounds": self.early_stopping_rounds,
            "tree_method": "hist",
            "random_state": self.seed,
        }


def tabular_features(x: np.ndarray) -> np.ndarray:
    """(n, lookback, f) windows -> (n, 3f): last step, window mean, window std."""
    if x.ndim != 3:
        raise XgbModelError(f"expected (n, lookback, features), got shape {x.shape}")
    summaries = (x[:, -1, :], x.mean(axis=1), x.std(axis=1))
    return np.concatenate(summaries, axis=1).astype(np.float32)


def tabular_feature_names(feature_columns: Sequence[str]) -> list[str]:
    """Names in the exact column order produced by `tabular_features`."""
    return [f"{col}__{summary}" for summary in WINDOW_SUMMARIES for col in feature_columns]


def vol_log_ratio(fwd_vol: np.ndarray, persistence: np.ndarray) -> np.ndarray:
    fwd = np.clip(np.asarray(fwd_vol, dtype=float), VOL_FLOOR, None)
    base = np.clip(np.asarray(persistence, dtype=float), VOL_FLOOR, None)
    return np.log(fwd) - np.log(base)


def apply_log_ratio(persistence: np.ndarray, log_ratio: np.ndarray) -> np.ndarray:
    base = np.clip(np.asarray(persistence, dtype=float), VOL_FLOOR, None)
    return base * np.exp(np.asarray(log_ratio, dtype=float))


def fit_trend_classifier(
    x_train: np.ndarray,
    up_train: np.ndarray,
    x_val: np.ndarray,
    up_val: np.ndarray,
    params: XgbParams,
) -> xgb.XGBClassifier:
    if len(np.unique(up_train)) < 2:
        raise XgbModelError("training labels contain a single class")
    model = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", **params.as_kwargs()
    )
    model.fit(x_train, up_train, eval_set=[(x_val, up_val)], verbose=False)
    return model


def fit_vol_regressor(
    x_train: np.ndarray,
    log_ratio_train: np.ndarray,
    x_val: np.ndarray,
    log_ratio_val: np.ndarray,
    params: XgbParams,
) -> xgb.XGBRegressor:
    model = xgb.XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse", **params.as_kwargs()
    )
    model.fit(x_train, log_ratio_train, eval_set=[(x_val, log_ratio_val)], verbose=False)
    return model


def predict_trend_proba(model: xgb.XGBClassifier, x: np.ndarray) -> np.ndarray:
    """P(20-day forward return > 0)."""
    return model.predict_proba(x)[:, 1].astype(float)


def predict_vol(
    model: xgb.XGBRegressor, x: np.ndarray, persistence: np.ndarray
) -> np.ndarray:
    return apply_log_ratio(persistence, model.predict(x))


def best_iteration(model: xgb.XGBModel) -> int:
    return int(model.best_iteration)


def top_importances(
    model: xgb.XGBModel, names: Sequence[str], k: int = 15
) -> dict[str, float]:
    """Gain-based importances, largest first."""
    values = model.feature_importances_.astype(float)
    ranked = sorted(zip(names, values), key=lambda pair: pair[1], reverse=True)
    return {name: float(value) for name, value in ranked[:k]}


def save_model(model: xgb.XGBModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))