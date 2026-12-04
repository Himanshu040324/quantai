"""Naive forecasts the LSTM must beat. All fitted on train only."""
from __future__ import annotations

import numpy as np

from modules.forecasting.internal.windows import (
    MOMENTUM_COLUMN,
    VOL_COLUMN,
    WindowedSplit,
)


def return_baselines(train: WindowedSplit, target: WindowedSplit) -> dict[str, np.ndarray]:
    n = len(target)
    return {
        "zero": np.zeros(n),
        "train_mean": np.full(n, float(train.y[:, 0].mean())),
        "momentum_20d": target.meta[MOMENTUM_COLUMN].to_numpy(dtype=float),
    }


def vol_baselines(train: WindowedSplit, target: WindowedSplit) -> dict[str, np.ndarray]:
    n = len(target)
    return {
        "train_mean": np.full(n, float(train.y[:, 1].mean())),
        "persistence_20d": target.meta[VOL_COLUMN].to_numpy(dtype=float),
    }


def majority_direction_accuracy(train: WindowedSplit, target: WindowedSplit) -> float:
    """Accuracy of always predicting the TRAIN-majority direction on `target`."""
    always_up = float(train.trend_up.mean()) >= 0.5
    hits = target.trend_up == (1 if always_up else 0)
    return float(np.mean(hits))