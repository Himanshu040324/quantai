"""Evaluate baselines (and optionally LSTM predictions) on one split."""
from __future__ import annotations

import numpy as np

from modules.forecasting.internal.baselines import (
    majority_direction_accuracy,
    return_baselines,
    vol_baselines,
)
from modules.forecasting.internal.metrics import (
    evaluate_return_forecast,
    evaluate_vol_forecast,
)
from modules.forecasting.internal.windows import WindowedSplit


def evaluate_split(
    train: WindowedSplit,
    target: WindowedSplit,
    lstm_pred: np.ndarray | None = None,
) -> dict:
    """lstm_pred: (n, 2) in raw units, columns [fwd_return, fwd_vol]."""
    return_forecasts = return_baselines(train, target)
    vol_forecasts = vol_baselines(train, target)
    if lstm_pred is not None:
        if lstm_pred.shape != (len(target), 2):
            raise ValueError(f"lstm_pred must be ({len(target)}, 2), got {lstm_pred.shape}")
        return_forecasts["lstm"] = lstm_pred[:, 0]
        vol_forecasts["lstm"] = lstm_pred[:, 1]

    dates = target.meta["date"].to_numpy()
    actual_return = target.y[:, 0]
    actual_vol = target.y[:, 1]

    return {
        "n_samples": len(target),
        "n_dates": int(target.meta["date"].nunique()),
        "majority_direction_accuracy": majority_direction_accuracy(train, target),
        "return": {
            name: evaluate_return_forecast(
                actual_return, pred, return_forecasts["train_mean"], dates
            )
            for name, pred in return_forecasts.items()
        },
        "vol": {
            name: evaluate_vol_forecast(actual_vol, pred, vol_forecasts["train_mean"])
            for name, pred in vol_forecasts.items()
        },
    }