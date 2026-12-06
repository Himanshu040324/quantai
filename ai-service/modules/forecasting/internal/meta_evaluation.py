"""Evaluation of the meta-model against the same baselines and the same
block-bootstrap yardstick used for the LSTM and XGBoost (Steps 4.3 / 4.4)."""
from __future__ import annotations

import numpy as np

from modules.forecasting.internal.metrics import (
    block_bootstrap_mean_ci,
    evaluate_return_forecast,
)


def evaluate_meta_forecast(
    actual: np.ndarray,
    dates: np.ndarray,
    forecasts: dict[str, np.ndarray],
    reference: np.ndarray,
    meta_key: str = "meta",
) -> dict:
    """Score every forecast on the same rows.

    `reference` is the constant train-mean forecast. The verdict asks whether
    the meta forecast has a smaller squared error than the reference, with a
    block-bootstrap CI; `has_skill` is True only if that CI excludes zero.
    """
    actual = np.asarray(actual, dtype=float)
    per_model = {
        name: evaluate_return_forecast(actual, pred, reference, dates)
        for name, pred in forecasts.items()
    }

    meta_pred = np.asarray(forecasts[meta_key], dtype=float)
    # Positive gain = meta has the smaller squared error on that sample.
    gain = (actual - reference) ** 2 - (actual - meta_pred) ** 2
    lo, hi = block_bootstrap_mean_ci(gain, dates)
    verdict = {
        "mse_gain": float(gain.mean()),
        "mse_gain_ci_low": lo,
        "mse_gain_ci_high": hi,
        "has_skill": bool(lo > 0.0),
    }
    return {
        "n_samples": int(len(actual)),
        "n_dates": int(len(np.unique(np.asarray(dates)))),
        "return": per_model,
        "meta_vs_train_mean": verdict,
    }
