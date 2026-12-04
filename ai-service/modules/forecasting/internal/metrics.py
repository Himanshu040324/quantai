"""Pure forecast-evaluation metrics (NumPy/pandas only)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from modules.forecasting.internal.training_config import (
    BOOTSTRAP_BLOCK_DAYS,
    BOOTSTRAP_RESAMPLES,
)


def directional_correct(actual: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """True where the predicted sign (pred > 0) matches the realised sign."""
    return (np.asarray(pred) > 0) == (np.asarray(actual) > 0)


def mae(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(pred))))


def rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(pred)) ** 2)))


def r2_vs_reference(actual: np.ndarray, pred: np.ndarray, reference: np.ndarray) -> float:
    """1 - SSE(pred)/SSE(reference). Positive means better than the reference."""
    actual = np.asarray(actual, dtype=float)
    sse_ref = float(np.sum((actual - np.asarray(reference, dtype=float)) ** 2))
    if sse_ref == 0.0:
        raise ValueError("reference forecast has zero error; ratio undefined")
    sse = float(np.sum((actual - np.asarray(pred, dtype=float)) ** 2))
    return 1.0 - sse / sse_ref


def spearman_ic(actual: np.ndarray, pred: np.ndarray) -> float:
    """Rank correlation (information coefficient); NaN for constant input.

    Constancy is tested with the range (ptp), which is exactly 0 for a
    constant array. np.std can return ~1e-18 for a constant array because of
    float rounding in the mean, which would slip past a `std == 0` guard and
    make the rank correlation divide by zero.
    """
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if np.ptp(actual) == 0.0 or np.ptp(pred) == 0.0:
        return math.nan
    return float(pd.Series(pred).rank().corr(pd.Series(actual).rank()))


def block_bootstrap_mean_ci(
    values: np.ndarray,
    dates: np.ndarray,
    block_len: int = BOOTSTRAP_BLOCK_DAYS,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Moving-block bootstrap CI for the mean of `values`.

    Values are first averaged per date (so tickers sharing a date count once),
    then resampled in contiguous date blocks to respect the overlap between
    consecutive 20-day targets.
    """
    per_date = (
        pd.Series(np.asarray(values, dtype=float))
        .groupby(np.asarray(dates))
        .mean()
        .sort_index()
        .to_numpy()
    )
    n = len(per_date)
    if n < block_len:
        raise ValueError(f"need at least {block_len} dates for block bootstrap, got {n}")

    n_blocks = int(math.ceil(n / block_len))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block_len + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)).reshape(n_boot, -1)[:, :n]
    means = per_date[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def evaluate_return_forecast(
    actual: np.ndarray,
    pred: np.ndarray,
    reference: np.ndarray,
    dates: np.ndarray,
    seed: int = 0,
) -> dict[str, float]:
    correct = directional_correct(actual, pred)
    lo, hi = block_bootstrap_mean_ci(correct, dates, seed=seed)
    return {
        "directional_accuracy": float(correct.mean()),
        "dir_ci_low": lo,
        "dir_ci_high": hi,
        "ic": spearman_ic(actual, pred),
        "mae": mae(actual, pred),
        "rmse": rmse(actual, pred),
        "r2_vs_train_mean": r2_vs_reference(actual, pred, reference),
    }


def evaluate_vol_forecast(
    actual: np.ndarray, pred: np.ndarray, reference: np.ndarray
) -> dict[str, float]:
    return {
        "ic": spearman_ic(actual, pred),
        "mae": mae(actual, pred),
        "rmse": rmse(actual, pred),
        "r2_vs_train_mean": r2_vs_reference(actual, pred, reference),
    }