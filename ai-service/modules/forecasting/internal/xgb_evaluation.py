"""Evaluation for the XGBoost trend classifier and volatility regressor.

Reuses the existing baselines and bootstrap machinery so every model family is
judged by the same yardstick on the same split.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from modules.forecasting.internal.baselines import (
    majority_direction_accuracy,
    return_baselines,
    vol_baselines,
)
from modules.forecasting.internal.metrics import (
    block_bootstrap_mean_ci,
    evaluate_return_forecast,
    evaluate_vol_forecast,
    r2_vs_reference,
    spearman_ic,
)
from modules.forecasting.internal.windows import WindowedSplit


def auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based ROC AUC (Mann-Whitney); ties get average ranks. NaN if one class."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = pd.Series(scores).rank().to_numpy()
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate_trend(train: WindowedSplit, target: WindowedSplit, proba: np.ndarray) -> dict:
    proba = np.asarray(proba, dtype=float)
    if proba.shape != (len(target),):
        raise ValueError(f"proba must be ({len(target)},), got {proba.shape}")

    labels = target.trend_up
    dates = target.meta["date"].to_numpy()
    correct = (proba > 0.5) == (labels == 1)
    lo, hi = block_bootstrap_mean_ci(correct, dates)
    base_rate = float(train.trend_up.mean())

    return {
        "accuracy": float(correct.mean()),
        "acc_ci_low": lo,
        "acc_ci_high": hi,
        "majority_accuracy": majority_direction_accuracy(train, target),
        "auc": auc_score(labels, proba),
        "ic": spearman_ic(target.y[:, 0], proba),
        "brier": float(np.mean((proba - labels) ** 2)),
        "brier_base_rate": float(np.mean((base_rate - labels) ** 2)),
        "pred_up_share": float(np.mean(proba > 0.5)),
    }


def _momentum_direction(train: WindowedSplit, target: WindowedSplit) -> dict:
    baselines = return_baselines(train, target)
    metrics = evaluate_return_forecast(
        target.y[:, 0],
        baselines["momentum_20d"],
        baselines["train_mean"],
        target.meta["date"].to_numpy(),
    )
    return {
        "accuracy": metrics["directional_accuracy"],
        "acc_ci_low": metrics["dir_ci_low"],
        "acc_ci_high": metrics["dir_ci_high"],
    }


def evaluate_vol(train: WindowedSplit, target: WindowedSplit, pred: np.ndarray) -> tuple[dict, dict]:
    """Returns (per-model metrics, XGBoost-vs-persistence verdict)."""
    pred = np.asarray(pred, dtype=float)
    if pred.shape != (len(target),):
        raise ValueError(f"vol pred must be ({len(target)},), got {pred.shape}")

    baselines = vol_baselines(train, target)
    actual = target.y[:, 1]
    dates = target.meta["date"].to_numpy()
    persistence = baselines["persistence_20d"]

    models = {**baselines, "xgb": pred}
    per_model = {
        name: evaluate_vol_forecast(actual, p, baselines["train_mean"])
        for name, p in models.items()
    }

    # Positive gain = XGBoost has the smaller absolute error on that sample.
    gain = np.abs(actual - persistence) - np.abs(actual - pred)
    lo, hi = block_bootstrap_mean_ci(gain, dates)
    verdict = {
        "r2_vs_persistence": r2_vs_reference(actual, pred, persistence),
        "mae_gain": float(gain.mean()),
        "mae_gain_ci_low": lo,
        "mae_gain_ci_high": hi,
        "beats_persistence": bool(lo > 0.0),
    }
    return per_model, verdict


def evaluate_xgb(
    train: WindowedSplit,
    target: WindowedSplit,
    proba: np.ndarray,
    vol_pred: np.ndarray,
) -> dict:
    vol, vol_vs_persistence = evaluate_vol(train, target, vol_pred)
    return {
        "n_samples": len(target),
        "n_dates": int(target.meta["date"].nunique()),
        "trend": evaluate_trend(train, target, proba),
        "momentum_direction": _momentum_direction(train, target),
        "vol": vol,
        "vol_vs_persistence": vol_vs_persistence,
    }