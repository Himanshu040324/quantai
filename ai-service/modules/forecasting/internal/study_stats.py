"""Statistics for the ML study (docs/ML_Study_Protocol.md). Pure NumPy/SciPy, no I/O.

Conventions
-----------
A "loss differential" is  d_t = loss_baseline(t) - loss_candidate(t).
Positive d means the CANDIDATE did better. Every test below is one-sided in that direction:
the null is "the candidate is no better than the baseline".

Forecasts here look 20 trading days ahead, so consecutive errors overlap by 19 days and are
strongly autocorrelated. A plain t-test would overstate significance badly. The Diebold-Mariano
test therefore uses a Newey-West (Bartlett kernel) long-run variance with lag = horizon - 1 and
the Harvey-Leybourne-Newbold small-sample correction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class DMResult:
    n: int
    mean_gain: float      # mean(baseline loss - candidate loss); > 0 favours the candidate
    statistic: float      # HLN-corrected DM statistic
    p_value: float        # one-sided: P(candidate no better than baseline)


def per_date_mean(values: np.ndarray, dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average `values` over rows that share a date. Returns (dates sorted, means).

    Assets sharing a date are one cross-section, not independent observations, so the pooled
    tests work on one number per date.
    """
    series = pd.Series(np.asarray(values, dtype=float)).groupby(np.asarray(dates)).mean().sort_index()
    return series.index.to_numpy(), series.to_numpy()


def newey_west_variance_of_mean(d: np.ndarray, lag: int) -> float:
    """Variance of the sample mean of `d` using a Newey-West long-run variance.

    lag = 0 reduces to the ordinary sample variance (ddof = 0) divided by n.
    """
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError("need at least 2 observations")
    if lag < 0 or lag >= n:
        raise ValueError("lag must be between 0 and n - 1")
    centred = d - d.mean()
    long_run = float(np.dot(centred, centred) / n)
    for k in range(1, lag + 1):
        weight = 1.0 - k / (lag + 1.0)
        gamma_k = float(np.dot(centred[k:], centred[:-k]) / n)
        long_run += 2.0 * weight * gamma_k
    return max(long_run, 0.0) / n


def diebold_mariano(
    loss_baseline: np.ndarray, loss_candidate: np.ndarray, horizon: int = 20
) -> DMResult:
    """One-sided Diebold-Mariano test that the candidate has lower loss than the baseline."""
    base = np.asarray(loss_baseline, dtype=float)
    cand = np.asarray(loss_candidate, dtype=float)
    if base.shape != cand.shape:
        raise ValueError("loss arrays must have the same shape")
    n = len(base)
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if n <= horizon:
        raise ValueError(f"need more than {horizon} observations, got {n}")

    d = base - cand
    mean_gain = float(d.mean())
    var_mean = newey_west_variance_of_mean(d, lag=horizon - 1)
    if var_mean <= 0.0:
        # a constant differential: no sampling noise, so the verdict follows its sign
        stat = 0.0 if mean_gain == 0.0 else math.copysign(math.inf, mean_gain)
        p = 1.0 if mean_gain <= 0.0 else 0.0
        return DMResult(n=n, mean_gain=mean_gain, statistic=stat, p_value=p)

    raw = mean_gain / math.sqrt(var_mean)
    h = horizon
    hln = math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    stat = raw * hln
    p_value = float(stats.t.sf(stat, df=n - 1))
    return DMResult(n=n, mean_gain=mean_gain, statistic=float(stat), p_value=p_value)


def holm_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        candidate = (m - rank) * p[idx]
        running_max = max(running_max, candidate)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


def oos_r2(actual: np.ndarray, pred: np.ndarray, reference_pred: np.ndarray) -> float:
    """Out-of-sample R-squared against a reference forecast: 1 - SSE(pred) / SSE(reference).

    Positive means the prediction beats the reference (for returns, the historical mean).
    """
    actual = np.asarray(actual, dtype=float)
    sse_ref = float(np.sum((actual - np.asarray(reference_pred, dtype=float)) ** 2))
    if sse_ref == 0.0:
        raise ValueError("reference forecast has zero error; R-squared is undefined")
    sse = float(np.sum((actual - np.asarray(pred, dtype=float)) ** 2))
    return 1.0 - sse / sse_ref
