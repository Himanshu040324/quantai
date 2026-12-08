"""Pure performance metrics on daily simple-return series (NumPy/pandas only)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from modules.backtest.internal.constants import (
    BOOTSTRAP_BLOCK_DAYS,
    BOOTSTRAP_CHUNK,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    TRADING_DAYS_PER_YEAR,
)


def wealth_curve(returns: pd.Series) -> pd.Series:
    return (1.0 + returns).cumprod()


def total_return(returns: pd.Series) -> float:
    return float(wealth_curve(returns).iloc[-1] - 1.0)


def cagr(returns: pd.Series) -> float:
    years = (returns.index[-1] - returns.index[0]).days / 365.25
    if years <= 0:
        raise ValueError("series spans no time")
    return float((1.0 + total_return(returns)) ** (1.0 / years) - 1.0)


def annual_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))


def sharpe(returns: np.ndarray | pd.Series, risk_free_annual: float = 0.0) -> float:
    excess = np.asarray(returns, dtype=float) - risk_free_annual / TRADING_DAYS_PER_YEAR
    sd = excess.std(ddof=1)
    return float(excess.mean() / sd * math.sqrt(TRADING_DAYS_PER_YEAR)) if sd > 0 else float("nan")


def sortino(returns: np.ndarray | pd.Series, risk_free_annual: float = 0.0) -> float:
    """Annualised excess return over downside deviation (target = the risk-free rate)."""
    excess = np.asarray(returns, dtype=float) - risk_free_annual / TRADING_DAYS_PER_YEAR
    downside = math.sqrt(float(np.mean(np.minimum(excess, 0.0) ** 2)))
    if downside == 0:
        return float("nan")
    return float(excess.mean() / downside * math.sqrt(TRADING_DAYS_PER_YEAR))


def max_drawdown(returns: pd.Series) -> float:
    wealth = wealth_curve(returns)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth.to_numpy()]))[1:]
    return float((wealth.to_numpy() / peak - 1.0).min())


def drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = wealth_curve(returns)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth.to_numpy()]))[1:]
    return pd.Series(wealth.to_numpy() / peak - 1.0, index=returns.index)


def calendar_year_returns(returns: pd.Series) -> dict[int, float]:
    """Compounded return per calendar year (first and last years may be partial)."""
    grouped = (1.0 + returns).groupby(returns.index.year).prod() - 1.0
    return {int(y): float(v) for y, v in grouped.items()}


def expected_shortfall(returns: np.ndarray | pd.Series, level: float = 0.95) -> float:
    """Historical CVaR: the mean of the worst (1 - level) share of DAILY returns (a negative number).

    Uses the floor of n * (1 - level) observations, at least one, so it never interpolates.
    """
    r = np.sort(np.asarray(returns, dtype=float))
    if len(r) == 0:
        raise ValueError("no returns")
    k = max(int(math.floor(len(r) * (1.0 - level))), 1)
    return float(r[:k].mean())


def worst_full_year(returns: pd.Series) -> tuple[int, float] | None:
    """(year, return) of the worst COMPLETE calendar year; partial first/last years are skipped.

    A year counts as complete when the series covers it from its first to its last trading week.
    """
    years = calendar_year_returns(returns)
    idx = returns.index
    complete = {
        y: v for y, v in years.items()
        if idx[idx.year == y].min().dayofyear <= 7 and idx[idx.year == y].max().dayofyear >= 358
    }
    if not complete:
        return None
    year = min(complete, key=complete.get)
    return year, complete[year]


def time_under_water(returns: pd.Series) -> tuple[int, float]:
    """(longest run of consecutive trading days below the previous peak, share of days below it)."""
    under = drawdown_series(returns).to_numpy() < -1e-12
    longest = current = 0
    for flag in under:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest, float(under.mean())


def paired_bootstrap_difference(
    a: np.ndarray,
    b: np.ndarray,
    risk_free_annual: float = 0.0,
    seed: int = BOOTSTRAP_SEED,
    block_len: int = BOOTSTRAP_BLOCK_DAYS,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    alpha: float = 0.05,
) -> dict[str, tuple[float, float, float]]:
    """Point estimate and (1-alpha) CI of a-minus-b for annualised mean return and Sharpe.

    Both series are resampled with the SAME moving blocks so their correlation is preserved.
    Returns {"sharpe": (diff, lo, hi), "annual_return": (diff, lo, hi)}.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("series must be the same length")
    n = len(a)
    if n < block_len * 2:
        raise ValueError(f"need at least {block_len * 2} observations, got {n}")

    n_blocks = int(math.ceil(n / block_len))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block_len + 1, size=(n_boot, n_blocks))
    rf = risk_free_annual / TRADING_DAYS_PER_YEAR
    sharpe_diffs = np.empty(n_boot)
    return_diffs = np.empty(n_boot)
    for lo in range(0, n_boot, BOOTSTRAP_CHUNK):
        chunk = starts[lo : lo + BOOTSTRAP_CHUNK]
        idx = (chunk[:, :, None] + np.arange(block_len)).reshape(len(chunk), -1)[:, :n]
        ra, rb = a[idx] - rf, b[idx] - rf
        sa = ra.mean(axis=1) / ra.std(axis=1, ddof=1)
        sb = rb.mean(axis=1) / rb.std(axis=1, ddof=1)
        sharpe_diffs[lo : lo + len(chunk)] = (sa - sb) * math.sqrt(TRADING_DAYS_PER_YEAR)
        return_diffs[lo : lo + len(chunk)] = (ra.mean(axis=1) - rb.mean(axis=1)) * TRADING_DAYS_PER_YEAR

    q = [alpha / 2.0, 1.0 - alpha / 2.0]
    sh_lo, sh_hi = np.quantile(sharpe_diffs, q)
    rt_lo, rt_hi = np.quantile(return_diffs, q)
    return {
        "sharpe": (sharpe(a, risk_free_annual) - sharpe(b, risk_free_annual), float(sh_lo), float(sh_hi)),
        "annual_return": (float((a.mean() - b.mean()) * TRADING_DAYS_PER_YEAR), float(rt_lo), float(rt_hi)),
    }


def _rowwise_max_drawdown(r: np.ndarray) -> np.ndarray:
    wealth = np.cumprod(1.0 + r, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((len(r), 1)), wealth], axis=1), axis=1)[:, 1:]
    return (wealth / peak - 1.0).min(axis=1)


def _rowwise_expected_shortfall(r: np.ndarray, level: float = 0.95) -> np.ndarray:
    k = max(int(math.floor(r.shape[1] * (1.0 - level))), 1)
    return np.sort(r, axis=1)[:, :k].mean(axis=1)


ROWWISE_METRICS = {
    "max_drawdown": _rowwise_max_drawdown,
    "cvar_95_daily": _rowwise_expected_shortfall,
}


def paired_bootstrap_tail(
    a: np.ndarray,
    b: np.ndarray,
    metric: str,
    seed: int = BOOTSTRAP_SEED,
    block_len: int = BOOTSTRAP_BLOCK_DAYS,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """a-minus-b for max drawdown or daily CVaR, with a paired moving-block bootstrap CI.

    Both are negative numbers, so a POSITIVE difference means `a` lost less. Resampled blocks
    break up long drawdowns, so the interval is approximate (resampled drawdowns are shallower);
    the point estimate is the real one.
    """
    fn = ROWWISE_METRICS[metric]
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("series must be the same length")
    n = len(a)
    n_blocks = int(math.ceil(n / block_len))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block_len + 1, size=(n_boot, n_blocks))
    diffs = np.empty(n_boot)
    for lo in range(0, n_boot, BOOTSTRAP_CHUNK):
        chunk = starts[lo : lo + BOOTSTRAP_CHUNK]
        idx = (chunk[:, :, None] + np.arange(block_len)).reshape(len(chunk), -1)[:, :n]
        diffs[lo : lo + len(chunk)] = fn(a[idx]) - fn(b[idx])
    point = float(fn(a[None, :])[0] - fn(b[None, :])[0])
    q_lo, q_hi = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return point, float(q_lo), float(q_hi)
