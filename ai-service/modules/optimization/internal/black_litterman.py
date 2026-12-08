"""Black-Litterman expected returns (Step 4.8). Pure NumPy: no I/O, no CVXPY.

Category: MATH. Given a prior and views, the posterior is a closed-form
Bayesian update, nothing is learned here. The *inputs* to the views come from
ML (FinBERT sentiment, and the forecaster when it has demonstrated skill).

    pi        = delta * Sigma @ w_mkt                      (equilibrium prior)
    mu_BL     = pi + tau*Sigma P' (P tau*Sigma P' + Omega)^-1 (Q - P pi)

Views are absolute (one asset each, P rows are unit vectors). With no views
the posterior is exactly the prior.

w_mkt: market-cap weights are not available for this universe (ETFs and an index), so the
callers pass a stated asset-class reference mix (market_data.reference_weights: 30% India
equity, 20% US, 15% international, 25% bonds, 10% gold, split equally within each class).
That is a stated assumption, not a market-implied truth; the backtest robustness study shows
an equal-weight or randomly perturbed prior gives similar results.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from modules.optimization.internal.constants import (
    BL_MARKET_DELTA,
    BL_TAU,
    SENTIMENT_CONFIDENCE_HALF_N,
    SENTIMENT_MAX_CONFIDENCE,
    SENTIMENT_VIEW_SCALE,
)


class BlackLittermanError(ValueError):
    """Raised on malformed Black-Litterman inputs."""


@dataclass(frozen=True)
class View:
    """An absolute view: asset `index` has expected annual return `q`.

    `omega` is the variance of the view (how unsure we are of q).
    """

    index: int
    q: float
    omega: float
    source: str
    confidence: float


def equilibrium_returns(
    covariance: np.ndarray,
    market_weights: np.ndarray | None = None,
    delta: float = BL_MARKET_DELTA,
) -> np.ndarray:
    n = covariance.shape[0]
    if covariance.shape != (n, n):
        raise BlackLittermanError("covariance must be square")
    w = np.full(n, 1.0 / n) if market_weights is None else np.asarray(market_weights, dtype=float)
    if w.shape != (n,) or abs(w.sum() - 1.0) > 1e-8:
        raise BlackLittermanError("market weights must have one entry per asset and sum to 1")
    return delta * covariance @ w


def sentiment_confidence(n_headlines: int) -> float:
    """Confidence in (0, SENTIMENT_MAX_CONFIDENCE) rising with sample size."""
    n = max(int(n_headlines), 0)
    return SENTIMENT_MAX_CONFIDENCE * n / (n + SENTIMENT_CONFIDENCE_HALF_N)


def sentiment_view(
    index: int,
    score: float,
    n_headlines: int,
    prior_return: float,
    asset_vol: float,
    tau: float = BL_TAU,
) -> View:
    """Turn a sentiment score in [-1, 1] into an absolute view.

    q = prior + score * SENTIMENT_VIEW_SCALE * vol. Omega = tau*vol^2*(1/c - 1)
    (Idzorek-style): confidence c=1 would mean a certain view, c->0 an
    uninformative one.
    """
    if not -1.0 <= score <= 1.0:
        raise BlackLittermanError(f"sentiment score {score} outside [-1, 1]")
    c = sentiment_confidence(n_headlines)
    if c <= 0:
        raise BlackLittermanError("no headlines: cannot form a view")
    return View(
        index=index,
        q=prior_return + score * SENTIMENT_VIEW_SCALE * asset_vol,
        omega=tau * asset_vol**2 * (1.0 / c - 1.0),
        source="sentiment",
        confidence=c,
    )


def forecast_view(index: int, annual_return: float, error_std_annual: float) -> View:
    """A view from the ML forecaster; omega is the variance of its out-of-sample error."""
    if error_std_annual <= 0:
        raise BlackLittermanError("forecast error std must be positive")
    omega = error_std_annual**2
    return View(index=index, q=annual_return, omega=omega, source="forecast", confidence=float("nan"))


def posterior_returns(
    prior: np.ndarray,
    covariance: np.ndarray,
    views: list[View],
    tau: float = BL_TAU,
) -> np.ndarray:
    """Posterior mean returns; equals `prior` when there are no views."""
    n = len(prior)
    if covariance.shape != (n, n):
        raise BlackLittermanError("covariance does not match prior")
    if not views:
        return np.asarray(prior, dtype=float).copy()
    if len({v.index for v in views}) != len(views):
        raise BlackLittermanError("at most one view per asset")
    for v in views:
        if not 0 <= v.index < n:
            raise BlackLittermanError(f"view index {v.index} out of range")
        if v.omega <= 0:
            raise BlackLittermanError("view variance must be positive")

    k = len(views)
    p = np.zeros((k, n))
    for row, v in enumerate(views):
        p[row, v.index] = 1.0
    q = np.array([v.q for v in views])
    omega = np.diag([v.omega for v in views])

    tau_sigma = tau * covariance
    middle = p @ tau_sigma @ p.T + omega
    adjustment = tau_sigma @ p.T @ np.linalg.solve(middle, q - p @ prior)
    return np.asarray(prior, dtype=float) + adjustment


def combine_views(views: list[View]) -> list[View]:
    """Merge several views on the same asset into one by precision weighting.

    Two independent absolute views q1 (var w1), q2 (var w2) on one asset are
    equivalent to a single view with the inverse-variance-weighted mean and
    variance 1/(1/w1 + 1/w2).
    """
    grouped: dict[int, list[View]] = {}
    for v in views:
        grouped.setdefault(v.index, []).append(v)
    merged: list[View] = []
    for index, group in sorted(grouped.items()):
        if len(group) == 1:
            merged.append(group[0])
            continue
        precision = sum(1.0 / v.omega for v in group)
        q = sum(v.q / v.omega for v in group) / precision
        merged.append(
            View(index=index, q=q, omega=1.0 / precision,
                 source="+".join(sorted({v.source for v in group})), confidence=float("nan"))
        )
    return merged
