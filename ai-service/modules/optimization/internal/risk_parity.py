"""Equal-risk-contribution (risk parity) weights. Pure NumPy, no solver dependency.

Each asset's risk contribution w_i * (Sigma w)_i is equal. Long-only, fully invested and
deliberately UNCAPPED (the textbook baseline): it needs no expected returns at all, so it is a
clean comparison for optimizers that do.

Method: cyclical coordinate descent on the Spinu (2013) convex objective
    0.5 * w' Sigma w - sum_i b_i * log(w_i),   b_i = 1/n,
whose unique minimiser, rescaled to sum to one, is the equal-risk-contribution portfolio.
Each coordinate step solves a scalar quadratic in closed form, so the iteration is exact and stable.
"""
from __future__ import annotations

import numpy as np

MAX_ITERATIONS = 10_000
TOLERANCE = 1e-12


class RiskParityError(ValueError):
    """Raised when the covariance matrix cannot give a risk-parity portfolio."""


def risk_parity_weights(covariance: np.ndarray) -> np.ndarray:
    cov = np.asarray(covariance, dtype=float)
    n = cov.shape[0]
    if cov.shape != (n, n) or n == 0:
        raise RiskParityError(f"covariance must be square and non-empty, got {cov.shape}")
    diag = np.diag(cov)
    if (diag <= 0).any() or not np.isfinite(cov).all():
        raise RiskParityError("every asset needs a positive, finite variance")

    budget = np.full(n, 1.0 / n)
    w = 1.0 / np.sqrt(diag)
    w = w / w.sum()
    for _ in range(MAX_ITERATIONS):
        previous = w.copy()
        for i in range(n):
            c = cov[i] @ w - cov[i, i] * w[i]   # sum_{j != i} Sigma_ij w_j
            w[i] = (-c + np.sqrt(c * c + 4.0 * cov[i, i] * budget[i])) / (2.0 * cov[i, i])
        if np.max(np.abs(w - previous)) < TOLERANCE:
            break
    else:
        raise RiskParityError("risk parity did not converge")
    return w / w.sum()


def risk_contributions(weights: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Each asset's share of portfolio variance (sums to one)."""
    w = np.asarray(weights, dtype=float)
    contrib = w * (np.asarray(covariance, dtype=float) @ w)
    return contrib / contrib.sum()
