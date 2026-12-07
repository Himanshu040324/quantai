"""Ridge and ElasticNet in plain NumPy for the ML study (no scikit-learn dependency).

Both fit  y ~ intercept + x @ w  with features that the caller has already standardised
(zero mean, unit variance on the fit rows). The intercept is never penalised.

Objectives
----------
Ridge:       ||y - Xw||^2 + alpha * ||w||^2
ElasticNet:  (1 / 2n) ||y - Xw||^2 + alpha * ( l1 * ||w||_1 + (1 - l1) / 2 * ||w||^2 )

With l1 = 0 the ElasticNet equals Ridge with penalty n * alpha, which the tests use as a check.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class LinearModel:
    weights: np.ndarray
    intercept: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float) @ self.weights + self.intercept


def _check(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("x must be (n, p) and y must be (n,) with matching n")
    if x.shape[0] < 2:
        raise ValueError("need at least 2 rows")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("x and y must be finite")
    return x, y


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> LinearModel:
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    x, y = _check(x, y)
    x_mean, y_mean = x.mean(axis=0), float(y.mean())
    xc, yc = x - x_mean, y - y_mean
    gram = xc.T @ xc + alpha * np.eye(x.shape[1])
    w = np.linalg.solve(gram, xc.T @ yc)
    return LinearModel(weights=w, intercept=y_mean - float(x_mean @ w))


def _soft_threshold(value: float, threshold: float) -> float:
    if value > threshold:
        return value - threshold
    if value < -threshold:
        return value + threshold
    return 0.0


def elastic_net_fit(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
    l1_ratio: float = 0.5,
    max_sweeps: int = 1000,
    tol: float = 1e-10,
) -> LinearModel:
    """Cyclic coordinate descent (the standard algorithm for this objective)."""
    if alpha < 0 or not (0.0 <= l1_ratio <= 1.0):
        raise ValueError("alpha must be >= 0 and l1_ratio in [0, 1]")
    x, y = _check(x, y)
    n, p = x.shape
    x_mean, y_mean = x.mean(axis=0), float(y.mean())
    xc, yc = x - x_mean, y - y_mean
    col_sq = (xc**2).sum(axis=0) / n          # z_j
    w = np.zeros(p)
    resid = yc.copy()
    l1, l2 = alpha * l1_ratio, alpha * (1.0 - l1_ratio)

    for _ in range(max_sweeps):
        biggest = 0.0
        for j in range(p):
            if col_sq[j] == 0.0:
                continue
            rho = float(xc[:, j] @ resid) / n + col_sq[j] * w[j]
            new = _soft_threshold(rho, l1) / (col_sq[j] + l2)
            delta = new - w[j]
            if delta != 0.0:
                resid -= xc[:, j] * delta
                w[j] = new
                biggest = max(biggest, abs(delta))
        if biggest < tol:
            break
    return LinearModel(weights=w, intercept=y_mean - float(x_mean @ w))


def select_by_validation(
    fit_fn: Callable[[float], LinearModel],
    grid: Sequence[float],
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[LinearModel, float]:
    """Fit once per penalty in `grid`; keep the one with the lowest validation MSE.

    Ties go to the larger penalty (the simpler model). Returns (model, chosen penalty).
    """
    if not len(grid):
        raise ValueError("grid must not be empty")
    y_val = np.asarray(y_val, dtype=float)
    best: tuple[float, float, LinearModel] | None = None
    for alpha in grid:
        model = fit_fn(alpha)
        mse = float(np.mean((y_val - model.predict(x_val)) ** 2))
        key = (mse, -alpha)
        if best is None or key < (best[0], -best[1]):
            best = (mse, alpha, model)
    assert best is not None
    return best[2], best[1]
