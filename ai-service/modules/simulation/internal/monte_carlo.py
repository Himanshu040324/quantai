"""
Monte Carlo wealth simulation - pure NumPy, no I/O. Math, not ML: nothing here is learned.

Model
-----
Asset monthly log returns are jointly normal:  r = mu_log * dt + L z sqrt(dt),
with z ~ N(0, I) and L the Cholesky factor of the annual covariance, so the cross-asset
correlation structure is preserved. The expected-return input is ARITHMETIC (a
Black-Litterman posterior), so the log drift is  mu_log = m - 0.5 * sigma^2  (Ito/lognormal
correction); otherwise the simulated mean would sit above the stated expectation.

The portfolio is rebalanced to its target weights every month; the month's portfolio return
is  sum_i w_i (exp(r_i) - 1).  Contributions arrive at the END of each month, after that
month's return.  Wealth(t+1) = Wealth(t) * (1 + R_t) + contribution.

Memory: paths are advanced one month at a time and only the percentile bands are kept, so a
50-year / 50,000-path run never materialises a paths x months matrix.
"""
from dataclasses import dataclass

import numpy as np

from modules.simulation.internal.constants import (
    BAND_PERCENTILES,
    MONTHS_PER_YEAR,
    WEIGHT_SUM_TOLERANCE,
)


class SimulationError(ValueError):
    """Invalid simulation inputs."""


@dataclass(frozen=True)
class SimulationResult:
    bands: np.ndarray  # (horizon_months + 1, len(BAND_PERCENTILES)), rounded to minor units
    terminal: np.ndarray  # (n_paths,) final wealth rounded to minor units
    total_contributed: int  # initial + all monthly contributions, minor units


def covariance_factor(covariance: np.ndarray) -> np.ndarray:
    """L with L @ L.T == covariance. Falls back to an eigenvalue-clipped factor when the
    sample covariance is not numerically positive definite."""
    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
        return vectors * np.sqrt(np.clip(values, 0.0, None))


def _validate(
    weights: np.ndarray,
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    initial_amount: int,
    monthly_contribution: int,
    horizon_months: int,
    n_paths: int,
) -> None:
    n = len(weights)
    if n == 0 or expected_returns.shape != (n,) or covariance.shape != (n, n):
        raise SimulationError("weights, expected_returns and covariance shapes do not match")
    if (weights < -1e-9).any() or abs(weights.sum() - 1.0) > WEIGHT_SUM_TOLERANCE:
        raise SimulationError("weights must be non-negative and sum to 1")
    if not np.allclose(covariance, covariance.T, atol=1e-10):
        raise SimulationError("covariance must be symmetric")
    if initial_amount < 0 or monthly_contribution < 0:
        raise SimulationError("amounts must be non-negative")
    if initial_amount + monthly_contribution * horizon_months <= 0:
        raise SimulationError("nothing is invested: initial amount and contributions are zero")
    if horizon_months < 1 or n_paths < 1:
        raise SimulationError("horizon_months and n_paths must be positive")


def simulate_wealth(
    weights: np.ndarray,
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    initial_amount: int,
    monthly_contribution: int,
    horizon_months: int,
    n_paths: int,
    seed: int,
) -> SimulationResult:
    """Simulate wealth paths. Same inputs and seed always give the same output."""
    weights = np.asarray(weights, dtype=float)
    expected_returns = np.asarray(expected_returns, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    _validate(
        weights, expected_returns, covariance,
        initial_amount, monthly_contribution, horizon_months, n_paths,
    )

    dt = 1.0 / MONTHS_PER_YEAR
    drift = (expected_returns - 0.5 * np.diag(covariance)) * dt
    factor = covariance_factor(covariance) * np.sqrt(dt)

    rng = np.random.default_rng(seed)
    wealth = np.full(n_paths, float(initial_amount))
    bands = np.empty((horizon_months + 1, len(BAND_PERCENTILES)))
    bands[0] = initial_amount

    for month in range(1, horizon_months + 1):
        shocks = rng.standard_normal((n_paths, len(weights)))
        log_returns = drift + shocks @ factor.T
        portfolio_return = np.expm1(log_returns) @ weights
        wealth = wealth * (1.0 + portfolio_return) + monthly_contribution
        bands[month] = np.percentile(wealth, BAND_PERCENTILES)

    return SimulationResult(
        bands=np.rint(bands),
        terminal=np.rint(wealth),
        total_contributed=int(initial_amount + monthly_contribution * horizon_months),
    )


def probability_at_least(terminal: np.ndarray, threshold: int) -> float:
    return float(np.mean(terminal >= threshold))


def probability_below(terminal: np.ndarray, threshold: int) -> float:
    return float(np.mean(terminal < threshold))
