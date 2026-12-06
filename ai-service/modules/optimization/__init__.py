"""
Public contract for the optimization module.

Other modules and main.py should import ONLY from here - never reach
into modules.optimization.internal.* directly.

Exposes:
- `router`: the /optimize/* HTTP endpoints.
- `get_return_assumptions`: Black-Litterman posterior expected returns plus the
  covariance matrix for the aligned ticker universe. This is the single source of
  return/risk assumptions for downstream Math modules (simulation).
- `ReturnAssumptions`: the dataclass it returns.
- `compute_black_litterman_allocation`: the Black-Litterman allocation with its views and
  weight shifts (the explainability module narrates these numbers).
- `MAX_SINGLE_ASSET_WEIGHT`: the per-asset cap, so callers can tell when it is binding.
- `point_in_time_weights`: the same allocation logic evaluated on a past date using only data
  available then (the backtest module's walk-forward hook).
- `OptimizationError`: raised when the solver cannot find a feasible allocation.
"""
from modules.optimization.internal.constants import MAX_SINGLE_ASSET_WEIGHT
from modules.optimization.internal.router import router
from modules.optimization.internal.solver import OptimizationError
from modules.optimization.internal.service import (
    ReturnAssumptions,
    compute_black_litterman_allocation,
    get_return_assumptions,
    point_in_time_weights,
)

__all__ = [
    "router",
    "get_return_assumptions",
    "ReturnAssumptions",
    "compute_black_litterman_allocation",
    "MAX_SINGLE_ASSET_WEIGHT",
    "OptimizationError",
    "point_in_time_weights",
]
