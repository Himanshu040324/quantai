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
"""
from modules.optimization.internal.router import router
from modules.optimization.internal.service import ReturnAssumptions, get_return_assumptions

__all__ = ["router", "get_return_assumptions", "ReturnAssumptions"]
