"""
Public contract for the simulation module (Phase 5, Math).

Other modules and main.py import ONLY from here.

Exposes:
- `router`: POST /simulate.
- `simulate_portfolio`: the service function the Phase 6 what-if assistant calls to
  recompute real numbers after parsing a user's intent.
- `SimulationRequest` / `SimulationResponse`: its input and output contracts.
- `SimulationError`: invalid simulation inputs (a ValueError subclass).
"""
from modules.simulation.internal.monte_carlo import SimulationError
from modules.simulation.internal.router import router
from modules.simulation.internal.schemas import SimulationRequest, SimulationResponse
from modules.simulation.internal.service import simulate_portfolio

__all__ = ["router", "simulate_portfolio", "SimulationRequest", "SimulationResponse", "SimulationError"]
