"""FastAPI routes for the simulation module.
- POST /simulate: Monte Carlo wealth distribution + historical stress tests.
"""
from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.simulation.internal.monte_carlo import SimulationError
from modules.simulation.internal.schemas import SimulationRequest, SimulationResponse
from modules.simulation.internal.service import simulate_portfolio
from shared.db.connection import get_database

router = APIRouter(prefix="/simulate", tags=["simulation"])


@router.post("", response_model=SimulationResponse)
async def simulate(
    request: SimulationRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> SimulationResponse:
    try:
        return await simulate_portfolio(db, request)
    except SimulationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
