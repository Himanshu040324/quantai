"""FastAPI routes for the explainability module (Phase 6, Gen AI).
- POST /explain/allocation: "why was this asset weighted X%?"
- POST /chat/what-if: parse a free-form what-if, recompute with Monte Carlo, narrate.
"""
from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import ValidationError

from modules.explainability.internal.llm_client import LlmClient, LlmUnavailableError, get_llm_client
from modules.explainability.internal.schemas import (
    ExplainAllocationRequest,
    ExplainAllocationResponse,
    WhatIfRequest,
    WhatIfResponse,
)
from modules.explainability.internal.service import answer_what_if, explain_allocation
from modules.optimization import OptimizationError
from modules.simulation import SimulationError
from shared.db.connection import get_database

router = APIRouter(tags=["explainability"])


@router.post("/explain/allocation", response_model=ExplainAllocationResponse)
async def explain(
    request: ExplainAllocationRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
    llm: LlmClient = Depends(get_llm_client),
) -> ExplainAllocationResponse:
    try:
        return await explain_allocation(db, llm, request)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except OptimizationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/chat/what-if", response_model=WhatIfResponse)
async def what_if(
    request: WhatIfRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
    llm: LlmClient = Depends(get_llm_client),
) -> WhatIfResponse:
    try:
        return await answer_what_if(db, llm, request)
    except LlmUnavailableError as exc:
        raise HTTPException(status_code=503, detail=f"Assistant unavailable: {exc}") from exc
    except (SimulationError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
