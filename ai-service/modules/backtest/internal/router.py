"""FastAPI routes for the backtest module.
- POST /backtest: walk-forward comparison of the platform allocation versus benchmarks.
- GET /backtest/study: the saved sensitivity/ablation/robustness study (read-only).
"""
from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.backtest.internal.engine import BacktestError
from modules.backtest.internal.schemas import BacktestRequest, BacktestResponse
from modules.backtest.internal.service import run_backtest
from modules.backtest.internal.study_report import StudyReportMissing, load_study_report
from shared.db.connection import get_database

router = APIRouter(prefix="/backtest", tags=["backtest"])


@router.post("", response_model=BacktestResponse)
async def backtest(
    request: BacktestRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> BacktestResponse:
    try:
        return await run_backtest(db, request)
    except BacktestError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/study")
async def backtest_study() -> dict:
    """The offline robustness study, served unchanged (computing it takes minutes)."""
    try:
        return load_study_report()
    except StudyReportMissing as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
