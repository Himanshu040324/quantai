"""POST /forecast and GET /forecast/model (Step 4.7)."""
from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.forecasting.internal.forecast_schemas import (
    ForecastRequest,
    ForecastResponse,
    ModelInfo,
)
from modules.forecasting.internal.forecast_service import forecast_tickers, get_models
from modules.forecasting.internal.inference import ModelLoadError
from modules.market_data import TICKER_UNIVERSE
from shared.db.connection import get_database

router = APIRouter(prefix="/forecast", tags=["forecast"])


def _models():
    try:
        return get_models()
    except ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=f"forecast models unavailable: {exc}") from exc


@router.get("/model", response_model=ModelInfo)
async def model_info() -> ModelInfo:
    """Which artifacts are loaded and whether the honesty gates are active."""
    return _models().info()


@router.post("", response_model=ForecastResponse)
async def forecast(
    request: ForecastRequest, db: AsyncIOMotorDatabase = Depends(get_database)
) -> ForecastResponse:
    if request.tickers:
        unknown = sorted({t.upper() for t in request.tickers} - set(TICKER_UNIVERSE))
        if unknown:
            raise HTTPException(status_code=400, detail=f"unsupported tickers: {unknown}")
    return await forecast_tickers(db, request.tickers, request.years, _models())
