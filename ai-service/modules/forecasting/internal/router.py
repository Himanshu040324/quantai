"""
FastAPI routes for the forecasting module.
- GET /forecasting/dataset/summary: Step 4.2 diagnostic. Shows what the
  training pipeline sees (tickers, split boundaries, exclusions) without
  returning the dataset itself.
"""
from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.forecasting.internal.schemas import DatasetSummaryResponse
from modules.forecasting.internal.service import build_training_bundle
from shared.db.connection import get_database

router = APIRouter(prefix="/forecasting", tags=["forecasting"])


@router.get("/dataset/summary", response_model=DatasetSummaryResponse)
async def get_dataset_summary(
    years: int = 5,
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> DatasetSummaryResponse:
    try:
        bundle = await build_training_bundle(db, years)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return DatasetSummaryResponse.from_bundle(bundle, years)