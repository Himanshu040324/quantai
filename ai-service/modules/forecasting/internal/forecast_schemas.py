"""Pydantic models for POST /forecast (Step 4.7)."""
from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field


class ForecastComponents(BaseModel):
    """Every number that fed the headline forecast, for transparency."""

    lstm_return: float
    lstm_vol: float
    xgb_trend_proba: float
    meta_return: float
    xgb_vol: float
    persistence_vol: float


class TickerForecast(BaseModel):
    ticker: str
    as_of: dt.date
    horizon_days: int
    # 20-day LOG return forecast, plus the same figure annualised (x252/20).
    expected_return_20d: float
    expected_return_annualised: float
    return_interval_95: tuple[float, float]
    return_source: Literal["meta_model", "prior_mean"]
    volatility_annualised: float
    volatility_source: Literal["xgboost", "persistence"]
    components: ForecastComponents
    warnings: list[str] = Field(default_factory=list)


class TickerForecastResult(BaseModel):
    ticker: str
    status: Literal["ok", "failed"]
    forecast: TickerForecast | None = None
    error: str | None = None


class ModelInfo(BaseModel):
    format_version: int
    exported_at: str
    data_generated_at: str | None
    meta_has_skill: bool
    xgb_vol_beats_persistence: bool
    residual_std_20d: float
    prior_mean_return_20d: float
    note: str


class ForecastRequest(BaseModel):
    tickers: list[str] | None = None  # default: the whole universe
    years: int = Field(default=5, ge=2, le=10)


class ForecastResponse(BaseModel):
    model: ModelInfo
    results: list[TickerForecastResult]
    succeeded: int
    failed: int
