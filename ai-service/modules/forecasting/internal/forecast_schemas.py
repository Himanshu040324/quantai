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
    # Machine-readable reason for the return source, for the UI to explain honestly.
    return_reason: Literal["meta_model_has_cv_skill", "no_demonstrated_skill_prior_mean"]
    volatility_annualised: float
    volatility_source: Literal["xgboost", "persistence"]
    # Typical absolute error of the volatility figure (annualised-vol units); None if unmeasured.
    volatility_typical_error: float | None = None
    # False for assets the exported models were not trained/validated on: same model, but no
    # measured-error claim until retraining.
    validated_on_asset: bool = True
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
    # Where the volatility verdict came from: "validation_split" or "walk_forward_override".
    xgb_vol_gate_source: str = "validation_split"
    # Walk-forward MAE of the served volatility model, in annualised-vol units
    # (0.068 = 6.8 vol points). None when the gate is closed.
    xgb_vol_typical_error: float | None = None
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
