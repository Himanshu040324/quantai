"""Async orchestration for /forecast: cached prices -> inference."""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.forecasting.internal.forecast_schemas import (
    ForecastResponse,
    TickerForecast,
    TickerForecastResult,
)
from modules.forecasting.internal.inference import (
    ForecastModels,
    forecast_from_prices,
    load_models,
)
from modules.forecasting.internal.loader import bars_to_price_frame
from modules.forecasting.internal.serving_config import DEFAULT_MODELS_DIR
from modules.market_data import ML_TRAINED_TICKERS, TICKER_UNIVERSE, get_ohlcv_cached
from shared.config import get_settings

logger = logging.getLogger("quantai.forecasting.forecast")


def resolve_models_dir() -> Path:
    override = get_settings().models_dir
    return Path(override) if override else DEFAULT_MODELS_DIR


@lru_cache(maxsize=1)
def get_models() -> ForecastModels:
    """Loaded once per process; raises ModelLoadError if artifacts are bad."""
    return load_models(resolve_models_dir())


async def forecast_tickers(
    db: AsyncIOMotorDatabase,
    tickers: list[str] | None,
    years: int,
    models: ForecastModels,
) -> ForecastResponse:
    selected = [t.upper() for t in tickers] if tickers else list(TICKER_UNIVERSE)
    results: list[TickerForecastResult] = []

    for ticker in selected:
        try:
            response = await get_ohlcv_cached(db, ticker, years)
            forecast: TickerForecast = forecast_from_prices(
                models, ticker, bars_to_price_frame(response.bars)
            )
            if ticker not in ML_TRAINED_TICKERS:
                forecast = forecast.model_copy(
                    update={
                        "validated_on_asset": False,
                        "volatility_typical_error": None,
                        "warnings": forecast.warnings
                        + [
                            "Unvalidated: the models were trained and tested on other assets, so "
                            "no measured error is claimed for this one until retraining."
                        ],
                    }
                )
            results.append(TickerForecastResult(ticker=ticker, status="ok", forecast=forecast))
        except Exception as exc:  # noqa: BLE001 - one bad ticker must not fail the batch
            logger.warning("forecast failed for %s: %s", ticker, exc)
            results.append(TickerForecastResult(ticker=ticker, status="failed", error=str(exc)))

    ok = sum(1 for r in results if r.status == "ok")
    return ForecastResponse(
        model=models.info(), results=results, succeeded=ok, failed=len(results) - ok
    )
