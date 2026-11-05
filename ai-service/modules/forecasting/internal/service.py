"""Orchestration: pull cached bars through market_data's public contract and
assemble the training bundle. router.py (added later) stays a thin HTTP layer.
"""

from __future__ import annotations

import logging

import pandas as pd
from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.forecasting.internal.bundle import TrainingBundle, assemble_training_bundle
from modules.forecasting.internal.loader import bars_to_price_frame
from modules.market_data import TICKER_UNIVERSE, get_ohlcv_cached

logger = logging.getLogger("quantai.forecasting.service")


async def load_price_frames(
    db: AsyncIOMotorDatabase, years: int
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Fetch every universe ticker; a failed fetch is reported, not fatal."""
    frames: dict[str, pd.DataFrame] = {}
    failures: dict[str, str] = {}

    for ticker in TICKER_UNIVERSE:
        try:
            response = await get_ohlcv_cached(db, ticker, years)
        except Exception as exc:  # noqa: BLE001 - one bad ticker must not abort the run
            logger.exception("OHLCV load failed for %s", ticker)
            failures[ticker] = f"fetch failed: {exc}"
            continue

        frames[ticker] = bars_to_price_frame(response.bars)
        logger.info(
            "Loaded %d bars for %s (source=%s)",
            response.bar_count,
            ticker,
            response.source,
        )

    return frames, failures


async def build_training_bundle(
    db: AsyncIOMotorDatabase, years: int = 5
) -> TrainingBundle:
    frames, failures = await load_price_frames(db, years)
    return assemble_training_bundle(frames, failures)