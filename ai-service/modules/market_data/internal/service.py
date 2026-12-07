"""
Orchestration layer between router.py and the yfinance/cache internals.
This is where "check cache, refetch if stale" policy lives for both
OHLCV and fundamentals — router.py stays a thin HTTP layer.
"""
import logging
from datetime import date, timedelta

from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.market_data.internal import (
    cache_repository,
    fundamentals_repository,
    history_repository,
)
from modules.market_data.internal.fx import FX_TICKER, convert_bars_to_inr
from modules.market_data.internal.schemas import FundamentalsResponse, OHLCVResponse
from modules.market_data.internal.universe import USD_TICKERS
from modules.market_data.internal.yfinance_client import (
    fetch_fundamentals,
    fetch_ohlcv,
    fetch_ohlcv_range,
)

logger = logging.getLogger("quantai.market_data.service")


async def get_ohlcv_cached(db: AsyncIOMotorDatabase, ticker: str, years: int) -> OHLCVResponse:
    stale = await cache_repository.is_stale(db, ticker)

    if not stale:
        cached_bars = await cache_repository.get_cached_bars(db, ticker, years)
        if cached_bars:
            logger.info("OHLCV cache hit for %s (%d bars)", ticker, len(cached_bars))
            return OHLCVResponse(
                ticker=ticker, source="cache", bar_count=len(cached_bars), bars=cached_bars
            )

    logger.info("OHLCV cache miss/stale for %s — fetching live", ticker)
    live_bars = await fetch_ohlcv(ticker, years=years)
    await cache_repository.upsert_bars(db, ticker, live_bars)

    return OHLCVResponse(ticker=ticker, source="live", bar_count=len(live_bars), bars=live_bars)


# A cached window is "complete" if its first/last bar fall within this many calendar
# days of the requested edges (weekends and holidays make exact matches rare).
RANGE_EDGE_TOLERANCE_DAYS = 10
RANGE_FETCH_PADDING_DAYS = 14


async def get_ohlcv_range(
    db: AsyncIOMotorDatabase, ticker: str, start: date, end: date
) -> OHLCVResponse:
    """
    Daily bars for start <= date <= end, from the historical-window cache,
    fetching from yfinance (padded, so edge days are not missed) when the cache
    does not cover both edges. Historical bars are immutable, so a covered window
    is never refetched. Raises TickerFetchError if the source has no data at all.
    """
    if end < start:
        raise ValueError("end must not be before start")

    cached = await history_repository.get_bars_between(db, ticker, start, end)
    tolerance = timedelta(days=RANGE_EDGE_TOLERANCE_DAYS)
    if cached and cached[0].date <= start + tolerance and cached[-1].date >= end - tolerance:
        return OHLCVResponse(ticker=ticker, source="cache", bar_count=len(cached), bars=cached)

    pad = timedelta(days=RANGE_FETCH_PADDING_DAYS)
    live = await fetch_ohlcv_range(ticker, start - pad, end + pad)
    await history_repository.upsert_bars(db, ticker, live)
    window = [bar for bar in live if start <= bar.date <= end]
    return OHLCVResponse(ticker=ticker, source="live", bar_count=len(window), bars=window)


async def get_ohlcv_cached_inr(db: AsyncIOMotorDatabase, ticker: str, years: int) -> OHLCVResponse:
    """Like get_ohlcv_cached, but USD-listed assets are converted to rupees (see fx.py)."""
    response = await get_ohlcv_cached(db, ticker, years)
    if ticker not in USD_TICKERS:
        return response
    fx = await get_ohlcv_cached(db, FX_TICKER, years + 1)
    bars = convert_bars_to_inr(response.bars, fx.bars)
    return OHLCVResponse(ticker=ticker, source=response.source, bar_count=len(bars), bars=bars)


async def get_ohlcv_range_inr(
    db: AsyncIOMotorDatabase, ticker: str, start: date, end: date
) -> OHLCVResponse:
    """Like get_ohlcv_range, but USD-listed assets are converted to rupees (see fx.py)."""
    response = await get_ohlcv_range(db, ticker, start, end)
    if ticker not in USD_TICKERS:
        return response
    # Start the rate series earlier so the first bars have a prior rate to carry forward.
    fx = await get_ohlcv_range(db, FX_TICKER, start - timedelta(days=10), end)
    bars = convert_bars_to_inr(response.bars, fx.bars)
    return OHLCVResponse(ticker=ticker, source=response.source, bar_count=len(bars), bars=bars)


async def get_fundamentals_cached(db: AsyncIOMotorDatabase, ticker: str) -> FundamentalsResponse:
    """
    Cache-first read with a 7-day window. Same pattern as OHLCV but
    against fundamentals_repository instead of cache_repository.
    """
    cached = await fundamentals_repository.get_cached(db, ticker)

    if cached is not None:
        data, fetched_at = cached
        if not fundamentals_repository.is_stale(fetched_at):
            logger.info("Fundamentals cache hit for %s", ticker)
            return FundamentalsResponse(ticker=ticker, source="cache", data=data)

    logger.info("Fundamentals cache miss/stale for %s — fetching live", ticker)
    live_data = await fetch_fundamentals(ticker)
    await fundamentals_repository.upsert(db, ticker, live_data)

    return FundamentalsResponse(ticker=ticker, source="live", data=live_data)