"""
Mongo persistence for HISTORICAL price windows (stress-test replays).

Deliberately a separate collection from price_cache: that one is a rolling
"recent N years" cache with a 24h staleness rule keyed on the latest fetched_at
per ticker. Writing 2008 bars into it would reset that clock and make the
recent data look fresh when it is not. Historical bars never change, so this
collection has no staleness rule at all.

Document shape (one per ticker+date): {ticker, date: "YYYY-MM-DD", open, high,
low, close, adj_close, volume, fetched_at}. Unique index on (ticker, date)
makes upserts idempotent.
"""
from datetime import date, datetime, timezone

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import ASCENDING, UpdateOne

from modules.market_data.internal.schemas import OHLCVBar

COLLECTION_NAME = "price_history"


async def ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    await db[COLLECTION_NAME].create_index(
        [("ticker", ASCENDING), ("date", ASCENDING)], unique=True
    )


async def upsert_bars(db: AsyncIOMotorDatabase, ticker: str, bars: list[OHLCVBar]) -> int:
    if not bars:
        return 0
    now = datetime.now(timezone.utc)
    operations = [
        UpdateOne(
            {"ticker": ticker, "date": bar.date.isoformat()},
            {
                "$set": {
                    "ticker": ticker,
                    "date": bar.date.isoformat(),
                    "open": bar.open,
                    "high": bar.high,
                    "low": bar.low,
                    "close": bar.close,
                    "adj_close": bar.adj_close,
                    "volume": bar.volume,
                    "fetched_at": now,
                }
            },
            upsert=True,
        )
        for bar in bars
    ]
    result = await db[COLLECTION_NAME].bulk_write(operations, ordered=False)
    return result.upserted_count + result.modified_count


async def get_bars_between(
    db: AsyncIOMotorDatabase, ticker: str, start: date, end: date
) -> list[OHLCVBar]:
    """Bars with start <= date <= end (both inclusive), ascending."""
    cursor = (
        db[COLLECTION_NAME]
        .find({"ticker": ticker, "date": {"$gte": start.isoformat(), "$lte": end.isoformat()}})
        .sort("date", ASCENDING)
    )
    docs = await cursor.to_list(length=None)
    return [
        OHLCVBar(
            date=doc["date"],
            open=doc["open"],
            high=doc["high"],
            low=doc["low"],
            close=doc["close"],
            adj_close=doc["adj_close"],
            volume=doc["volume"],
        )
        for doc in docs
    ]
