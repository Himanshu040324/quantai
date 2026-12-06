"""
Mongo persistence for sentiment.

Two collections:
- sentiment_headline_scores: one doc per (ticker, link) with FinBERT's
  probabilities. Headlines are scored once per model and never re-scored
  (inference is the expensive part); changing model_name re-scores.
- sentiment_scores: one doc per ticker holding the latest aggregate —
  this is what the API and the Black-Litterman step read at runtime.
"""
from datetime import datetime, timedelta, timezone

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import ASCENDING, UpdateOne

from modules.sentiment.internal.schemas import (
    HeadlinePrediction,
    HeadlineScore,
    ScoredHeadline,
    TickerSentiment,
)

HEADLINES_COLLECTION = "sentiment_headline_scores"
AGGREGATE_COLLECTION = "sentiment_scores"
# One immutable snapshot per (ticker, model, UTC day). Sentiment cannot be
# validated today (about 30 days of headlines), so we start recording a dated
# history now: it is the only way a future evaluation against returns is possible.
HISTORY_COLLECTION = "sentiment_history"
_STORED_EXCLUDE = {"age_days", "stale"}  # computed at read time


async def ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    await db[HEADLINES_COLLECTION].create_index(
        [("ticker", ASCENDING), ("link", ASCENDING), ("model_name", ASCENDING)], unique=True
    )
    await db[AGGREGATE_COLLECTION].create_index([("ticker", ASCENDING)], unique=True)
    await db[HISTORY_COLLECTION].create_index(
        [("ticker", ASCENDING), ("model_name", ASCENDING), ("snapshot_date", ASCENDING)],
        unique=True,
    )


async def get_scored_headlines(
    db: AsyncIOMotorDatabase, ticker: str, model_name: str
) -> dict[str, ScoredHeadline]:
    """All stored predictions for a ticker/model, keyed by link."""
    docs = await db[HEADLINES_COLLECTION].find(
        {"ticker": ticker, "model_name": model_name}
    ).to_list(length=None)
    return {
        d["link"]: ScoredHeadline(
            title=d["title"],
            link=d["link"],
            published_at=d["published_at"],
            prediction=HeadlinePrediction(
                positive=d["p_positive"], negative=d["p_negative"], neutral=d["p_neutral"]
            ),
        )
        for d in docs
    }


async def upsert_scored_headlines(
    db: AsyncIOMotorDatabase, ticker: str, model_name: str, scored: list[ScoredHeadline]
) -> int:
    if not scored:
        return 0
    now = datetime.now(timezone.utc)
    ops = [
        UpdateOne(
            {"ticker": ticker, "link": s.link, "model_name": model_name},
            {
                "$set": {
                    "title": s.title,
                    "published_at": s.published_at,
                    "p_positive": s.prediction.positive,
                    "p_negative": s.prediction.negative,
                    "p_neutral": s.prediction.neutral,
                    "label": s.prediction.label,
                    "scored_at": now,
                }
            },
            upsert=True,
        )
        for s in scored
    ]
    result = await db[HEADLINES_COLLECTION].bulk_write(ops, ordered=False)
    return result.upserted_count + result.modified_count


async def save_aggregate(db: AsyncIOMotorDatabase, sentiment: TickerSentiment) -> None:
    await db[AGGREGATE_COLLECTION].replace_one(
        {"ticker": sentiment.ticker}, sentiment.model_dump(exclude=_STORED_EXCLUDE), upsert=True
    )


async def append_history(db: AsyncIOMotorDatabase, sentiment: TickerSentiment) -> None:
    """Record today's snapshot; re-running the same day overwrites that day's row."""
    as_of = sentiment.as_of if sentiment.as_of.tzinfo else sentiment.as_of.replace(tzinfo=timezone.utc)
    day = as_of.astimezone(timezone.utc).strftime("%Y-%m-%d")
    await db[HISTORY_COLLECTION].replace_one(
        {"ticker": sentiment.ticker, "model_name": sentiment.model_name, "snapshot_date": day},
        {**sentiment.model_dump(exclude=_STORED_EXCLUDE), "snapshot_date": day},
        upsert=True,
    )


async def get_history(
    db: AsyncIOMotorDatabase, ticker: str, limit: int = 365
) -> list[TickerSentiment]:
    docs = await db[HISTORY_COLLECTION].find(
        {"ticker": ticker}, projection={"_id": 0, "snapshot_date": 0}
    ).sort("as_of", -1).limit(limit).to_list(length=None)
    return [TickerSentiment(**d) for d in reversed(docs)]


async def get_aggregate(db: AsyncIOMotorDatabase, ticker: str) -> TickerSentiment | None:
    doc = await db[AGGREGATE_COLLECTION].find_one({"ticker": ticker}, projection={"_id": 0})
    return TickerSentiment(**doc) if doc else None


async def get_all_aggregates(db: AsyncIOMotorDatabase) -> list[TickerSentiment]:
    docs = await db[AGGREGATE_COLLECTION].find({}, projection={"_id": 0}).sort("ticker", 1).to_list(
        length=None
    )
    return [TickerSentiment(**d) for d in docs]


async def get_recent_headline_scores(
    db: AsyncIOMotorDatabase, ticker: str, model_name: str, window_days: int, limit: int
) -> list[HeadlineScore]:
    """Newest-first scored headlines inside the aggregation window."""
    since = datetime.now(timezone.utc) - timedelta(days=window_days)
    docs = (
        await db[HEADLINES_COLLECTION]
        .find({"ticker": ticker, "model_name": model_name, "published_at": {"$gte": since}})
        .sort("published_at", -1)
        .limit(limit)
        .to_list(length=None)
    )
    return [
        HeadlineScore(
            title=d["title"],
            link=d["link"],
            published_at=d["published_at"],
            label=d["label"],
            score=round(d["p_positive"] - d["p_negative"], 4),
        )
        for d in docs
    ]
