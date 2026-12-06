"""
Mongo persistence for sentiment.

Two collections:
- sentiment_headline_scores: one doc per (ticker, link) with FinBERT's
  probabilities. Headlines are scored once per model and never re-scored
  (inference is the expensive part); changing model_name re-scores.
- sentiment_scores: one doc per ticker holding the latest aggregate —
  this is what the API and the Black-Litterman step read at runtime.
"""
from datetime import datetime, timezone

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import ASCENDING, UpdateOne

from modules.sentiment.internal.schemas import (
    HeadlinePrediction,
    ScoredHeadline,
    TickerSentiment,
)

HEADLINES_COLLECTION = "sentiment_headline_scores"
AGGREGATE_COLLECTION = "sentiment_scores"


async def ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    await db[HEADLINES_COLLECTION].create_index(
        [("ticker", ASCENDING), ("link", ASCENDING), ("model_name", ASCENDING)], unique=True
    )
    await db[AGGREGATE_COLLECTION].create_index([("ticker", ASCENDING)], unique=True)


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
        {"ticker": sentiment.ticker}, sentiment.model_dump(), upsert=True
    )


async def get_aggregate(db: AsyncIOMotorDatabase, ticker: str) -> TickerSentiment | None:
    doc = await db[AGGREGATE_COLLECTION].find_one({"ticker": ticker}, projection={"_id": 0})
    return TickerSentiment(**doc) if doc else None


async def get_all_aggregates(db: AsyncIOMotorDatabase) -> list[TickerSentiment]:
    docs = await db[AGGREGATE_COLLECTION].find({}, projection={"_id": 0}).sort("ticker", 1).to_list(
        length=None
    )
    return [TickerSentiment(**d) for d in docs]
