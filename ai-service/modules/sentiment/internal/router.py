"""
Read-only sentiment routes. Scores are produced offline by
scripts/score_sentiment.py and read here from Mongo, so this router never
needs torch/transformers (512 MB free-tier RAM cap).
"""
from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.news import NEWS_UNIVERSE
from modules.sentiment.internal import cache_repository
from modules.sentiment.internal.schemas import (
    HeadlinesResponse,
    SentimentHistoryResponse,
    SentimentUniverseResponse,
    TickerSentiment,
)
from shared.db.connection import get_database

router = APIRouter(prefix="/sentiment", tags=["sentiment"])


@router.get("/health")
async def sentiment_health():
    return {"module": "sentiment", "status": "ok", "universe_size": len(NEWS_UNIVERSE)}


@router.get("", response_model=SentimentUniverseResponse)
async def get_all_sentiment(db: AsyncIOMotorDatabase = Depends(get_database)):
    """Latest stored sentiment for every scored ticker."""
    results = await cache_repository.get_all_aggregates(db)
    return SentimentUniverseResponse(count=len(results), results=results)


@router.get("/{ticker}/history", response_model=SentimentHistoryResponse)
async def get_ticker_sentiment_history(
    ticker: str, db: AsyncIOMotorDatabase = Depends(get_database)
):
    """Dated daily snapshots, oldest first (empty until the scorer has run on several days)."""
    ticker = ticker.upper()
    if ticker not in NEWS_UNIVERSE:
        raise HTTPException(status_code=400, detail=f"'{ticker}' is not in the supported universe")
    snapshots = await cache_repository.get_history(db, ticker)
    return SentimentHistoryResponse(ticker=ticker, count=len(snapshots), snapshots=snapshots)


@router.get("/{ticker}/headlines", response_model=HeadlinesResponse)
async def get_ticker_headlines(
    ticker: str, limit: int = 15, db: AsyncIOMotorDatabase = Depends(get_database)
):
    """The newest scored headlines behind a ticker's sentiment, with FinBERT's label for each."""
    ticker = ticker.upper()
    if ticker not in NEWS_UNIVERSE:
        raise HTTPException(status_code=400, detail=f"'{ticker}' is not in the supported universe")
    aggregate = await cache_repository.get_aggregate(db, ticker)
    if aggregate is None:
        raise HTTPException(
            status_code=404,
            detail=f"No sentiment stored for {ticker}. Run: python -m scripts.score_sentiment",
        )
    limit = max(1, min(limit, 50))
    headlines = await cache_repository.get_recent_headline_scores(
        db, ticker, aggregate.model_name, aggregate.window_days, limit
    )
    return HeadlinesResponse(
        ticker=ticker, model_name=aggregate.model_name, count=len(headlines), headlines=headlines
    )


@router.get("/{ticker}", response_model=TickerSentiment)
async def get_ticker_sentiment(ticker: str, db: AsyncIOMotorDatabase = Depends(get_database)):
    ticker = ticker.upper()
    if ticker not in NEWS_UNIVERSE:
        raise HTTPException(status_code=400, detail=f"'{ticker}' is not in the supported universe")
    result = await cache_repository.get_aggregate(db, ticker)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"No sentiment stored for {ticker}. Run: python -m scripts.score_sentiment",
        )
    return result
