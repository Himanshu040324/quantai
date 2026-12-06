"""
Orchestration: cached headlines -> FinBERT (only for unseen ones) ->
stored per-headline scores -> aggregate -> stored per-ticker score.

Never fetches news itself (that is the news module's refresh job) and
never runs at request time: the router only reads stored aggregates.
"""
import logging

from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.news import get_cached_headlines
from modules.sentiment.internal import cache_repository
from modules.sentiment.internal.aggregation import aggregate, clean_headline
from modules.sentiment.internal.finbert_scorer import HeadlineScorer
from modules.sentiment.internal.schemas import ScoredHeadline, TickerSentiment

logger = logging.getLogger("quantai.sentiment.service")


async def score_ticker(
    db: AsyncIOMotorDatabase, ticker: str, scorer: HeadlineScorer
) -> TickerSentiment:
    items = await get_cached_headlines(db, ticker)
    already = await cache_repository.get_scored_headlines(db, ticker, scorer.model_name)

    new_items = [i for i in items if i.link not in already]
    if new_items:
        texts = [clean_headline(i.title, i.source) for i in new_items]
        predictions = scorer.score(texts)
        if len(predictions) != len(texts):
            raise RuntimeError(
                f"scorer returned {len(predictions)} predictions for {len(texts)} headlines"
            )
        fresh = [
            ScoredHeadline(
                title=text, link=item.link, published_at=item.published_at, prediction=pred
            )
            for item, text, pred in zip(new_items, texts, predictions)
        ]
        await cache_repository.upsert_scored_headlines(db, ticker, scorer.model_name, fresh)
        already.update({s.link: s for s in fresh})
    logger.info("%s: %d cached headlines, %d newly scored", ticker, len(items), len(new_items))

    # The news cache's 30-day window is the source of truth for what counts;
    # stored scores for headlines that have aged out are ignored.
    in_window = [already[i.link] for i in items if i.link in already]
    sentiment = aggregate(ticker, in_window, model_name=scorer.model_name)
    await cache_repository.save_aggregate(db, sentiment)
    await cache_repository.append_history(db, sentiment)
    return sentiment
