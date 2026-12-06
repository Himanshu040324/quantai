"""
Score cached headlines with FinBERT and store per-stock sentiment in Mongo
(Step 4.5). Run offline / from the news refresh job, never at request time.

From ai-service/:
    pip install -r requirements-ml.txt            # torch + transformers (once)
    python -m scripts.score_sentiment             # score whatever news is cached
    python -m scripts.score_sentiment --refresh-news
    python -m scripts.score_sentiment --tickers NVDA TCS.NS

Already-scored headlines are skipped, so re-running is cheap.
"""
from __future__ import annotations

import argparse
import asyncio
import logging

from modules.news import NEWS_UNIVERSE, get_news_cached
from modules.sentiment import FinBertScorer, score_ticker
from shared.db.connection import close_mongo_connection, connect_to_mongo, get_database

logger = logging.getLogger("quantai.sentiment.script")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tickers", nargs="*", default=list(NEWS_UNIVERSE))
    p.add_argument(
        "--refresh-news",
        action="store_true",
        help="refresh headlines via the news module (cache-aware) before scoring",
    )
    return p.parse_args()


async def _run(tickers: list[str], refresh_news: bool) -> None:
    from modules.sentiment import ensure_indexes

    await connect_to_mongo()
    try:
        db = get_database()
        await ensure_indexes(db)
        scorer = FinBertScorer()
        print(f"{'ticker':<14}{'score':>8}{'raw':>8}{'n':>5}{'pos':>5}{'neg':>5}{'neu':>5}  note")
        for ticker in tickers:
            ticker = ticker.upper()
            if refresh_news:
                try:
                    await get_news_cached(db, ticker)
                except Exception as exc:  # one bad feed must not stop the run
                    logger.warning("news refresh failed for %s: %s", ticker, exc)
            s = await score_ticker(db, ticker, scorer)
            score = "n/a" if s.score is None else f"{s.score:+.3f}"
            raw = "n/a" if s.raw_mean is None else f"{s.raw_mean:+.3f}"
            note = "LOW SAMPLE" if s.low_sample else ""
            print(
                f"{ticker:<14}{score:>8}{raw:>8}{s.n_headlines:>5}"
                f"{s.n_positive:>5}{s.n_negative:>5}{s.n_neutral:>5}  {note}"
            )
    finally:
        await close_mongo_connection()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    asyncio.run(_run(args.tickers, args.refresh_news))


if __name__ == "__main__":
    main()
