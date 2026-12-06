"""
Public contract for the sentiment module (Phase 4, Step 4.5 — ML, inference only).

Other modules and main.py should import ONLY from here.

Exposes:
- `router`: read-only FastAPI routes over stored sentiment scores.
- `score_ticker`: headlines -> FinBERT -> stored aggregate (offline use).
- `get_ticker_sentiment_score`: the stored aggregate for one ticker
  (consumed by the Black-Litterman step, 4.8).
- `ensure_indexes`: Mongo index setup for main.py's lifespan.
- `TickerSentiment`, `FinBertScorer`: types used by callers/scripts.
"""
from modules.sentiment.internal.cache_repository import (
    ensure_indexes,
    get_aggregate as get_ticker_sentiment_score,
)
from modules.sentiment.internal.finbert_scorer import FinBertScorer
from modules.sentiment.internal.router import router
from modules.sentiment.internal.schemas import TickerSentiment
from modules.sentiment.internal.service import score_ticker

__all__ = [
    "router",
    "score_ticker",
    "get_ticker_sentiment_score",
    "ensure_indexes",
    "TickerSentiment",
    "FinBertScorer",
]
