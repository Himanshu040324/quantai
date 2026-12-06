"""
Public contract for the news module.
Other modules and main.py should import ONLY from here — never reach
into modules.news.internal.* directly.

Exposes:
- `router`: FastAPI router.
- `get_news_cached`: cache-first-then-live headline fetch (may hit the network).
- `get_cached_headlines`: read-only view of the cached 30-day window
  (never hits the network); used by the sentiment module.
- `NewsItem`: the headline type both of the above return.
- `NEWS_UNIVERSE`: the supported tickers (those with a news mapping).
"""
from modules.news.internal.cache_repository import get_cached_items as get_cached_headlines
from modules.news.internal.constants import TICKER_COMPANY_NAME
from modules.news.internal.router import router
from modules.news.internal.schemas import NewsItem
from modules.news.internal.service import get_news_cached

NEWS_UNIVERSE: tuple[str, ...] = tuple(TICKER_COMPANY_NAME)

__all__ = ["router", "get_news_cached", "get_cached_headlines", "NewsItem", "NEWS_UNIVERSE"]
