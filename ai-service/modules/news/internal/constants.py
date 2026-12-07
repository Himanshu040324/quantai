"""
News module constants. Google News RSS is used per the docx's
"NewsAPI or RSS" option — no API key needed, and its query search
works for both US tickers and .NS-suffixed Indian tickers once mapped
to a plain company name (RSS search on "RELIANCE.NS" as a literal
string returns poor results; "Reliance Industries" does not).
"""

from modules.market_data import ASSET_BY_TICKER

# Derived from the universe registry (one source of truth): the plain-English name Google News
# search actually needs per ticker.
TICKER_COMPANY_NAME: dict[str, str] = {t: a.news_name for t, a in ASSET_BY_TICKER.items()}

GOOGLE_NEWS_RSS_TEMPLATE = "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"

RETENTION_DAYS = 30          # docx: "last 30 days of headlines per ticker"
NEWS_STALENESS_HOURS = 24    # re-check the feed once a day per ticker
MAX_ITEMS_PER_FETCH = 30     # cap how many entries we persist per fetch, avoid unbounded growth