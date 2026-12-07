"""
The asset universe, its selection rule and the Black-Litterman reference mix.

SELECTION RULE (written before looking at any asset's performance)
An asset is eligible only if it is
  1. a broad, liquid instrument: an index, an ETF, or a large Nifty-50 company;
  2. trading with price history from before 2008, so the 2008 crisis is replayed on real
     prices (no proxies) and every asset shares one start date;
  3. one slot per asset class where a broad ETF exists (two where the class is large:
     US equity, international equity, government bonds).
The eight Indian single stocks are the exception to "broad": they were kept (the four of the
original universe plus four more large caps from sectors it lacked) because the platform is
for an Indian investor. They are today's large caps that were already listed in 2005, so
survivorship bias remains for them and is stated wherever results are shown.
The earlier single US stocks (AAPL, MSFT, NVDA) were removed: they were picked with hindsight.

CURRENCY: all mathematics runs in INR. USD-listed assets are converted with the daily
USD/INR rate (see fx.py), so rupee moves count as return and risk.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SELECTION_RULE_SUMMARY = (
    "Broad, liquid instruments with price history from before 2008, one slot per asset class "
    "(two for the large classes), plus eight large Indian stocks. All maths is in rupees."
)

INDIA_EQUITY = "india_equity"
US_EQUITY = "us_equity"
INTL_EQUITY = "intl_equity"
BONDS = "bonds"
GOLD = "gold"

ASSET_CLASS_LABELS: dict[str, str] = {
    INDIA_EQUITY: "India equity",
    US_EQUITY: "US equity",
    INTL_EQUITY: "International equity",
    BONDS: "Government bonds",
    GOLD: "Gold",
}

# Stated reference mix for the Black-Litterman prior. Market-cap weights do not exist for
# ETFs and indices, so the "market portfolio" is a stated assumption, split equally inside
# each class. It is an assumption, not a measurement; its influence is tested in chunk 9.3.
REFERENCE_CLASS_MIX: dict[str, float] = {
    INDIA_EQUITY: 0.30,
    US_EQUITY: 0.20,
    INTL_EQUITY: 0.15,
    BONDS: 0.25,
    GOLD: 0.10,
}


@dataclass(frozen=True)
class Asset:
    ticker: str
    name: str
    asset_class: str
    currency: str  # listing currency: "INR" or "USD"
    news_name: str  # plain name used for news search


ASSETS: tuple[Asset, ...] = (
    Asset("^BSESN", "S&P BSE Sensex (index)", INDIA_EQUITY, "INR", "BSE Sensex"),
    Asset("RELIANCE.NS", "Reliance Industries", INDIA_EQUITY, "INR", "Reliance Industries"),
    Asset("TCS.NS", "Tata Consultancy Services", INDIA_EQUITY, "INR", "Tata Consultancy Services"),
    Asset("INFY.NS", "Infosys", INDIA_EQUITY, "INR", "Infosys"),
    Asset("HDFCBANK.NS", "HDFC Bank", INDIA_EQUITY, "INR", "HDFC Bank"),
    Asset("ICICIBANK.NS", "ICICI Bank", INDIA_EQUITY, "INR", "ICICI Bank"),
    Asset("HINDUNILVR.NS", "Hindustan Unilever", INDIA_EQUITY, "INR", "Hindustan Unilever"),
    Asset("ITC.NS", "ITC", INDIA_EQUITY, "INR", "ITC Limited"),
    Asset("LT.NS", "Larsen & Toubro", INDIA_EQUITY, "INR", "Larsen & Toubro"),
    Asset("SPY", "SPDR S&P 500 ETF", US_EQUITY, "USD", "S&P 500 ETF"),
    Asset("QQQ", "Invesco QQQ (Nasdaq-100)", US_EQUITY, "USD", "Nasdaq 100 ETF"),
    Asset("EFA", "iShares MSCI EAFE (developed ex-US)", INTL_EQUITY, "USD", "MSCI EAFE ETF"),
    Asset("EEM", "iShares MSCI Emerging Markets", INTL_EQUITY, "USD", "MSCI Emerging Markets ETF"),
    Asset("TLT", "iShares 20+ Year Treasury Bond", BONDS, "USD", "20 year Treasury bond ETF"),
    Asset("IEF", "iShares 7-10 Year Treasury Bond", BONDS, "USD", "7-10 year Treasury bond ETF"),
    Asset("GLD", "SPDR Gold Shares", GOLD, "USD", "gold price"),
)

TICKER_UNIVERSE: list[str] = [a.ticker for a in ASSETS]
ASSET_BY_TICKER: dict[str, Asset] = {a.ticker: a for a in ASSETS}

# The exported ML models were trained on these tickers' price histories. Every other asset is
# served with the same model but its forecast is labelled "unvalidated" until retraining
# (chunk 9.2). NIFTYBEES.NS was in the earlier universe and is no longer served.
ML_TRAINED_TICKERS: frozenset[str] = frozenset(
    {"RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"}
)

# Instruments quoted in USD get converted to INR.
USD_TICKERS: frozenset[str] = frozenset(a.ticker for a in ASSETS if a.currency == "USD")


def is_known(ticker: str) -> bool:
    return ticker in ASSET_BY_TICKER


def asset_class_of(ticker: str) -> str | None:
    asset = ASSET_BY_TICKER.get(ticker)
    return asset.asset_class if asset else None


def reference_weights(tickers: list[str]) -> np.ndarray:
    """Black-Litterman reference ("market") weights for `tickers`, in that order.

    Each class gets its stated share, split equally among its members. If some tickers were
    excluded (insufficient history), the weights are renormalised over those that remain.
    Unknown tickers are rejected: a silent equal weight would hide a configuration error.
    """
    if not tickers:
        raise ValueError("tickers must not be empty")
    unknown = [t for t in tickers if t not in ASSET_BY_TICKER]
    if unknown:
        raise ValueError(f"tickers not in the universe: {unknown}")
    members: dict[str, int] = {}
    for t in tickers:
        cls = ASSET_BY_TICKER[t].asset_class
        members[cls] = members.get(cls, 0) + 1
    raw = np.array(
        [REFERENCE_CLASS_MIX[ASSET_BY_TICKER[t].asset_class] / members[ASSET_BY_TICKER[t].asset_class] for t in tickers],
        dtype=float,
    )
    return raw / raw.sum()


def universe_description() -> list[dict]:
    """Display metadata for the API / UI (ticker, name, class, currency)."""
    return [
        {
            "ticker": a.ticker,
            "name": a.name,
            "asset_class": a.asset_class,
            "asset_class_label": ASSET_CLASS_LABELS[a.asset_class],
            "currency": a.currency,
        }
        for a in ASSETS
    ]
