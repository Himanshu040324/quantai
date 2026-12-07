"""
Staleness windows. The ticker universe itself lives in universe.py (re-exported here).
Referenced by market_data (fetching) and, later, by optimization/
simulation modules — but only via market_data's public contract,
never by importing this file directly from outside the module.
"""
from modules.market_data.internal.universe import TICKER_UNIVERSE  # noqa: F401  (single registry)

# OHLCV: daily prices move constantly -> short freshness window.
OHLCV_STALENESS_HOURS = 24

# Fundamentals: P/E, earnings growth update quarterly/slowly ->
# no point re-hitting yfinance every day for these.
FUNDAMENTALS_STALENESS_HOURS = 24 * 7  # 7 days
