"""
Public contract for the market_data module.

Other modules and main.py should import ONLY from here — never reach
into modules.market_data.internal.* directly. This mirrors the
backend/src/modules/*/index.js boundary rule from the Master Prompt.

Exposes:
- `router`: FastAPI router with OHLCV/fundamentals endpoints.
- `TICKER_UNIVERSE`: the candidate ticker list, re-exported so other
  modules (optimization, simulation, ...) don't hardcode their own
  copy or reach into internal/constants.py directly.
- `get_ohlcv_cached`: cache-first OHLCV accessor, re-exported so other
  modules can pull price history without importing internal/service.py
  directly.
- `get_ohlcv_range`: bars for an explicit historical date window (stress-test
  replays such as 2008 / COVID), backed by its own immutable cache.
- `get_ohlcv_cached_inr` / `get_ohlcv_range_inr`: the same, with USD-listed assets converted to
  rupees (daily USD/INR, no look-ahead). The optimizer, simulation and backtest use these.
- Universe registry: `ASSET_BY_TICKER`, `reference_weights` (Black-Litterman reference mix), etc.
- `repair_price_spikes`, `PriceRepair`: removes corrupt provider ticks (a big one-day move that
  fully reverses within days) from a price series and reports each repair.
"""
from modules.market_data.internal.constants import TICKER_UNIVERSE
from modules.market_data.internal.data_quality import (
    KeptSpike,
    PriceRepair,
    describe_kept,
    describe_repairs,
    repair_price_spikes,
    repair_universe_spikes,
)
from modules.market_data.internal.router import router
from modules.market_data.internal.service import (
    get_ohlcv_cached,
    get_ohlcv_cached_inr,
    get_ohlcv_range,
    get_ohlcv_range_inr,
)
from modules.market_data.internal.universe import (
    ASSET_BY_TICKER,
    ASSET_CLASS_LABELS,
    ML_TRAINED_TICKERS,
    SELECTION_RULE_SUMMARY,
    asset_class_of,
    reference_weights,
    REFERENCE_CLASS_MIX,
    universe_description,
)

__all__ = [
    "router",
    "TICKER_UNIVERSE",
    "get_ohlcv_cached",
    "get_ohlcv_range",
    "get_ohlcv_cached_inr",
    "get_ohlcv_range_inr",
    "ASSET_BY_TICKER",
    "ASSET_CLASS_LABELS",
    "ML_TRAINED_TICKERS",
    "SELECTION_RULE_SUMMARY",
    "asset_class_of",
    "reference_weights",
    "REFERENCE_CLASS_MIX",
    "universe_description",
    "repair_price_spikes",
    "describe_repairs",
    "describe_kept",
    "repair_universe_spikes",
    "KeptSpike",
    "PriceRepair",
]