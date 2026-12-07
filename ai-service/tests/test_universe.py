"""Universe registry, reference weights and USD->INR conversion (chunk 9.1)."""
from datetime import date

import numpy as np
import pytest

from modules.market_data.internal.fx import convert_bars_to_inr
from modules.market_data.internal.schemas import OHLCVBar
from modules.market_data.internal.universe import (
    ASSET_BY_TICKER,
    ASSET_CLASS_LABELS,
    ASSETS,
    ML_TRAINED_TICKERS,
    REFERENCE_CLASS_MIX,
    TICKER_UNIVERSE,
    USD_TICKERS,
    asset_class_of,
    reference_weights,
    universe_description,
)


def bar(d, px, volume=10):
    return OHLCVBar(date=d, open=px, high=px, low=px, close=px, adj_close=px, volume=volume)


def test_universe_is_sixteen_unique_assets_with_known_classes():
    assert len(TICKER_UNIVERSE) == 16
    assert len(set(TICKER_UNIVERSE)) == 16
    assert {a.asset_class for a in ASSETS} == set(ASSET_CLASS_LABELS)
    assert set(REFERENCE_CLASS_MIX) == set(ASSET_CLASS_LABELS)
    assert sum(REFERENCE_CLASS_MIX.values()) == pytest.approx(1.0)


def test_hindsight_picks_removed_and_stale_etf_gone():
    for gone in ("AAPL", "MSFT", "NVDA", "NIFTYBEES.NS"):
        assert gone not in ASSET_BY_TICKER


def test_currency_flags_match_listing():
    assert USD_TICKERS == {"SPY", "QQQ", "EFA", "EEM", "TLT", "IEF", "GLD"}
    assert ASSET_BY_TICKER["TCS.NS"].currency == "INR"
    assert asset_class_of("GLD") == "gold"
    assert asset_class_of("nope") is None


def test_reference_weights_follow_class_mix_and_sum_to_one():
    w = reference_weights(TICKER_UNIVERSE)
    assert w.sum() == pytest.approx(1.0)
    by_class = {}
    for t, x in zip(TICKER_UNIVERSE, w):
        by_class[asset_class_of(t)] = by_class.get(asset_class_of(t), 0.0) + x
    for cls, share in REFERENCE_CLASS_MIX.items():
        assert by_class[cls] == pytest.approx(share)
    # two bond ETFs split the bond share equally
    assert w[TICKER_UNIVERSE.index("TLT")] == pytest.approx(w[TICKER_UNIVERSE.index("IEF")])


def test_reference_weights_renormalise_after_exclusion():
    subset = [t for t in TICKER_UNIVERSE if t != "GLD"]
    w = reference_weights(subset)
    assert w.sum() == pytest.approx(1.0)
    assert len(w) == 15


def test_reference_weights_reject_unknown_and_empty():
    with pytest.raises(ValueError):
        reference_weights(["SPY", "FAKE"])
    with pytest.raises(ValueError):
        reference_weights([])


def test_ml_trained_tickers_are_inside_the_universe():
    assert ML_TRAINED_TICKERS <= set(TICKER_UNIVERSE)


def test_universe_description_has_display_fields():
    rows = universe_description()
    assert len(rows) == 16
    assert {"ticker", "name", "asset_class", "asset_class_label", "currency"} <= set(rows[0])


# --- fx -------------------------------------------------------------------

def test_conversion_multiplies_prices_not_volume():
    out = convert_bars_to_inr([bar(date(2020, 1, 10), 100.0, volume=7)], [bar(date(2020, 1, 10), 70.0)])
    assert out[0].close == 7000.0 and out[0].adj_close == 7000.0 and out[0].volume == 7


def test_conversion_carries_prior_rate_never_a_future_one():
    rates = [bar(date(2020, 1, 9), 70.0), bar(date(2020, 1, 13), 80.0)]
    out = convert_bars_to_inr([bar(date(2020, 1, 10), 1.0), bar(date(2020, 1, 13), 1.0)], rates)
    assert [b.adj_close for b in out] == [70.0, 80.0]  # Jan 10 must NOT use Jan 13's 80


def test_bars_before_first_rate_are_dropped():
    out = convert_bars_to_inr([bar(date(2020, 1, 1), 1.0), bar(date(2020, 1, 10), 1.0)], [bar(date(2020, 1, 9), 70.0)])
    assert [b.date for b in out] == [date(2020, 1, 10)]


def test_log_return_is_asset_plus_currency_move():
    asset = [bar(date(2020, 1, 1), 100.0), bar(date(2020, 1, 2), 110.0)]
    fx = [bar(date(2020, 1, 1), 70.0), bar(date(2020, 1, 2), 73.5)]
    inr = convert_bars_to_inr(asset, fx)
    got = np.log(inr[1].adj_close / inr[0].adj_close)
    assert got == pytest.approx(np.log(110 / 100) + np.log(73.5 / 70), abs=1e-4)


def test_empty_inputs():
    assert convert_bars_to_inr([], [bar(date(2020, 1, 1), 70.0)]) == []
    assert convert_bars_to_inr([bar(date(2020, 1, 1), 1.0)], []) == []


# --- wiring ---------------------------------------------------------------

@pytest.mark.real_universe
def test_services_iterate_the_real_sixteen_asset_registry():
    from modules.backtest.internal import service as bt_service
    from modules.optimization.internal import service as opt_service

    assert opt_service.TICKER_UNIVERSE == TICKER_UNIVERSE
    assert bt_service.TICKER_UNIVERSE == TICKER_UNIVERSE


@pytest.mark.real_universe
def test_benchmark_and_news_names_come_from_the_registry():
    from modules.backtest.internal.constants import BENCHMARK_TICKER, HISTORY_START
    from modules.news.internal.constants import TICKER_COMPANY_NAME

    assert BENCHMARK_TICKER in TICKER_UNIVERSE
    assert set(TICKER_COMPANY_NAME) == set(TICKER_UNIVERSE)
    assert HISTORY_START.year <= 2005  # 2008 must be out-of-sample for the default 3-year window


@pytest.mark.real_universe
async def test_universe_endpoint_lists_assets_rule_and_validated_set(client):
    body = (await client.get("/market-data/universe")).json()
    assert len(body["assets"]) == 16
    assert body["selection_rule"] and sum(body["reference_class_mix"].values()) == pytest.approx(1.0)
    assert set(body["ml_validated_tickers"]) == set(ML_TRAINED_TICKERS)
