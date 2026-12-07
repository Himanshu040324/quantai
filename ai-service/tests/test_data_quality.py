"""Peer-corroborated spike repair: bad ticks are removed, market-wide whipsaws are kept."""
import numpy as np
import pandas as pd

from modules.market_data import repair_price_spikes, repair_universe_spikes


def _walk(seed, n=400):
    r = np.random.default_rng(seed).normal(0.0004, 0.01, n)
    return pd.Series(100 * np.cumprod(1 + r), index=pd.bdate_range("2018-01-01", periods=n))


def _universe(k=6):
    return {f"A{i}": _walk(i) for i in range(k)}


def _whipsaw(s, i, up):
    """A one-day move of +/-14% that fully reverses the next day."""
    out = s.copy()
    out.iloc[i] = s.iloc[i] * (1.14 if up else 0.86)
    return out


def test_an_idiosyncratic_spike_is_still_removed_with_peers():
    u = _universe()
    u["A0"] = _whipsaw(u["A0"], 200, up=False)
    fixed, repairs, kept = repair_universe_spikes(u)
    assert len(repairs) == 1 and repairs[0].ticker == "A0" and kept == []
    assert u["A0"].index[200] not in fixed["A0"].index


def test_a_market_wide_whipsaw_is_kept():
    u = _universe()
    for name in u:  # every asset jumps 14% on the same day and reverses
        u[name] = _whipsaw(u[name], 200, up=True)
    fixed, repairs, kept = repair_universe_spikes(u)
    assert repairs == []
    assert len(kept) == len(u) and all(k.peer_median_move >= 0.03 for k in kept)
    assert all(len(f) == 400 for f in fixed.values())


def test_peers_moving_the_other_way_do_not_corroborate():
    u = _universe()
    u["A0"] = _whipsaw(u["A0"], 200, up=True)
    for name in ("A1", "A2", "A3", "A4", "A5"):
        u[name] = u[name].copy()
        u[name].iloc[200:] *= 0.86  # a real, lasting drop: the opposite direction to A0's spike
    _, repairs, _ = repair_universe_spikes(u)
    assert any(r.ticker == "A0" for r in repairs)


def test_too_few_peers_falls_back_to_removing_the_spike():
    u = _universe(k=2)
    u["A0"] = _whipsaw(u["A0"], 200, up=True)
    u["A1"] = _whipsaw(u["A1"], 200, up=True)
    _, repairs, kept = repair_universe_spikes(u)
    assert len(repairs) == 2 and kept == []


def test_without_peers_behaviour_is_unchanged():
    s = _whipsaw(_walk(0), 200, up=True)
    fixed, repairs = repair_price_spikes("X", s)
    assert len(repairs) == 1 and len(fixed) == 399
