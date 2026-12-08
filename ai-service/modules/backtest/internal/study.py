"""Backtest sensitivity / ablation / robustness study (Phase 9.3b). Pure: price dicts in, dicts out.

Every variant replays the platform allocation AND equal weight on identical dates, data window,
costs and rebalance schedule, so each row's comparison is like-for-like. One parameter changes per
variant; everything else stays at the production default.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd

from modules.backtest.internal.engine import BacktestError, month_end_dates, run_strategy
from modules.backtest.internal.metrics import (
    annual_volatility,
    cagr,
    expected_shortfall,
    max_drawdown,
    paired_bootstrap_difference,
    paired_bootstrap_tail,
    sharpe,
)
from modules.optimization import point_in_time_weights

REBALANCE_STEP = {"monthly": 1, "quarterly": 3, "annual": 12}

# Named stress / regime windows for the sub-period split (inclusive).
SUB_PERIODS = {
    "2008 global financial crisis": ("2008-02-01", "2009-03-31"),
    "2015-16 China / oil slump": ("2015-01-01", "2016-12-31"),
    "2018 volatility shock": ("2018-01-01", "2018-12-31"),
    "2020 COVID crash and recovery": ("2020-01-01", "2020-12-31"),
    "2022 rate shock": ("2022-01-01", "2022-12-31"),
}


@dataclass(frozen=True)
class Variant:
    id: str
    group: str
    label: str
    lookback_years: int = 3
    cost_bps: float = 10.0
    risk_lambda: float = 2.5
    rebalance: str = "monthly"
    currency: str = "INR"                    # "INR" or "local" (listing currency, ~hedged)
    reference_mix: dict | None = None        # None = the stated asset-class mix
    delta: float | str = 2.5
    vol_source: str = "sample"
    risk_free: float = 0.0
    notes: str = ""
    extra: dict = field(default_factory=dict)


def rebalance_dates(index: pd.DatetimeIndex, first_allowed: pd.Timestamp, rebalance: str) -> list[pd.Timestamp]:
    months = month_end_dates(index, first_allowed)
    step = REBALANCE_STEP[rebalance]
    return months[::step]


def union_frame(prices: dict[str, pd.Series], max_ffill: int = 5) -> pd.DataFrame:
    return pd.DataFrame(prices).sort_index().ffill(limit=max_ffill).dropna(how="any")


def _summary(r: pd.Series, turnovers: list[float]) -> dict:
    return {
        "cagr": cagr(r),
        "annual_volatility": annual_volatility(r),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(r),
        "cvar_95_daily": expected_shortfall(r, 0.95),
        "avg_turnover": float(np.mean(turnovers[1:])) if len(turnovers) > 1 else 0.0,
    }


def compare(a: pd.Series, b: pd.Series, n_boot: int = 2000) -> dict:
    both = pd.concat([a, b], axis=1, join="inner").dropna()
    x, y = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    sh = paired_bootstrap_difference(x, y, n_boot=n_boot)["sharpe"]
    out = {"sharpe": list(sh)}
    for m in ("max_drawdown", "cvar_95_daily"):
        out[m] = list(paired_bootstrap_tail(x, y, m, n_boot=n_boot))
    for k, (d, lo, hi) in list(out.items()):
        out[k] = {"difference": d, "ci95": [lo, hi],
                  "verdict": "platform better" if lo > 0 else "platform worse" if hi < 0 else "indistinguishable"}
    return out


def run_variant(prices: dict[str, pd.Series], v: Variant, n_boot: int = 2000) -> dict:
    """Platform vs equal weight under one variant. Returns metrics, comparison and daily returns."""
    frame = union_frame(prices)
    if frame.empty:
        raise BacktestError("no common history")
    lookback_days = v.lookback_years * 365
    dates = rebalance_dates(frame.index, frame.index[0] + pd.Timedelta(days=lookback_days), v.rebalance)
    if len(dates) < 8:
        raise BacktestError(f"{v.id}: only {len(dates)} rebalances")
    cost = v.cost_bps / 10_000.0
    tickers = list(frame.columns)

    def platform(as_of):
        return point_in_time_weights(
            prices, as_of, lookback_days, v.risk_lambda, "equilibrium",
            reference_mix=v.reference_mix, delta=v.delta, vol_source=v.vol_source, risk_free=v.risk_free,
        )

    equal = {t: 1.0 / len(tickers) for t in tickers}
    p_run = run_strategy("platform", frame, platform, dates, cost)
    e_run = run_strategy("equal", frame, lambda _d: equal, dates, cost)
    return {
        "variant": {k: val for k, val in asdict(v).items() if k not in ("extra",)} | v.extra,
        "start": str(p_run.daily_returns.index[0].date()),
        "end": str(p_run.daily_returns.index[-1].date()),
        "n_rebalances": len(dates),
        "platform": _summary(p_run.daily_returns, p_run.turnovers),
        "equal_weight": _summary(e_run.daily_returns, e_run.turnovers),
        "platform_vs_equal": compare(p_run.daily_returns, e_run.daily_returns, n_boot),
        "_returns": (p_run.daily_returns, e_run.daily_returns),
    }


def sub_period_rows(platform: pd.Series, equal: pd.Series, n_boot: int = 2000) -> list[dict]:
    rows = []
    for name, (lo, hi) in SUB_PERIODS.items():
        a, b = platform.loc[lo:hi], equal.loc[lo:hi]
        if len(a) < 120:
            continue
        rows.append({
            "period": name, "start": lo, "end": hi, "n_days": int(len(a)),
            "platform": {"total_return": float((1 + a).prod() - 1), "max_drawdown": max_drawdown(a),
                          "cvar_95_daily": expected_shortfall(a)},
            "equal_weight": {"total_return": float((1 + b).prod() - 1), "max_drawdown": max_drawdown(b),
                              "cvar_95_daily": expected_shortfall(b)},
            "platform_vs_equal": compare(a, b, n_boot),
        })
    return rows


def perturbed_mix(base: dict[str, float], seed: int = 7, scale: float = 0.3) -> dict[str, float]:
    """Each class weight multiplied by a random factor in [1-scale, 1+scale], renormalised."""
    rng = np.random.default_rng(seed)
    raw = {k: w * float(rng.uniform(1 - scale, 1 + scale)) for k, w in base.items()}
    total = sum(raw.values())
    return {k: w / total for k, w in raw.items()}


def default_variants(tickers: list[str], class_of, stated_class_mix: dict[str, float]) -> list[Variant]:
    """The sensitivity grid. The first row is production."""
    def by_class(mix: dict[str, float]) -> dict[str, float]:
        members: dict[str, int] = {}
        for t in tickers:
            members[class_of(t)] = members.get(class_of(t), 0) + 1
        return {t: mix[class_of(t)] / members[class_of(t)] for t in tickers}

    base = Variant("production", "production", "Production settings")
    rows = [base]
    rows += [replace(base, id=f"cost_{c}", group="transaction cost", label=f"{c} bps", cost_bps=c) for c in (0, 25, 50)]
    rows += [replace(base, id=f"rebalance_{r}", group="rebalance frequency", label=r, rebalance=r) for r in ("quarterly", "annual")]
    rows += [replace(base, id=f"window_{y}y", group="estimation window", label=f"{y} years", lookback_years=y) for y in (1, 2, 5)]
    rows += [replace(base, id=f"lambda_{l}", group="risk aversion", label=f"lambda {l}", risk_lambda=l) for l in (1.2, 4.0, 8.0)]
    rows += [replace(base, id="currency_local", group="currency", label="listing currency (no INR conversion, ~hedged)", currency="local")]
    rows += [
        replace(base, id="prior_equal", group="reference-mix prior", label="equal weights (1/N)",
                reference_mix={t: 1.0 / len(tickers) for t in tickers}),
        replace(base, id="prior_perturbed", group="reference-mix prior", label="stated mix perturbed +/-30% (seed 7)",
                reference_mix=by_class(perturbed_mix(stated_class_mix)), extra={"perturbed_class_mix": perturbed_mix(stated_class_mix)}),
    ]
    rows += [
        replace(base, id="delta_calibrated", group="BL delta", label="delta calibrated in each window", delta="calibrated", risk_free=0.065,
                notes="delta = (reference-mix return - 6.5%) / variance in the window, clipped to [0.5, 10]"),
        replace(base, id="delta_5", group="BL delta", label="delta 5.0", delta=5.0),
    ]
    rows += [replace(base, id="risk_free_6.5", group="risk-free rate", label="+6.5% on every expected return", risk_free=0.065,
                     notes="a constant added to all expected returns cannot change budget-constrained weights")]
    rows += [replace(base, id="vol_ewma", group="ablation", label="EWMA volatilities in the covariance (proxy for a volatility forecast)",
                     vol_source="ewma",
                     notes="Production feeds NO forecast into the optimizer. This asks whether a better volatility "
                           "estimate would change the allocation's results; EWMA beats persistence in the ML study too.")]
    return rows
