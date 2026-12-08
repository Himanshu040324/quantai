"""
Backtest sensitivity, ablation and robustness study (Phase 9.3b) -> reports/backtest_study.json.

From ai-service/ (needs MongoDB with cached prices, or a snapshot from scripts.snapshot_data):
    python -m scripts.backtest_study [--snapshot data_snapshot]

Each row replays the platform allocation and equal weight on identical dates, window and costs,
changing ONE setting from production. Intervals are paired moving-block bootstrap 95% intervals
(21-day blocks, 2000 resamples, seed 42). Differences are platform minus equal weight: for
drawdown and CVaR (negative numbers) a positive difference means the platform lost less.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from modules.backtest.internal.constants import HISTORY_START
from modules.backtest.internal.metrics import expected_shortfall, max_drawdown
from modules.backtest.internal.study import compare, default_variants, run_variant, sub_period_rows
from modules.market_data import REFERENCE_CLASS_MIX, TICKER_UNIVERSE, asset_class_of
from scripts.study_data import add_snapshot_argument, load_bars, repaired_frames
from shared.reproducibility import STUDY_SEEDS, build_run_manifest, combined_sha256, set_global_seeds

REPORT_PATH = Path("reports/backtest_study.json")
HOLDOUT_START = "2025-01-01"
# The production configuration was frozen when this study was first run (Phase 9.3b). Fixed, not
# "today": data after this date is a forward holdout however often the study is re-run.
CONFIG_FROZEN_ON = date(2026, 12, 8)

WRITE_UP_NOTES = [
    "DeMiguel, Garlappi and Uppal (2009, Review of Financial Studies) find that none of 14 "
    "optimised portfolios reliably beats 1/N out of sample, because estimation error in expected "
    "returns swamps the gains from optimisation. This study agrees on Sharpe ratio; the platform's "
    "measurable advantage is lower drawdown and tail loss, not higher risk-adjusted return.",
    "Which parameters were set on which data: the 25% cap and the lambda presets were fixed in "
    "Phase 3, before any backtest existed. The 3-year window and monthly rebalance were fixed in "
    "Phase 7 without a search. The reference mix (30/20/15/25/10) was stated in Phase 9.1 AFTER "
    "earlier backtests on a different universe had been seen, so it is not free of data snooping; "
    "the prior-sensitivity rows show how much it matters. Nothing was tuned on the rows below.",
    "No untouched holdout exists: every date up to today has been seen. The holdout row reports "
    "2025 onward separately, and the configuration hash below is frozen so that data after "
    "`frozen_on` is a genuine forward holdout for any later re-run.",
]


async def _load(currency: str, snapshot: Path | None) -> tuple[dict[str, pd.Series], dict]:
    raw, data_info = await load_bars(currency, HISTORY_START, snapshot)
    frames, _repairs, _kept = repaired_frames(raw, ("adj_close",))
    return {t: f["adj_close"] for t, f in frames.items()}, data_info


def _strip(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.startswith("_")}


async def main(snapshot: Path | None) -> None:
    set_global_seeds()
    prices, data_sets = {}, {}
    for currency in ("INR", "local"):
        prices[currency], data_sets[currency] = await _load(currency, snapshot)

    variants = default_variants(list(TICKER_UNIVERSE), asset_class_of, REFERENCE_CLASS_MIX)
    rows = []
    production = None
    for v in variants:
        t0 = time.time()
        row = run_variant(prices[v.currency], v)
        if v.id == "production":
            production = row
        rows.append(_strip(row))
        c = row["platform_vs_equal"]
        print(f"{v.id:18s} sharpe {c['sharpe']['difference']:+.2f} {c['sharpe']['verdict']:17s} "
              f"mdd {c['max_drawdown']['difference']:+.3f} {c['max_drawdown']['verdict']:17s} "
              f"cvar {c['cvar_95_daily']['difference']:+.4f} {c['cvar_95_daily']['verdict']:17s} "
              f"({time.time() - t0:.0f}s)", flush=True)

    p_ret, e_ret = production["_returns"]
    hp, he = p_ret.loc[HOLDOUT_START:], e_ret.loc[HOLDOUT_START:]
    holdout = {
        "start": HOLDOUT_START, "end": str(hp.index[-1].date()), "n_days": int(len(hp)),
        "status": "seen (not untouched); reported separately for transparency",
        "platform": {"total_return": float((1 + hp).prod() - 1), "max_drawdown": max_drawdown(hp),
                     "cvar_95_daily": expected_shortfall(hp)},
        "equal_weight": {"total_return": float((1 + he).prod() - 1), "max_drawdown": max_drawdown(he),
                         "cvar_95_daily": expected_shortfall(he)},
        "platform_vs_equal": compare(hp, he),
    }
    config = json.dumps(rows[0]["variant"], sort_keys=True)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "frozen_on": str(CONFIG_FROZEN_ON),
        "production_config_sha256": hashlib.sha256(config.encode()).hexdigest(),
        "universe": list(TICKER_UNIVERSE),
        "method": __doc__.strip(),
        "variants": rows,
        "sub_periods": sub_period_rows(p_ret, e_ret),
        "holdout": holdout,
        "write_up_notes": WRITE_UP_NOTES,
        "run_manifest": build_run_manifest(
            "scripts.backtest_study",
            data={
                "source": data_sets["INR"]["source"],
                "sha256": combined_sha256({c: d["sha256"] for c, d in data_sets.items()}),
                "sets": data_sets,
            },
            seeds=STUDY_SEEDS,
            params={"history_start": str(HISTORY_START), "holdout_start": HOLDOUT_START},
        ),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print("\nSUB-PERIODS (platform minus equal weight)")
    for s in report["sub_periods"]:
        c = s["platform_vs_equal"]
        print(f"  {s['period']:32s} ret {s['platform']['total_return']:+.1%} vs {s['equal_weight']['total_return']:+.1%}  "
              f"mdd {s['platform']['max_drawdown']:.1%} vs {s['equal_weight']['max_drawdown']:.1%} ({c['max_drawdown']['verdict']})")
    c = holdout["platform_vs_equal"]
    print(f"\nHOLDOUT {HOLDOUT_START}..: ret {holdout['platform']['total_return']:+.1%} vs "
          f"{holdout['equal_weight']['total_return']:+.1%}; sharpe diff {c['sharpe']['difference']:+.2f} ({c['sharpe']['verdict']})")
    print(f"report written to {REPORT_PATH}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_snapshot_argument(parser)
    asyncio.run(main(parser.parse_args().snapshot))
