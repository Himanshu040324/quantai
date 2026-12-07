"""Run the ML study (docs/ML_Study_Protocol.md) on the 16-asset universe.

From ai-service/:
    python -m scripts.ml_study

Stage 9.2a: baselines and the two linear candidates. Reads daily bars through market_data's
public contract (listing currency, which is what the served forecasts see), repairs corrupt
provider ticks, runs the leak-free walk-forward harness, applies the protocol's decision rules
and writes reports/ml_study.json. It never touches the exported models or manifest.

Run it only after the protocol file has been committed: the rules must predate the results.
"""
import asyncio
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from modules.forecasting.internal.study import StudyConfig, run_study
from modules.forecasting.internal.study_compare import build_stage_report
from modules.market_data import (
    TICKER_UNIVERSE,
    describe_kept,
    get_ohlcv_range,
    repair_universe_spikes,
)
from shared.db.connection import close_mongo_connection, connect_to_mongo, get_database

HISTORY_START = date(2005, 1, 1)
REPORT_PATH = Path("reports/ml_study.json")
PROTOCOL = "docs/ML_Study_Protocol.md"


async def _load_frames() -> tuple[dict[str, pd.DataFrame], list[str]]:
    db = get_database()
    frames: dict[str, pd.DataFrame] = {}
    repairs: list[str] = []
    for ticker in TICKER_UNIVERSE:
        response = await get_ohlcv_range(db, ticker, HISTORY_START, date.today())
        frame = pd.DataFrame(
            {
                "adj_close": [b.adj_close for b in response.bars],
                "high": [b.high for b in response.bars],
                "low": [b.low for b in response.bars],
                "volume": [b.volume for b in response.bars],
            },
            index=pd.DatetimeIndex([b.date for b in response.bars]),
        ).sort_index()
        frames[ticker] = frame
    fixed, found, kept = repair_universe_spikes({t: f["adj_close"] for t, f in frames.items()})
    frames = {t: f.loc[fixed[t].index] for t, f in frames.items()}
    repairs = [f"{r.ticker} {r.first_date.date()}..{r.last_date.date()}" for r in found]
    print("kept as real market moves:", describe_kept(kept) or "none")
    return frames, repairs


def _print_summary(report: dict) -> None:
    print(f"folds: {report['n_folds']}  test rows: {report['n_test_rows']}  "
          f"{report['first_test_date']} .. {report['last_test_date']}")
    print("\nRETURNS (reference: historical mean; loss: squared error)")
    for name, c in report["returns"]["comparisons"].items():
        lo, hi = c["gain_ci95"]
        print(f"  {name:12s} R2 {c['oos_r2_vs_reference']:+.5f}  gain CI [{lo:+.2e}, {hi:+.2e}]  "
              f"DM p {c['dm_p_value']:.3f}  folds won {c['folds_won']}/{c['n_folds']}  "
              f"assets sig (Holm) {c['assets_significant_after_holm']}/{len(c['per_asset'])}")
    for name, v in report["returns"]["skill_verdicts"].items():
        print(f"  -> {name}: demonstrated skill = {v['has_skill']}")
    print("  SECONDARY (not pre-registered): candidate vs predicting zero")
    for name, c in report["returns"]["secondary_vs_zero"].items():
        lo, hi = c["gain_ci95"]
        print(f"    {name:12s} R2 vs zero {c['oos_r2_vs_reference']:+.5f}  gain CI [{lo:+.2e}, {hi:+.2e}]  "
              f"DM p {c['dm_p_value']:.3f}  folds won {c['folds_won']}/{c['n_folds']}")
    print("\nVOLATILITY (reference: persistence; loss: absolute error)")
    for name, c in report["volatility"]["comparisons"].items():
        lo, hi = c["gain_ci95"]
        print(f"  {name:12s} MAE {c['mean_loss_candidate']:.4f} vs {c['mean_loss_reference']:.4f}  "
              f"gain CI [{lo:+.4f}, {hi:+.4f}]  folds won {c['folds_won']}/{c['n_folds']}")
    for name, v in report["volatility"]["beats_persistence"].items():
        print(f"  -> {name} beats persistence: {v['beats_reference']}")
    for name, v in report["volatility"]["beyond_mean_reversion"].items():
        print(f"  -> {name}: {v['beats_reference']}")


async def main() -> None:
    await connect_to_mongo()
    try:
        frames, repairs = await _load_frames()
    finally:
        await close_mongo_connection()

    result = run_study(frames, StudyConfig())
    report = build_stage_report(result)
    report["stage"] = "9.2b baselines, linear candidates, XGBoost and ensemble (LSTM pending)"
    report["protocol"] = PROTOCOL
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    report["universe"] = list(TICKER_UNIVERSE)
    report["data_repairs"] = repairs
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.returns.to_csv(REPORT_PATH.with_name("ml_study_return_predictions.csv.gz"), index=False)
    result.vol.to_csv(REPORT_PATH.with_name("ml_study_vol_predictions.csv.gz"), index=False)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_summary(report)
    print(f"\ndata repairs: {repairs or 'none'}")
    print(f"report written to {REPORT_PATH}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(main())
