"""
Walk-forward evaluation of the XGBoost volatility model against persistence (Phase 7).

From ai-service/:
    python -m scripts.walk_forward_volatility

Reads ~16 years of daily bars through market_data's public contract (fetching and caching them
the first time), removes corrupt provider ticks, runs the expanding-window evaluation in
modules.forecasting, and writes reports/walk_forward_volatility.json. It never touches the
exported models or manifest: opening the production gate is a separate, deliberate step.
"""
import asyncio
import json
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from modules.forecasting import walk_forward_volatility
from modules.market_data import TICKER_UNIVERSE, get_ohlcv_range, repair_universe_spikes
from shared.db.connection import close_mongo_connection, connect_to_mongo, get_database

logger = logging.getLogger("quantai.forecasting.walk_forward_script")

HISTORY_START = date(2010, 1, 1)
REPORT_PATH = Path("reports/walk_forward_volatility.json")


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
    fixed, found, _kept = repair_universe_spikes({t: f["adj_close"] for t, f in frames.items()})
    frames = {t: f.loc[fixed[t].index] for t, f in frames.items()}
    repairs = [f"{r.ticker} {r.first_date.date()}..{r.last_date.date()}" for r in found]
    return frames, repairs


async def main() -> None:
    await connect_to_mongo()
    try:
        frames, repairs = await _load_frames()
    finally:
        await close_mongo_connection()

    report = walk_forward_volatility(frames)
    report["data_repairs"] = repairs
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lo, hi = report["mae_gain_ci95"]
    print(f"folds: {report['n_folds']}  samples: {report['n_test_samples']}  "
          f"{report['first_test_date']} .. {report['last_test_date']}")
    print(f"MAE persistence {report['mae_persistence']:.4f}  xgboost {report['mae_xgboost']:.4f}")
    print(f"gain {report['mae_gain']:+.4f} ({report['relative_gain']:+.1%})  95% CI [{lo:+.4f}, {hi:+.4f}]")
    print(f"folds won {report['folds_won']}/{report['n_folds']}  "
          f"-> XGBoost beats persistence: {report['xgboost_beats_persistence']}")
    a = report["ar1_baseline"]
    print(f"AR(1)-in-log-vol baseline MAE {a['mae']:.4f}; XGBoost gain over it {a['xgboost_mae_gain']:+.4f} "
          f"CI [{a['xgboost_mae_gain_ci95'][0]:+.4f}, {a['xgboost_mae_gain_ci95'][1]:+.4f}], "
          f"won {a['folds_xgboost_won']}/{report['n_folds']} -> beats AR(1): {a['xgboost_beats_ar1']}")
    print(f"data repairs: {repairs or 'none'}")
    print(f"report written to {REPORT_PATH}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(main())
