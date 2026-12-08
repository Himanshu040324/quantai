"""
Walk-forward evaluation of the XGBoost volatility model against persistence (Phase 7).

From ai-service/:
    python -m scripts.walk_forward_volatility [--snapshot data_snapshot]

Reads ~16 years of daily bars through market_data's public contract (fetching and caching them
the first time), removes corrupt provider ticks, runs the expanding-window evaluation in
modules.forecasting, and writes reports/walk_forward_volatility.json. It never touches the
exported models or manifest: opening the production gate is a separate, deliberate step.
"""
import argparse
import asyncio
import json
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from modules.forecasting import walk_forward_volatility
from scripts.study_data import add_snapshot_argument, load_bars, repaired_frames
from shared.reproducibility import STUDY_SEEDS, build_run_manifest, set_global_seeds

logger = logging.getLogger("quantai.forecasting.walk_forward_script")

HISTORY_START = date(2010, 1, 1)
REPORT_PATH = Path("reports/walk_forward_volatility.json")


async def _load_frames(snapshot: Path | None) -> tuple[dict[str, pd.DataFrame], list[str], dict]:
    raw, data_info = await load_bars("local", HISTORY_START, snapshot)
    frames, repairs, _kept = repaired_frames(raw, ("adj_close", "high", "low", "volume"))
    return frames, repairs, data_info


async def main(snapshot: Path | None) -> None:
    set_global_seeds()
    frames, repairs, data_info = await _load_frames(snapshot)

    report = walk_forward_volatility(frames)
    report["data_repairs"] = repairs
    report["run_manifest"] = build_run_manifest(
        "scripts.walk_forward_volatility", data=data_info, seeds=STUDY_SEEDS,
        params={"history_start": str(HISTORY_START)},
    )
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_snapshot_argument(parser)
    asyncio.run(main(parser.parse_args().snapshot))
