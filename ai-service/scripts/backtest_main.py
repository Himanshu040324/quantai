"""The main walk-forward backtest (Phase 7 / 9.3a), saved as a report (Phase 9.4b).

From ai-service/:
    python -m scripts.backtest_main [--snapshot data_snapshot]

Runs exactly what POST /backtest returns for the production settings (risk aversion 2.5, 3-year
window, monthly rebalance, 10 bps, Sharpe against a zero risk-free rate) and writes
reports/backtest_main.json: every strategy's metrics and monthly curve, the platform-vs-each and
each-vs-equal-weight comparisons, plus a run manifest. The README's strategy table is this file.
"""
import argparse
import asyncio
import json
import logging
from pathlib import Path

from modules.backtest import BacktestRequest, backtest_from_prices
from modules.backtest.internal.constants import HISTORY_START
from modules.market_data import repair_universe_spikes
from scripts.study_data import add_snapshot_argument, load_bars
from shared.reproducibility import STUDY_SEEDS, build_run_manifest, set_global_seeds

REPORT_PATH = Path("reports/backtest_main.json")


async def main(snapshot: Path | None) -> dict:
    set_global_seeds()
    raw, data_info = await load_bars("INR", HISTORY_START, snapshot)
    prices, repairs, _kept = repair_universe_spikes({t: f["adj_close"] for t, f in raw.items()})
    request = BacktestRequest()
    result = backtest_from_prices(prices, repairs, request)
    report = result.model_dump(mode="json")
    report["run_manifest"] = build_run_manifest(
        "scripts.backtest_main", data=data_info, seeds=STUDY_SEEDS,
        params={"request": request.model_dump(), "history_start": str(HISTORY_START)},
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{result.start_date}..{result.end_date}, {result.n_rebalances} rebalances")
    for s in result.strategies:
        m = s.metrics
        print(f"  {s.name:32s} CAGR {m.cagr:6.1%}  vol {m.annual_volatility:5.1%}  Sharpe {m.sharpe:4.2f}  "
              f"MDD {m.max_drawdown:6.1%}")
    print(f"report written to {REPORT_PATH}")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_snapshot_argument(parser)
    asyncio.run(main(parser.parse_args().snapshot))
