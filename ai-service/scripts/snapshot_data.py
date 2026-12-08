"""Freeze the price data the studies use (Phase 9.4a).

From ai-service/ (needs MongoDB with cached prices, or network access to fill the cache):
    python -m scripts.snapshot_data [--out data_snapshot]

Writes every universe ticker's daily bars since 2005, in rupees and in listing currency, to
`<out>/bars_inr.csv.gz` and `<out>/bars_local.csv.gz`, with `<out>/snapshot.json` recording a
SHA-256 of each file's content. Studies read it with `--snapshot <out>`, and refuse it if a file
no longer matches its hash.
"""
import argparse
import asyncio
import logging
from pathlib import Path

from modules.backtest.internal.constants import HISTORY_START
from scripts.study_data import CURRENCIES, load_universe_bars, write_snapshot
from shared.db.connection import close_mongo_connection, connect_to_mongo

DEFAULT_OUT = Path("data_snapshot")
SOURCE_NOTE = (
    "Yahoo Finance daily bars via the market_data cache (adjusted close as served on the "
    "snapshot date; INR series converted with the cached USD/INR rate). Raw: no bad-tick repair."
)


async def main(out: Path) -> None:
    await connect_to_mongo()
    try:
        frames = {c: (await load_universe_bars(c, HISTORY_START))[0] for c in CURRENCIES}
    finally:
        await close_mongo_connection()
    manifest = write_snapshot(out, frames, start=HISTORY_START, source_note=SOURCE_NOTE)
    for currency, entry in manifest["files"].items():
        print(f"{currency:5s} {entry['file']:18s} {entry['rows']:7d} rows  "
              f"{entry['first_date']}..{entry['last_date']}  sha256 {entry['sha256']}")
    print(f"snapshot written to {out}/")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    asyncio.run(main(parser.parse_args().out))
