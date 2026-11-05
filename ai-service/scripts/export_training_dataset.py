"""
Export the Phase 4 training bundle for use in Google Colab.

Run from ai-service/ (so module imports resolve):
    python -m scripts.export_training_dataset --years 5

Writes to training_data/ (add to .gitignore; this is data, not source):
    dataset.csv    every panel row, with a `split` column
                   (train / val / test / embargo)
    scaler.json    z-score mean/std fitted on train rows only
    manifest.json  provenance: years, split dates, exclusions, columns
"""
import argparse
import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from modules.forecasting import build_training_bundle
from modules.forecasting.internal.features import FEATURE_COLUMNS, TARGET_COLUMNS
from shared.db.connection import close_mongo_connection, connect_to_mongo, get_database

logger = logging.getLogger("quantai.forecasting.export")

DEFAULT_OUT_DIR = Path("training_data")


async def export_bundle(years: int, out_dir: Path) -> None:
    await connect_to_mongo()
    try:
        bundle = await build_training_bundle(get_database(), years)
    finally:
        await close_mongo_connection()

    out_dir.mkdir(parents=True, exist_ok=True)

    bundle.dataset.to_csv(out_dir / "dataset.csv")
    (out_dir / "scaler.json").write_text(
        json.dumps(bundle.scaler.to_dict(), indent=2), encoding="utf-8"
    )
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "years": years,
        "rows": int(len(bundle.dataset)),
        "feature_columns": list(FEATURE_COLUMNS),
        "target_columns": [*TARGET_COLUMNS, "trend_up"],
        "split_summary": bundle.split_summary,
        "excluded": bundle.excluded,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    logger.info("Exported %d rows to %s", len(bundle.dataset), out_dir.resolve())
    if bundle.excluded:
        logger.warning("Excluded tickers: %s", bundle.excluded)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    asyncio.run(export_bundle(args.years, args.out_dir))


if __name__ == "__main__":
    main()