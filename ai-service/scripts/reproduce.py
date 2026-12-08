"""Regenerate every number, table and figure in the write-up with one command (Phase 9.4b).

From ai-service/ (after `pip install -r requirements.lock.txt`):
    python -m scripts.reproduce                     # uses data_snapshot/, creating it if absent
    python -m scripts.reproduce --refresh-snapshot  # re-freeze prices first (needs MongoDB)
    python -m scripts.reproduce --only-outputs      # just tables, figures and the check

Steps, in order (about 20 minutes on a laptop; the ML study is most of it):
  1. snapshot    freeze prices to data_snapshot/ (skipped if it exists), verify its hashes
  2. ml_study    16 assets x 39 expanding folds; trains every candidate model in every fold
  3. walk_forward_volatility   the Phase 7 volatility evaluation on the same snapshot
  4. backtest_main             the 8-strategy walk-forward backtest (README Table 1)
  5. backtest_study            19 variants, crisis windows, 2025+ period
  6. outputs     reports/tables/*.md|csv and reports/figures/*.svg, straight from the reports,
                then docs/report/report.md from its template (every number a placeholder)
  7. check       headline numbers vs the previous reports -> reports/reproduce_check.json

What it does NOT do: retrain the served model bundle in <repo>/models. Serving models is a gated,
deliberate step (scripts.export_models with its honesty gates, plus the once-only Phase 4 test in
scripts.final_evaluation); re-running it automatically would spend the untouched test split.

Exit code 1 if the headline numbers differ from the previous run while the data snapshot is
unchanged (a determinism failure). With --refresh-snapshot differences are expected and reported.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

from scripts import (
    backtest_main,
    backtest_study,
    build_report,
    ml_study,
    report_outputs,
    snapshot_data,
    walk_forward_volatility,
)
from scripts.headlines import ABS_TOLERANCE, compare_headlines, headline_numbers
from scripts.study_data import CURRENCIES, read_snapshot
from shared.reproducibility import STUDY_SEEDS, build_run_manifest, set_global_seeds

REPORTS = Path("reports")
CHECK_PATH = REPORTS / "reproduce_check.json"
STUDY_STEPS = ("ml_study", "walk_forward_volatility", "backtest_main", "backtest_study")
STUDY_MAINS = {
    "ml_study": ml_study.main,
    "walk_forward_volatility": walk_forward_volatility.main,
    "backtest_main": backtest_main.main,
    "backtest_study": backtest_study.main,
}


def _snapshot_hashes(snapshot: Path) -> dict[str, str]:
    hashes = {}
    for currency in CURRENCIES:
        _frames, manifest = read_snapshot(snapshot, currency)  # raises if a file fails its hash
        hashes[currency] = manifest["files"][currency]["sha256"]
    return hashes


async def run(snapshot: Path, refresh: bool, skip: set[str], only_outputs: bool) -> int:
    set_global_seeds()
    previous = headline_numbers(REPORTS)
    timings: dict[str, float] = {}

    def banner(step: str) -> float:
        print(f"\n=== {step} ===", flush=True)
        return time.time()

    if not only_outputs:
        t0 = banner("snapshot")
        if refresh or not (snapshot / "snapshot.json").exists():
            await snapshot_data.main(snapshot)
        hashes = _snapshot_hashes(snapshot)
        print("snapshot verified:", {c: h[:16] + "..." for c, h in hashes.items()})
        timings["snapshot"] = round(time.time() - t0, 1)
        for step in STUDY_STEPS:
            if step in skip:
                print(f"\n=== {step} (skipped) ===")
                continue
            t0 = banner(step)
            await STUDY_MAINS[step](snapshot)
            timings[step] = round(time.time() - t0, 1)
    else:
        hashes = _snapshot_hashes(snapshot) if (snapshot / "snapshot.json").exists() else {}

    t0 = banner("outputs")
    report_outputs.main(REPORTS)
    if build_report.main() != 0:
        print("FAIL: the report template has placeholder problems (see above).", file=sys.stderr)
        return 1
    timings["outputs"] = round(time.time() - t0, 1)

    banner("check")
    current = headline_numbers(REPORTS)
    diffs = compare_headlines(previous, current)
    expected_change = refresh
    agree = not diffs
    check = {
        "agree_with_previous_run": agree,
        "n_headline_numbers": len(current),
        "abs_tolerance": ABS_TOLERANCE,
        "differences": diffs,
        "snapshot_refreshed": refresh,
        "skipped_steps": sorted(skip),
        "only_outputs": only_outputs,
        "seconds": timings,
        "run_manifest": build_run_manifest(
            "scripts.reproduce",
            data={"source": "snapshot", "sha256": hashes.get("INR", "unknown"), "snapshot_sha256": hashes},
            seeds=STUDY_SEEDS,
        ),
    }
    CHECK_PATH.write_text(json.dumps(check, indent=2), encoding="utf-8")
    print(f"{len(current)} headline numbers; {len(diffs)} differ from the previous run "
          f"(tolerance {ABS_TOLERANCE:g}). Timings (s): {timings}")
    for d in diffs[:30]:
        print("  ", d)
    print(f"check written to {CHECK_PATH}")
    if diffs and not expected_change:
        print("FAIL: same data snapshot but different numbers (non-determinism).", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, default=snapshot_data.DEFAULT_OUT)
    parser.add_argument("--refresh-snapshot", action="store_true", help="re-freeze prices from MongoDB first")
    parser.add_argument("--skip", action="append", choices=STUDY_STEPS, default=[], help="skip a study step")
    parser.add_argument("--only-outputs", action="store_true", help="only rebuild tables/figures and run the check")
    args = parser.parse_args(argv)
    return asyncio.run(run(args.snapshot, args.refresh_snapshot, set(args.skip), args.only_outputs))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
