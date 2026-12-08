"""9.4a: seeds, data hashing, snapshots and the run manifest (synthetic data, no MongoDB)."""
import gzip
import json
import random
import re
from datetime import date

import numpy as np
import pandas as pd
import pytest

from scripts.study_data import SnapshotError, load_universe_bars, read_snapshot, write_snapshot
from shared.reproducibility import (
    BAR_COLUMNS,
    STUDY_SEEDS,
    build_run_manifest,
    canonical_bars_csv,
    combined_sha256,
    frame_sha256,
    set_global_seeds,
)


def _bars(seed: int, n: int = 30, start: str = "2020-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame(
        {
            "open": close * 0.999, "high": close * 1.01, "low": close * 0.99, "close": close,
            "adj_close": close / 3.0,  # non-terminating decimals exercise float round-tripping
            "volume": rng.integers(1_000, 1_000_000, n),
        },
        index=idx,
    )


@pytest.fixture
def frames():
    return {"BBB": _bars(1), "AAA": _bars(2), "CCC": _bars(3)}


def test_set_global_seeds_makes_global_draws_repeatable():
    set_global_seeds(123)
    a = (random.random(), np.random.rand())
    set_global_seeds(123)
    assert (random.random(), np.random.rand()) == a
    assert set_global_seeds() == STUDY_SEEDS["global"]


def test_frame_hash_is_order_independent_and_sensitive_to_any_change(frames):
    h = frame_sha256(frames)
    assert h == frame_sha256(dict(reversed(list(frames.items()))))
    assert h == frame_sha256({t: f.iloc[::-1] for t, f in frames.items()})  # row order irrelevant
    changed = {t: f.copy() for t, f in frames.items()}
    changed["AAA"].iloc[5, changed["AAA"].columns.get_loc("adj_close")] += 1e-12
    assert frame_sha256(changed) != h
    assert frame_sha256({k: v for k, v in frames.items() if k != "CCC"}) != h


def test_frame_hash_rejects_missing_columns_and_empty_input(frames):
    with pytest.raises(ValueError, match="missing columns"):
        frame_sha256({"AAA": frames["AAA"].drop(columns="volume")})
    with pytest.raises(ValueError, match="no price frames"):
        frame_sha256({})


def test_canonical_csv_layout(frames):
    lines = canonical_bars_csv(frames).decode().splitlines()
    assert lines[0] == ",".join(("ticker", "date", *BAR_COLUMNS))
    assert lines[1].startswith("AAA,2020-01-01,")
    assert lines[-1].startswith("CCC,")


def test_snapshot_round_trip_is_exact_and_deterministic(tmp_path, frames):
    manifest = write_snapshot(tmp_path / "a", {"INR": frames}, start=date(2020, 1, 1), source_note="test")
    loaded, _ = read_snapshot(tmp_path / "a", "INR")
    assert sorted(loaded) == sorted(frames)
    for t in frames:
        pd.testing.assert_frame_equal(loaded[t], frames[t], check_freq=False, check_names=False)
    assert frame_sha256(loaded) == manifest["files"]["INR"]["sha256"] == frame_sha256(frames)
    write_snapshot(tmp_path / "b", {"INR": frames}, start=date(2020, 1, 1), source_note="test")
    assert (tmp_path / "a" / "bars_inr.csv.gz").read_bytes() == (tmp_path / "b" / "bars_inr.csv.gz").read_bytes()


async def test_load_from_snapshot_slices_and_hashes_what_it_returns(tmp_path, frames):
    write_snapshot(tmp_path, {"local": frames}, start=date(2020, 1, 1), source_note="test")
    out, info = await load_universe_bars("local", date(2020, 1, 20), snapshot=tmp_path, tickers=["AAA", "CCC"])
    assert sorted(out) == ["AAA", "CCC"]
    assert all(f.index.min() >= pd.Timestamp("2020-01-20") for f in out.values())
    assert info["source"] == "snapshot"
    assert info["sha256"] == frame_sha256(out)
    assert info["first_date"] == "2020-01-20"
    with pytest.raises(SnapshotError, match="no bars for"):
        await load_universe_bars("local", date(2020, 1, 1), snapshot=tmp_path, tickers=["ZZZ"])
    with pytest.raises(SnapshotError, match="no INR bars"):
        await load_universe_bars("INR", date(2020, 1, 1), snapshot=tmp_path, tickers=["AAA"])


def test_tampered_or_missing_snapshot_is_refused(tmp_path, frames):
    with pytest.raises(SnapshotError, match="not found"):
        read_snapshot(tmp_path, "INR")
    write_snapshot(tmp_path, {"INR": frames}, start=date(2020, 1, 1), source_note="test")
    path = tmp_path / "bars_inr.csv.gz"
    text = gzip.decompress(path.read_bytes()).decode()
    path.write_bytes(gzip.compress(text.replace("AAA,2020-01-01,", "AAA,2020-01-01,1", 1).encode(), mtime=0))
    with pytest.raises(SnapshotError, match="does not match"):
        read_snapshot(tmp_path, "INR")


def test_run_manifest_records_code_libraries_seeds_and_data():
    m = build_run_manifest("scripts.example", data={"source": "snapshot", "sha256": "ab" * 32}, params={"x": 1})
    assert m["script"] == "scripts.example"
    assert re.fullmatch(r"[0-9a-f]{40}", m["git"]["commit"])
    assert isinstance(m["git"]["dirty"], bool)
    assert m["packages"]["numpy"] == np.__version__
    assert m["packages"]["pandas"] == pd.__version__
    assert m["seeds"] == STUDY_SEEDS
    assert m["data"]["sha256"] == "ab" * 32 and m["params"] == {"x": 1}
    json.dumps(m)  # must be serialisable into the report
    with pytest.raises(ValueError, match="sha256"):
        build_run_manifest("scripts.example", data={"source": "mongodb"})


def test_combined_hash_ignores_key_order():
    assert combined_sha256({"INR": "a", "local": "b"}) == combined_sha256({"local": "b", "INR": "a"})
    assert combined_sha256({"INR": "a", "local": "b"}) != combined_sha256({"INR": "b", "local": "a"})


def test_pinned_seeds_match_the_code_defaults():
    from modules.backtest.internal.study import perturbed_mix
    from modules.forecasting.internal.xgb_models import XgbParams
    import inspect

    assert XgbParams().seed == STUDY_SEEDS["xgboost"]
    from modules.backtest.internal.constants import BOOTSTRAP_SEED
    from modules.forecasting.internal.study_compare import BOOT_SEED

    assert inspect.signature(perturbed_mix).parameters["seed"].default == STUDY_SEEDS["perturbed_prior"]
    assert BOOTSTRAP_SEED == BOOT_SEED == STUDY_SEEDS["block_bootstrap"]


def test_backtest_study_freeze_date_is_fixed_not_today():
    from scripts.backtest_study import CONFIG_FROZEN_ON

    assert CONFIG_FROZEN_ON == date(2026, 12, 8)
