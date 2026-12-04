import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from modules.forecasting.internal.baselines import (
    majority_direction_accuracy,
    return_baselines,
    vol_baselines,
)
from modules.forecasting.internal.bundle import assemble_training_bundle
from modules.forecasting.internal.constants import LOOKBACK_DAYS
from modules.forecasting.internal.evaluation import evaluate_split
from modules.forecasting.internal.features import FEATURE_COLUMNS
from modules.forecasting.internal.loader import bars_to_price_frame
from modules.forecasting.internal.metrics import (
    block_bootstrap_mean_ci,
    directional_correct,
    r2_vs_reference,
    spearman_ic,
)
from modules.forecasting.internal.windows import (
    MOMENTUM_COLUMN,
    VOL_COLUMN,
    WindowedSplit,
    build_windows,
)


def _bars(n: int = 900, seed: int = 1) -> list[SimpleNamespace]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.004, n)))
    low = close * (1.0 - np.abs(rng.normal(0.0, 0.004, n)))
    volume = rng.integers(1_000_000, 5_000_000, n)
    return [
        SimpleNamespace(
            date=d.date(), high=float(h), low=float(lo), adj_close=float(c), volume=int(v)
        )
        for d, h, lo, c, v in zip(dates, high, low, close, volume)
    ]


def _bundle():
    return assemble_training_bundle(
        {
            "A": bars_to_price_frame(_bars(seed=1)),
            "B": bars_to_price_frame(_bars(seed=2)),
        }
    )


def _split(n: int, seed: int) -> WindowedSplit:
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.bdate_range("2023-01-02", periods=n // 2).to_numpy(), 2)
    y = np.column_stack([rng.normal(0.01, 0.05, n), rng.uniform(0.1, 0.4, n)])
    meta = pd.DataFrame(
        {
            "date": dates,
            "ticker": ["A", "B"] * (n // 2),
            MOMENTUM_COLUMN: rng.normal(0.0, 0.05, n),
            VOL_COLUMN: rng.uniform(0.1, 0.4, n),
        }
    )
    return WindowedSplit(
        x=np.zeros((n, LOOKBACK_DAYS, len(FEATURE_COLUMNS)), dtype=np.float32),
        y=y,
        trend_up=(y[:, 0] > 0).astype(int),
        meta=meta,
    )


# ---- windows ---------------------------------------------------------------


def test_windows_shapes_and_alignment():
    bundle = _bundle()
    full = bundle.dataset
    train = build_windows(full, bundle.scaler).splits["train"]

    assert train.x.shape[1:] == (LOOKBACK_DAYS, len(FEATURE_COLUMNS))
    assert train.x.dtype == np.float32

    row = train.meta.iloc[10]
    ticker_rows = full[full["ticker"] == row["ticker"]]
    pos = ticker_rows.index.get_loc(row["date"])
    last = ticker_rows.iloc[[pos]]
    prev = ticker_rows.iloc[[pos - 1]]

    scale = lambda frame: bundle.scaler.transform(frame)[list(FEATURE_COLUMNS)].to_numpy(
        dtype=np.float32
    )[0]
    np.testing.assert_allclose(train.x[10, -1, :], scale(last), rtol=1e-5)
    np.testing.assert_allclose(train.x[10, -2, :], scale(prev), rtol=1e-5)
    assert train.y[10, 0] == pytest.approx(last["fwd_return"].iloc[0])
    assert train.y[10, 1] == pytest.approx(last["fwd_vol"].iloc[0])
    assert train.trend_up[10] == last["trend_up"].iloc[0]


def test_windows_only_use_labelled_split_rows():
    bundle = _bundle()
    full = bundle.dataset
    data = build_windows(full, bundle.scaler)
    assert set(data.splits) == {"train", "val", "test"}
    for name, split in data.splits.items():
        labelled = full[full["split"] == name]
        allowed = set(zip(labelled.index, labelled["ticker"]))
        sampled = set(zip(split.meta["date"], split.meta["ticker"]))
        assert sampled <= allowed


def test_gap_windows_are_skipped():
    bundle = _bundle()
    full = bundle.dataset
    clean = build_windows(full, bundle.scaler)
    assert clean.skipped_gap_windows == 0

    gap_dates = full.index.unique().sort_values()[300:310]
    holed = full[~((full["ticker"] == "A") & full.index.isin(gap_dates))]
    result = build_windows(holed, bundle.scaler)

    assert result.skipped_gap_windows > 0
    assert len(result.splits["train"]) < len(clean.splits["train"])


# ---- metrics ---------------------------------------------------------------


def test_directional_correct_known_values():
    actual = np.array([1.0, -1.0, 1.0, -1.0])
    pred = np.array([0.5, 0.2, -1.0, -0.3])
    assert directional_correct(actual, pred).tolist() == [True, False, False, True]


def test_r2_vs_reference():
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    reference = np.full(4, 2.5)
    assert r2_vs_reference(actual, actual, reference) == pytest.approx(1.0)
    assert r2_vs_reference(actual, reference, reference) == pytest.approx(0.0)


def test_spearman_ic():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert spearman_ic(a, a * 10) == pytest.approx(1.0)
    assert math.isnan(spearman_ic(a, np.ones(5)))


def test_block_bootstrap_contains_mean_and_is_reproducible():
    dates = pd.bdate_range("2023-01-02", periods=200).to_numpy()
    correct = np.random.default_rng(0).random(200) < 0.55
    lo, hi = block_bootstrap_mean_ci(correct, dates, block_len=20, n_boot=500, seed=1)
    assert lo <= correct.mean() <= hi
    assert (lo, hi) == block_bootstrap_mean_ci(correct, dates, block_len=20, n_boot=500, seed=1)


def test_block_bootstrap_constant_series_is_degenerate():
    dates = pd.bdate_range("2023-01-02", periods=100).to_numpy()
    lo, hi = block_bootstrap_mean_ci(np.ones(100, dtype=bool), dates, block_len=20, n_boot=200)
    assert lo == hi == 1.0


def test_block_bootstrap_aggregates_tickers_sharing_a_date():
    dates = np.repeat(pd.bdate_range("2023-01-02", periods=200).to_numpy(), 2)
    correct = np.random.default_rng(3).random(400) < 0.5
    lo, hi = block_bootstrap_mean_ci(correct, dates, block_len=20, n_boot=300)
    assert 0.0 <= lo <= hi <= 1.0


def test_block_bootstrap_requires_enough_dates():
    dates = pd.bdate_range("2023-01-02", periods=10).to_numpy()
    with pytest.raises(ValueError):
        block_bootstrap_mean_ci(np.ones(10, dtype=bool), dates, block_len=20)


# ---- baselines and evaluation ---------------------------------------------


def test_baseline_forecasts_definitions():
    train, target = _split(400, 1), _split(200, 2)
    r = return_baselines(train, target)
    assert (r["zero"] == 0).all()
    assert r["train_mean"][0] == pytest.approx(train.y[:, 0].mean())
    np.testing.assert_array_equal(r["momentum_20d"], target.meta[MOMENTUM_COLUMN].to_numpy())

    v = vol_baselines(train, target)
    assert v["train_mean"][0] == pytest.approx(train.y[:, 1].mean())
    np.testing.assert_array_equal(v["persistence_20d"], target.meta[VOL_COLUMN].to_numpy())


def test_majority_direction_uses_train_majority_not_target():
    base = _split(400, 1)
    train = WindowedSplit(base.x, base.y, np.ones(len(base), dtype=int), base.meta)
    target = _split(200, 2)
    assert majority_direction_accuracy(train, target) == pytest.approx(target.trend_up.mean())


def test_evaluate_split_structure():
    train, target = _split(400, 1), _split(200, 2)
    result = evaluate_split(train, target, lstm_pred=np.zeros((200, 2)))
    assert set(result["return"]) == {"zero", "train_mean", "momentum_20d", "lstm"}
    assert set(result["vol"]) == {"train_mean", "persistence_20d", "lstm"}
    assert result["return"]["train_mean"]["r2_vs_train_mean"] == pytest.approx(0.0)
    assert 0.0 <= result["majority_direction_accuracy"] <= 1.0


def test_perfect_predictions_score_perfectly():
    train, target = _split(400, 1), _split(200, 2)
    result = evaluate_split(train, target, lstm_pred=target.y.copy())
    assert result["return"]["lstm"]["directional_accuracy"] == pytest.approx(1.0)
    assert result["return"]["lstm"]["mae"] == pytest.approx(0.0)
    assert result["vol"]["lstm"]["r2_vs_train_mean"] == pytest.approx(1.0)


# ---- portability -----------------------------------------------------------


def test_pure_modules_import_without_service_dependencies():
    root = Path(__file__).resolve().parent.parent
    code = (
        "import sys; "
        "import modules.forecasting.internal.windows, modules.forecasting.internal.evaluation; "
        "bad = [m for m in ('fastapi', 'motor', 'pydantic_settings', 'yfinance') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr