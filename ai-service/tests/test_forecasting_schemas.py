from types import SimpleNamespace

import numpy as np
import pandas as pd

from modules.forecasting.internal.bundle import assemble_training_bundle
from modules.forecasting.internal.features import FEATURE_COLUMNS
from modules.forecasting.internal.loader import bars_to_price_frame
from modules.forecasting.internal.schemas import DatasetSummaryResponse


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


def test_summary_from_bundle():
    bundle = assemble_training_bundle(
        {
            "A": bars_to_price_frame(_bars(seed=1)),
            "B": bars_to_price_frame(_bars(seed=2)),
        },
        {"FAILED": "fetch failed: boom"},
    )
    summary = DatasetSummaryResponse.from_bundle(bundle, years=5)

    assert summary.tickers == ["A", "B"]
    assert summary.feature_columns == list(FEATURE_COLUMNS)
    assert set(summary.splits) == {"train", "val", "test"}
    assert summary.embargo_rows > 0
    assert summary.excluded == {"FAILED": "fetch failed: boom"}
    assert summary.splits["train"].end < summary.splits["val"].start
    assert summary.splits["val"].end < summary.splits["test"].start
    assert sum(summary.rows_by_ticker.values()) == len(bundle.dataset)