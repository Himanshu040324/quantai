"""Pure assembly of the training bundle: labelled dataset + train-only scaler.

No I/O. Takes already-built price frames so it can be tested without Mongo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .dataset import (
    DatasetError,
    FeatureScaler,
    Splits,
    build_panel,
    split_panel,
)

SPLIT_COLUMN = "split"
SPLIT_TRAIN = "train"
SPLIT_VAL = "val"
SPLIT_TEST = "test"
SPLIT_EMBARGO = "embargo"


@dataclass(frozen=True)
class TrainingBundle:
    """dataset: every panel row with a `split` label (train/val/test/embargo).

    Embargo rows are kept so sequence models can build lookback windows from
    full history; they must never be used as training/eval samples.
    """

    dataset: pd.DataFrame
    scaler: FeatureScaler
    excluded: dict[str, str]
    split_summary: dict[str, dict[str, object]]


def _label_splits(panel: pd.DataFrame, splits: Splits) -> pd.DataFrame:
    idx = panel.index
    labels = np.full(len(panel), SPLIT_EMBARGO, dtype=object)

    labels[np.asarray(idx <= splits.train.index.max())] = SPLIT_TRAIN
    labels[
        np.asarray((idx >= splits.val.index.min()) & (idx <= splits.val.index.max()))
    ] = SPLIT_VAL
    labels[np.asarray(idx >= splits.test.index.min())] = SPLIT_TEST

    return panel.assign(**{SPLIT_COLUMN: labels})


def assemble_training_bundle(
    prices_by_ticker: Mapping[str, pd.DataFrame],
    fetch_failures: Mapping[str, str] | None = None,
) -> TrainingBundle:
    failures = dict(fetch_failures or {})
    if not prices_by_ticker:
        raise DatasetError(f"no price data loaded for any ticker: {failures}")

    result = build_panel(prices_by_ticker)
    splits = split_panel(result.panel)
    scaler = FeatureScaler.fit(splits.train)
    dataset = _label_splits(result.panel, splits)

    return TrainingBundle(
        dataset=dataset,
        scaler=scaler,
        excluded={**failures, **result.excluded},
        split_summary=splits.summary(),
    )