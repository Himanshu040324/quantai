"""The final-evaluation scorer runs the exported models on a split and the
once-only guard refuses a second run. Uses synthetic artifacts/windows."""
import json

import numpy as np
import pandas as pd
import pytest

from modules.forecasting.internal.inference import load_models
from modules.forecasting.internal.windows import WindowedSplit
from scripts import final_evaluation
from tests.test_forecast_serving import LOOKBACK, N_FEAT, build_artifacts


def fake_split(n_dates=90, per_date=3, seed=0):
    rng = np.random.default_rng(seed)
    n = n_dates * per_date
    dates = np.repeat(pd.bdate_range("2026-01-01", periods=n_dates).values, per_date)
    y = np.column_stack([rng.normal(0.01, 0.07, n), rng.uniform(0.15, 0.4, n)])
    return WindowedSplit(
        x=rng.normal(size=(n, LOOKBACK, N_FEAT)).astype(np.float32),
        y=y,
        trend_up=(y[:, 0] > 0).astype(int),
        meta=pd.DataFrame({
            "date": pd.to_datetime(dates),
            "ticker": ["T"] * n,
            "ret_20d": rng.normal(0, 0.05, n),
            "vol_20d": rng.uniform(0.15, 0.4, n),
        }),
    )


def test_evaluate_exported_models_reports_every_model(tmp_path):
    models = load_models(build_artifacts(tmp_path))
    result = final_evaluation.evaluate_exported_models(models, fake_split(seed=1), fake_split(seed=2))

    returns = result["return_forecasts"]["return"]
    assert {"train_mean", "momentum_20d", "lstm", "meta", "served"} <= set(returns)
    assert result["served_return_source"] == "prior_mean" and result["served_vol_source"] == "persistence"
    assert "trend" in result["xgboost"] and "beats_persistence" in result["lstm_vol_vs_persistence"]
    # when the gate is closed, what is served IS the train-mean prior, so metrics must agree
    served, mean = returns["served"], returns["train_mean"]
    assert served["rmse"] == pytest.approx(mean["rmse"], rel=0.05)


def test_report_is_json_serialisable_even_with_nan_metrics(tmp_path):
    models = load_models(build_artifacts(tmp_path))
    result = final_evaluation.evaluate_exported_models(models, fake_split(seed=1), fake_split(seed=2))
    json.dumps(final_evaluation._clean(result))  # NaN ICs of constant forecasts become null


def test_second_run_is_refused_without_force(tmp_path, monkeypatch, capsys):
    out = tmp_path / "reports" / "final.json"
    out.parent.mkdir()
    out.write_text("{}")
    monkeypatch.setattr("sys.argv", ["final_evaluation", "--out", str(out)])
    assert final_evaluation.main() == 2
    assert "already" in capsys.readouterr().out
    assert out.read_text() == "{}"   # untouched
