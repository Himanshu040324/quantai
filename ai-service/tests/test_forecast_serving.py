"""Step 4.7 tests: artifact export/load, NumPy LSTM, honesty gates, POST /forecast.
Everything is built from tiny synthetic models in tmp_path; the real models/
folder is never touched.
"""
import json
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from modules.forecasting.internal import forecast_router, forecast_service
from modules.forecasting.internal.dataset import FeatureScaler
from modules.forecasting.internal.features import FEATURE_COLUMNS, build_features
from modules.forecasting.internal.inference import (
    ForecastError,
    ModelLoadError,
    forecast_from_prices,
    load_models,
    lstm_forward,
)
from modules.forecasting.internal.meta_model import build_meta_features, fit_ridge_meta
from modules.forecasting.internal.model_export import (
    ExportError,
    convert_lstm_state,
    write_artifacts,
)
from modules.forecasting.internal.xgb_models import tabular_features

N_FEAT = len(FEATURE_COLUMNS)
HIDDEN, LAYERS, LOOKBACK = 4, 2, 60
TODAY = pd.Timestamp("2026-12-07")


def make_prices(n=400, seed=0, end="2026-12-04"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    return pd.DataFrame(
        {
            "adj_close": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "volume": rng.integers(8e5, 1.2e6, n).astype(float),
        },
        index=idx,
    )


def random_lstm_arrays(seed=1):
    rng = np.random.default_rng(seed)
    arrays = {}
    in_size = N_FEAT
    for k in range(LAYERS):
        arrays[f"w_ih_{k}"] = rng.normal(0, 0.3, (4 * HIDDEN, in_size))
        arrays[f"w_hh_{k}"] = rng.normal(0, 0.3, (4 * HIDDEN, HIDDEN))
        arrays[f"b_{k}"] = rng.normal(0, 0.1, 4 * HIDDEN)
        in_size = HIDDEN
    arrays["head_w"] = rng.normal(0, 0.5, (2, HIDDEN))
    arrays["head_b"] = rng.normal(0, 0.1, 2)
    return arrays


def build_artifacts(tmp_path, meta_has_skill=False, vol_beats=False, residual_std=0.07):
    """Write a complete, tiny, self-consistent artifact folder."""
    src = tmp_path / "src"
    src.mkdir()
    feats = build_features(make_prices(500, seed=2))
    scaler = FeatureScaler.fit(feats)
    (src / "scaler.json").write_text(json.dumps(scaler.to_dict()))

    rng = np.random.default_rng(3)
    windows = rng.normal(size=(300, LOOKBACK, N_FEAT)).astype(np.float32)
    tab = tabular_features(windows)
    trend = xgb.XGBClassifier(n_estimators=8, max_depth=2).fit(tab, (rng.random(300) > 0.5).astype(int))
    vol = xgb.XGBRegressor(n_estimators=8, max_depth=2).fit(tab, rng.normal(0, 0.2, 300))
    trend.save_model(str(src / "xgb_trend.json"))
    vol.save_model(str(src / "xgb_vol.json"))

    mx = rng.normal(size=(200, 2))
    meta = fit_ridge_meta(mx, rng.normal(0, 0.05, 200), anchor=0.0125)
    (src / "meta.json").write_text(json.dumps({"model": meta.to_dict()}))

    config = {
        "n_features": N_FEAT, "lookback": LOOKBACK, "hidden_size": HIDDEN, "num_layers": LAYERS,
        "dropout": 0.0, "feature_columns": list(FEATURE_COLUMNS),
        "y_mean": [0.0125, 0.25], "y_std": [0.08, 0.15], "data_generated_at": "2026-11-05T00:00:00",
    }
    out = tmp_path / "models"
    write_artifacts(
        out, random_lstm_arrays(), config,
        src / "xgb_trend.json", src / "xgb_vol.json", src / "meta.json", src / "scaler.json",
        {
            "horizon_days": 20, "lookback": LOOKBACK, "feature_columns": list(FEATURE_COLUMNS),
            "prior_mean_return": 0.0125, "meta_has_skill": meta_has_skill,
            "xgb_vol_beats_persistence": vol_beats, "residual_std_20d": residual_std,
        },
        config["data_generated_at"],
    )
    return out


# ---------------------------------------------------------------- export

def test_convert_lstm_state_sums_biases_and_checks_keys():
    rng = np.random.default_rng(0)
    state = {
        "lstm.weight_ih_l0": rng.normal(size=(16, 3)), "lstm.weight_hh_l0": rng.normal(size=(16, 4)),
        "lstm.bias_ih_l0": np.ones(16), "lstm.bias_hh_l0": 2 * np.ones(16),
        "head.1.weight": rng.normal(size=(2, 4)), "head.1.bias": np.zeros(2),
    }
    out = convert_lstm_state(state, num_layers=1)
    assert np.allclose(out["b_0"], 3.0) and out["head_w"].shape == (2, 4)
    del state["head.1.bias"]
    with pytest.raises(ExportError):
        convert_lstm_state(state, 1)


def test_write_artifacts_records_hashes_for_every_file(tmp_path):
    out = build_artifacts(tmp_path)
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["files"]) == {
        "lstm.npz", "lstm_config.json", "xgb_trend.json", "xgb_vol.json", "meta.json", "scaler.json"
    }
    assert all(len(h) == 64 for h in manifest["files"].values())


def test_write_artifacts_rejects_missing_input(tmp_path):
    with pytest.raises(ExportError):
        write_artifacts(
            tmp_path / "o", random_lstm_arrays(), {}, tmp_path / "nope1", tmp_path / "nope2",
            tmp_path / "nope3", tmp_path / "nope4", {}, None,
        )


# ---------------------------------------------------------------- LSTM numpy

def test_numpy_lstm_matches_torch():
    torch = pytest.importorskip("torch")
    from modules.forecasting.internal.lstm_model import ReturnVolLSTM

    torch.manual_seed(0)
    net = ReturnVolLSTM(N_FEAT, HIDDEN, LAYERS, dropout=0.2).eval()
    state = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    arrays = convert_lstm_state(state, LAYERS)
    x = np.random.default_rng(0).normal(size=(5, 20, N_FEAT)).astype(np.float32)
    with torch.no_grad():
        expected = net(torch.from_numpy(x)).numpy()
    assert np.allclose(lstm_forward(x, arrays, LAYERS), expected, atol=1e-5)


def test_numpy_lstm_is_deterministic_and_batch_independent():
    arrays = random_lstm_arrays()
    x = np.random.default_rng(1).normal(size=(4, 15, N_FEAT))
    full = lstm_forward(x, arrays, LAYERS)
    assert np.allclose(full, lstm_forward(x, arrays, LAYERS))
    assert np.allclose(full[2], lstm_forward(x[2:3], arrays, LAYERS)[0])


# ---------------------------------------------------------------- loading

def test_load_models_roundtrip(tmp_path):
    models = load_models(build_artifacts(tmp_path))
    assert models.lookback == LOOKBACK and models.prior_mean_return == 0.0125
    assert models.info().meta_has_skill is False


def test_load_rejects_missing_manifest(tmp_path):
    with pytest.raises(ModelLoadError, match="export_models"):
        load_models(tmp_path)


def test_load_rejects_tampered_artifact(tmp_path):
    out = build_artifacts(tmp_path)
    (out / "meta.json").write_text('{"model": {}}')
    with pytest.raises(ModelLoadError, match="hash"):
        load_models(out)


def test_load_rejects_missing_artifact(tmp_path):
    out = build_artifacts(tmp_path)
    (out / "xgb_vol.json").unlink()
    with pytest.raises(ModelLoadError, match="missing"):
        load_models(out)


def test_load_rejects_unknown_format_version(tmp_path):
    out = build_artifacts(tmp_path)
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["format_version"] = 99
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ModelLoadError, match="format"):
        load_models(out)


# ---------------------------------------------------------------- forecasting

def forecast(models, prices=None, ticker="SPY"):
    return forecast_from_prices(models, ticker, make_prices() if prices is None else prices, TODAY)


def test_no_skill_gate_serves_prior_mean_and_persistence(tmp_path):
    models = load_models(build_artifacts(tmp_path, meta_has_skill=False, vol_beats=False))
    f = forecast(models)
    assert f.return_source == "prior_mean" and f.expected_return_20d == 0.0125
    assert f.volatility_source == "persistence"
    assert f.volatility_annualised == f.components.persistence_vol
    assert any("no cross-validated skill" in w for w in f.warnings)
    # model outputs are still reported for transparency
    assert np.isfinite([f.components.lstm_return, f.components.meta_return, f.components.xgb_vol]).all()


def test_skill_gate_open_serves_meta_and_xgb_vol(tmp_path):
    models = load_models(build_artifacts(tmp_path, meta_has_skill=True, vol_beats=True))
    f = forecast(models)
    assert f.return_source == "meta_model" and f.expected_return_20d == pytest.approx(f.components.meta_return)
    assert f.volatility_source == "xgboost" and f.volatility_annualised == pytest.approx(f.components.xgb_vol)
    assert not f.warnings


def test_forecast_shape_and_units(tmp_path):
    models = load_models(build_artifacts(tmp_path, residual_std=0.05))
    f = forecast(models)
    assert f.as_of == date(2026, 12, 4) and f.horizon_days == 20
    assert f.expected_return_annualised == pytest.approx(f.expected_return_20d * 252 / 20)
    lo, hi = f.return_interval_95
    assert (hi - lo) / 2 == pytest.approx(1.96 * 0.05)
    assert (lo + hi) / 2 == pytest.approx(f.expected_return_20d)
    assert 0 <= f.components.xgb_trend_proba <= 1 and f.volatility_annualised > 0


def test_forecast_is_deterministic(tmp_path):
    models = load_models(build_artifacts(tmp_path))
    assert forecast(models) == forecast(models)


def test_forecast_uses_only_the_latest_window(tmp_path):
    """Prices older than lookback + indicator warm-up cannot influence the result."""
    models = load_models(build_artifacts(tmp_path, meta_has_skill=True))
    prices = make_prices(500)
    altered = prices.copy()
    altered.iloc[:40] = altered.iloc[:40] * 1.5  # far outside the last-60-row window
    a, b = forecast(models, prices), forecast(models, altered)
    assert a.components.lstm_return == pytest.approx(b.components.lstm_return, abs=0.02)
    # the headline price level of the recent window is untouched
    assert a.as_of == b.as_of


def test_too_little_history_raises_forecast_error(tmp_path):
    models = load_models(build_artifacts(tmp_path))
    with pytest.raises(ForecastError):
        forecast(models, make_prices(100))


def test_gap_inside_window_is_refused(tmp_path):
    models = load_models(build_artifacts(tmp_path))
    prices = make_prices(400)
    gapped = pd.concat([prices.iloc[:-30], prices.iloc[-20:]])  # ~10 missing bars near the end
    assert (np.diff(gapped.index.values.astype("datetime64[D]")).astype(int) > 7).any()
    with pytest.raises(ForecastError, match="gap"):
        forecast(models, gapped)


def test_stale_prices_add_a_warning(tmp_path):
    models = load_models(build_artifacts(tmp_path))
    f = forecast_from_prices(models, "SPY", make_prices(), pd.Timestamp("2027-01-15"))
    assert any("days old" in w for w in f.warnings)


# ---------------------------------------------------------------- API

@dataclass
class Bar:
    date: date
    high: float
    low: float
    adj_close: float
    volume: int


class FakeOhlcv:
    def __init__(self, prices):
        self.bars = [
            Bar(d.date(), r.high, r.low, r.adj_close, int(r.volume)) for d, r in prices.iterrows()
        ]


@pytest.fixture
def api(tmp_path, monkeypatch):
    models = load_models(build_artifacts(tmp_path))
    calls = []

    async def fake_ohlcv(db, ticker, years):
        calls.append(ticker)
        if ticker == "TCS.NS":
            raise RuntimeError("upstream down")
        if ticker == "INFY.NS":
            return FakeOhlcv(make_prices(100))
        return FakeOhlcv(make_prices())

    monkeypatch.setattr(forecast_service, "get_ohlcv_cached", fake_ohlcv)
    monkeypatch.setattr(forecast_router, "get_models", lambda: models)
    return calls


async def test_post_forecast_batch_isolates_failures(client, db, api):
    res = await client.post("/forecast", json={"tickers": ["spy", "TCS.NS", "INFY.NS"]})
    assert res.status_code == 200
    body = res.json()
    by = {r["ticker"]: r for r in body["results"]}
    assert by["SPY"]["status"] == "ok" and by["SPY"]["forecast"]["return_source"] == "prior_mean"
    # SPY was not in the data the models were trained on: labelled, with no measured-error claim
    assert by["SPY"]["forecast"]["validated_on_asset"] is False
    assert by["SPY"]["forecast"]["volatility_typical_error"] is None
    assert any("Unvalidated" in w for w in by["SPY"]["forecast"]["warnings"])
    assert by["TCS.NS"]["status"] == "failed" and "upstream down" in by["TCS.NS"]["error"]
    assert by["INFY.NS"]["status"] == "failed" and by["INFY.NS"]["forecast"] is None
    assert (body["succeeded"], body["failed"]) == (1, 2)
    assert body["model"]["meta_has_skill"] is False


async def test_post_forecast_defaults_to_whole_universe(client, db, api):
    body = (await client.post("/forecast", json={})).json()
    # the fixture makes TCS.NS and INFY.NS fail on purpose; the other 6 succeed
    assert len(body["results"]) == 8
    assert (body["succeeded"], body["failed"]) == (6, 2)


async def test_unknown_ticker_is_400(client, db, api):
    assert (await client.post("/forecast", json={"tickers": ["NOPE"]})).status_code == 400


async def test_years_out_of_range_is_422(client, db, api):
    assert (await client.post("/forecast", json={"years": 1})).status_code == 422


async def test_model_info_endpoint(client, db, api):
    body = (await client.get("/forecast/model")).json()
    assert body["prior_mean_return_20d"] == 0.0125 and "random walk" in body["note"]


async def test_503_when_models_not_exported(client, db, monkeypatch, tmp_path):
    def broken():
        raise ModelLoadError("no manifest.json")

    monkeypatch.setattr(forecast_router, "get_models", broken)
    res = await client.post("/forecast", json={})
    assert res.status_code == 503 and "unavailable" in res.json()["detail"]
    assert (await client.get("/forecast/model")).status_code == 503


async def test_assets_the_models_were_trained_on_stay_validated(client, db, api):
    res = await client.post("/forecast", json={"tickers": ["RELIANCE.NS"]})
    forecast = res.json()["results"][0]["forecast"]
    assert forecast["validated_on_asset"] is True
    assert not any("Unvalidated" in w for w in forecast["warnings"])
