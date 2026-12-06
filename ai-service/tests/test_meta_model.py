"""Step 4.6 tests: ridge meta-model, blocked time-series CV, evaluation verdict
and base-model inference helpers. Synthetic data only; no Mongo, no network."""
import numpy as np
import pytest

from modules.forecasting.internal.meta_evaluation import evaluate_meta_forecast
from modules.forecasting.internal.meta_model import (
    META_FEATURES,
    MetaModelError,
    RidgeMeta,
    build_meta_features,
    cross_val_predict,
    expanding_time_folds,
    fit_ridge_meta,
)


def make_dates(n_dates=240, per_date=3):
    base = np.datetime64("2024-01-01")
    return np.repeat(base + np.arange(n_dates), per_date)


def synthetic(n_dates=240, per_date=3, signal=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n = n_dates * per_date
    lstm = rng.normal(0.0, 0.05, n)
    edge = rng.normal(0.0, 0.1, n)
    noise = rng.normal(0.0, 0.06, n)
    y = signal * lstm + noise
    return np.column_stack([lstm, edge]), y, make_dates(n_dates, per_date)


# ---------- features ----------

def test_build_meta_features_centres_trend_proba():
    x = build_meta_features(np.array([0.01, -0.02]), np.array([0.7, 0.4]))
    assert x.shape == (2, 2)
    assert x[:, 1] == pytest.approx([0.2, -0.1])
    assert META_FEATURES == ("lstm_return", "xgb_trend_edge")


def test_build_meta_features_rejects_mismatched_lengths():
    with pytest.raises(MetaModelError):
        build_meta_features(np.zeros(3), np.zeros(4))


# ---------- ridge fit ----------

def test_recovers_a_real_signal():
    x, y, _ = synthetic(signal=1.0)
    model = fit_ridge_meta(x, y)
    raw = model.raw_coefficients()
    # penalty = n on standardised features halves an orthogonal slope: 1.0 -> ~0.5
    assert 0.4 < raw["lstm_return"] < 0.6
    weak = fit_ridge_meta(x, y, alpha_per_sample=0.001).raw_coefficients()
    assert weak["lstm_return"] == pytest.approx(1.0, abs=0.1)
    assert abs(raw["xgb_trend_edge"]) < 0.15  # the irrelevant feature gets ~0
    assert np.corrcoef(model.predict(x), y)[0, 1] > 0.3


def test_pure_noise_collapses_to_the_anchor():
    x, y, _ = synthetic(signal=0.0)
    model = fit_ridge_meta(x, y, anchor=0.0125)
    pred = model.predict(x)
    assert model.intercept == pytest.approx(0.0125)
    assert pred.mean() == pytest.approx(0.0125, abs=1e-3)
    assert pred.std() < 0.005   # predictions barely move off the prior


def test_anchor_defaults_to_sample_mean():
    x, y, _ = synthetic()
    assert fit_ridge_meta(x, y).intercept == pytest.approx(y.mean())


def test_anchor_does_not_change_slopes():
    x, y, _ = synthetic(signal=1.0)
    a, b = fit_ridge_meta(x, y), fit_ridge_meta(x, y, anchor=0.5)
    assert np.allclose(a.coef, b.coef)


def test_stronger_penalty_shrinks_coefficients():
    x, y, _ = synthetic(signal=1.0)
    weak = fit_ridge_meta(x, y, alpha_per_sample=0.01)
    strong = fit_ridge_meta(x, y, alpha_per_sample=20.0)
    assert abs(strong.coef[0]) < abs(weak.coef[0])


def test_constant_feature_gets_zero_weight_not_nan():
    x, y, _ = synthetic(signal=1.0)
    x[:, 1] = 0.3
    model = fit_ridge_meta(x, y)
    assert np.isfinite(model.predict(x)).all()
    assert model.coef[1] == pytest.approx(0.0)


def test_dict_roundtrip_preserves_predictions():
    x, y, _ = synthetic(signal=1.0)
    model = fit_ridge_meta(x, y, anchor=0.01)
    again = RidgeMeta.from_dict(model.to_dict())
    assert np.allclose(model.predict(x), again.predict(x))


@pytest.mark.parametrize("bad", ["few", "nan", "shape"])
def test_fit_and_predict_validate_inputs(bad):
    x, y, _ = synthetic()
    if bad == "few":
        with pytest.raises(MetaModelError):
            fit_ridge_meta(x[:20], y[:20])
    elif bad == "nan":
        x[0, 0] = np.nan
        with pytest.raises(MetaModelError):
            fit_ridge_meta(x, y)
    else:
        model = fit_ridge_meta(x, y)
        with pytest.raises(MetaModelError):
            model.predict(np.zeros((5, 3)))


# ---------- blocked time-series folds ----------

def test_folds_are_chronological_embargoed_and_disjoint():
    dates = make_dates()
    folds = expanding_time_folds(dates, n_folds=6, embargo_days=30)
    assert folds
    first_test_start = dates[folds[0][1]].min()
    for train_idx, test_idx in folds:
        assert set(train_idx).isdisjoint(test_idx)
        # every training row is at least `embargo` days before the test fold
        gap = dates[test_idx].min() - dates[train_idx].max()
        assert gap > np.timedelta64(30, "D")
    # the earliest chunk is never a test fold, and test folds do not overlap
    assert dates.min() < first_test_start
    all_test = np.concatenate([t for _, t in folds])
    assert len(all_test) == len(set(all_test))


def test_folds_expand_over_time():
    folds = expanding_time_folds(make_dates(), n_folds=6)
    sizes = [len(tr) for tr, _ in folds]
    assert sizes == sorted(sizes)


def test_folds_reject_too_few_dates():
    with pytest.raises(MetaModelError):
        expanding_time_folds(make_dates(n_dates=4), n_folds=6)


def test_cross_val_predict_marks_uncovered_rows_nan():
    x, y, d = synthetic()
    pred, covered = cross_val_predict(x, y, d)
    assert covered.any() and not covered.all()
    assert np.isnan(pred[~covered]).all() and np.isfinite(pred[covered]).all()
    assert not covered[d == d.min()].any()   # first date can never be out-of-sample


def test_cross_val_never_uses_future_rows():
    """Poison every row from the last chunk onward; earlier folds must not change."""
    x, y, d = synthetic(signal=1.0)
    pred_a, _ = cross_val_predict(x, y, d)
    cut = np.unique(d)[-40]
    y2 = y.copy()
    y2[d >= cut] += 100.0
    pred_b, covered = cross_val_predict(x, y2, d)
    early = covered & (d < cut - np.timedelta64(31, "D"))
    assert early.any()
    assert np.allclose(pred_a[early], pred_b[early])


# ---------- evaluation verdict ----------

def _evaluate(x, y, d, signal_pred):
    ref = np.full(len(y), 0.0)
    return evaluate_meta_forecast(
        y, d, {"train_mean": ref, "meta": signal_pred}, reference=ref
    )


def test_verdict_has_skill_for_a_genuinely_good_forecast():
    x, y, d = synthetic(signal=1.0)
    result = _evaluate(x, y, d, 1.0 * x[:, 0])   # the true signal
    assert result["meta_vs_train_mean"]["has_skill"] is True
    assert result["meta_vs_train_mean"]["mse_gain"] > 0


def test_verdict_no_skill_when_forecast_equals_reference():
    x, y, d = synthetic()
    result = _evaluate(x, y, d, np.zeros(len(y)))
    v = result["meta_vs_train_mean"]
    assert v["has_skill"] is False and v["mse_gain"] == pytest.approx(0.0)


def test_verdict_no_skill_for_a_noise_forecast():
    x, y, d = synthetic()
    noise = np.random.default_rng(5).normal(0, 0.05, len(y))
    assert _evaluate(x, y, d, noise)["meta_vs_train_mean"]["has_skill"] is False


def test_end_to_end_cv_on_noise_does_not_claim_skill():
    x, y, d = synthetic(signal=0.0, seed=3)
    pred, covered = cross_val_predict(x, y, d, anchor=0.0)
    result = _evaluate(x[covered], y[covered], d[covered], pred[covered])
    assert result["meta_vs_train_mean"]["has_skill"] is False


def test_end_to_end_cv_on_real_signal_finds_skill():
    x, y, d = synthetic(signal=1.0, seed=4)
    pred, covered = cross_val_predict(x, y, d, anchor=0.0)
    result = _evaluate(x[covered], y[covered], d[covered], pred[covered])
    assert result["meta_vs_train_mean"]["has_skill"] is True


# ---------- base-model inference helpers ----------

def test_xgb_trend_proba_matches_saved_model(tmp_path):
    xgb = pytest.importorskip("xgboost")
    from modules.forecasting.internal.base_predictions import xgb_trend_proba
    from modules.forecasting.internal.xgb_models import tabular_features

    rng = np.random.default_rng(0)
    windows = rng.normal(size=(200, 10, 4)).astype(np.float32)
    labels = (windows[:, -1, 0] > 0).astype(int)
    model = xgb.XGBClassifier(n_estimators=10, max_depth=2)
    model.fit(tabular_features(windows), labels)
    path = tmp_path / "trend.json"
    model.save_model(str(path))

    proba = xgb_trend_proba(windows, path)
    assert proba.shape == (200,) and ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba, model.predict_proba(tabular_features(windows))[:, 1], atol=1e-6)


def test_lstm_predict_denormalises_and_checks_shape(tmp_path):
    torch = pytest.importorskip("torch")
    from modules.forecasting.internal.base_predictions import lstm_predict
    from modules.forecasting.internal.lstm_model import ReturnVolLSTM

    cfg = {
        "n_features": 4, "lookback": 10, "hidden_size": 8, "num_layers": 2, "dropout": 0.0,
        "y_mean": [0.01, 0.25], "y_std": [0.08, 0.15],
    }
    net = ReturnVolLSTM(4, 8, 2, 0.0)
    path = tmp_path / "lstm.pt"
    torch.save({"state_dict": net.state_dict(), "config": cfg}, path)

    x = np.random.default_rng(1).normal(size=(6, 10, 4)).astype(np.float32)
    out = lstm_predict(x, path)
    assert out.shape == (6, 2)
    net.eval()
    with torch.no_grad():
        z = net(torch.from_numpy(x)).numpy()
    assert np.allclose(out, z * np.array([0.08, 0.15]) + np.array([0.01, 0.25]), atol=1e-5)

    with pytest.raises(ValueError):
        lstm_predict(x[:, :5, :], path)
