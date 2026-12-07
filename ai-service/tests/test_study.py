"""ML study harness: linear models, folds, leak safety, comparison and verdict rules (no I/O)."""
import numpy as np
import pandas as pd
import pytest

from modules.forecasting.internal.constants import EMBARGO_DAYS
from modules.forecasting.internal.dataset import DatasetError, build_panel
from modules.forecasting.internal.study import (
    EWMA_LAMBDA,
    LINEAR_CANDIDATES,
    RETURN_BASELINES,
    StudyConfig,
    VOL_BASELINES,
    make_folds,
    run_study,
)
from modules.forecasting.internal.study_compare import (
    compare_models,
    return_skill_verdict,
    volatility_beats_verdict,
)
from modules.forecasting.internal.study_models import (
    elastic_net_fit,
    ridge_fit,
    select_by_validation,
)

CFG = StudyConfig(min_train_dates=250, test_block=80)


# ------------------------------------------------------------------ linear models

def _linear_data(n=400, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    y = 1.5 * x[:, 0] - 2.0 * x[:, 1] + 0.7 + rng.normal(0, noise, n)
    return x, y


def test_ridge_recovers_known_coefficients_with_a_tiny_penalty():
    x, y = _linear_data()
    model = ridge_fit(x, y, alpha=1e-6)
    assert model.weights == pytest.approx([1.5, -2.0, 0.0, 0.0], abs=0.05)
    assert model.intercept == pytest.approx(0.7, abs=0.05)


def test_a_larger_ridge_penalty_shrinks_the_weights():
    x, y = _linear_data()
    assert np.linalg.norm(ridge_fit(x, y, 1e4).weights) < np.linalg.norm(ridge_fit(x, y, 1.0).weights)


def test_elastic_net_with_zero_l1_equals_ridge_with_n_times_alpha():
    x, y = _linear_data(n=300)
    en = elastic_net_fit(x, y, alpha=0.05, l1_ratio=0.0)
    rd = ridge_fit(x, y, alpha=0.05 * len(y))
    assert en.weights == pytest.approx(rd.weights, abs=1e-6)
    assert en.intercept == pytest.approx(rd.intercept, abs=1e-6)


def test_elastic_net_drops_irrelevant_features_and_a_huge_penalty_drops_all():
    x, y = _linear_data()
    sparse = elastic_net_fit(x, y, alpha=0.05, l1_ratio=1.0)
    assert sparse.weights[2] == 0.0 and sparse.weights[3] == 0.0 and abs(sparse.weights[0]) > 1.0
    flat = elastic_net_fit(x, y, alpha=1e3, l1_ratio=0.5)
    assert (flat.weights == 0.0).all() and flat.intercept == pytest.approx(y.mean())


def test_linear_models_reject_bad_input():
    x, y = _linear_data(n=50)
    with pytest.raises(ValueError):
        ridge_fit(x, y[:-1], 1.0)
    with pytest.raises(ValueError):
        ridge_fit(x, y, -1.0)
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        elastic_net_fit(bad, y, 0.1)
    with pytest.raises(ValueError):
        elastic_net_fit(x, y, 0.1, l1_ratio=1.5)


def test_selection_uses_validation_data_and_prefers_the_larger_penalty_on_ties():
    x, y = _linear_data(n=300)
    x_val, y_val = _linear_data(n=200, seed=1)
    model, alpha = select_by_validation(lambda a: ridge_fit(x, y, a), (1e-3, 1.0, 1e6), x_val, y_val)
    assert alpha in (1e-3, 1.0)  # a penalty of 1e6 flattens the model and cannot win here
    # identical candidates tie: the larger penalty is returned
    _, tie_alpha = select_by_validation(lambda a: ridge_fit(x, y, 1.0), (0.5, 2.0, 1.0), x_val, y_val)
    assert tie_alpha == 2.0
    with pytest.raises(ValueError):
        select_by_validation(lambda a: ridge_fit(x, y, a), (), x_val, y_val)


# ------------------------------------------------------------------ folds

def test_folds_are_expanding_embargoed_and_disjoint():
    folds = make_folds(900, CFG)
    assert len(folds) >= 4
    for f in folds:
        assert f.fit_end <= f.val_start - EMBARGO_DAYS
        assert f.val_end <= f.test_start - EMBARGO_DAYS
        assert f.test_start < f.test_end <= 900
    for earlier, later in zip(folds, folds[1:]):
        assert earlier.test_end == later.test_start      # test blocks tile the tail with no gap or overlap
        assert later.fit_end > earlier.fit_end           # expanding window


def test_too_little_history_is_refused():
    with pytest.raises(DatasetError, match="too few"):
        make_folds(300, CFG)


# ------------------------------------------------------------------ harness

def garch_like_frame(seed: int, n: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    log_vol = np.empty(n)
    log_vol[0] = np.log(0.01)
    for t in range(1, n):
        log_vol[t] = 0.97 * log_vol[t - 1] + 0.03 * np.log(0.01) + 0.15 * rng.normal()
    rets = np.exp(log_vol) * rng.normal(size=n)
    close = 100 * np.exp(np.cumsum(rets))
    spread = np.exp(log_vol) * 1.5
    return pd.DataFrame(
        {"adj_close": close, "high": close * (1 + spread), "low": close * (1 - spread),
         "volume": rng.integers(1_000, 2_000, n).astype(float)},
        index=pd.bdate_range("2015-01-01", periods=n),
    )


@pytest.fixture(scope="module")
def frames():
    return {f"T{i}": garch_like_frame(i) for i in range(3)}


@pytest.fixture(scope="module")
def result(frames):
    return run_study(frames, CFG)


def test_tables_have_every_model_on_the_same_rows(result):
    for table, baselines in ((result.returns, RETURN_BASELINES), (result.vol, VOL_BASELINES)):
        for col in (*baselines, *LINEAR_CANDIDATES, "actual", "date", "ticker", "fold"):
            assert col in table.columns
        assert table.notna().all().all()
    keys = ["date", "ticker", "fold"]
    assert result.returns[keys].equals(result.vol[keys])
    assert len(result.folds) == result.returns["fold"].nunique() >= 4


def test_actuals_are_the_panels_targets(result, frames):
    panel = build_panel(frames).panel.reset_index()
    ret = result.returns.merge(panel, on=["date", "ticker"])
    vol = result.vol.merge(panel, on=["date", "ticker"])
    assert len(ret) == len(result.returns)
    assert np.allclose(ret["actual"], ret["fwd_return"])
    assert np.allclose(vol["actual"], vol["fwd_vol"])
    assert np.allclose(vol["persistence"], vol["vol_20d"])


def test_historical_mean_is_constant_per_ticker_within_a_fold_and_zero_is_zero(result):
    spread = result.returns.groupby(["fold", "ticker"])["hist_mean"].nunique()
    assert (spread == 1).all()
    assert (result.returns["zero"] == 0.0).all()


def test_ewma_matches_a_hand_computed_riskmetrics_series(result, frames):
    ticker = "T1"
    close = frames[ticker]["adj_close"].to_numpy()
    r = np.diff(np.log(close))
    var, series = None, [np.nan]
    for x in r:
        var = x * x if var is None else EWMA_LAMBDA * var + (1 - EWMA_LAMBDA) * x * x
        series.append(np.sqrt(252 * var))
    expected = pd.Series(series, index=frames[ticker].index)
    rows = result.vol[result.vol["ticker"] == ticker]
    assert np.allclose(rows["ewma"].to_numpy(), expected.reindex(rows["date"]).to_numpy(), rtol=1e-9)


def test_volatility_predictions_are_positive(result):
    for col in (*VOL_BASELINES, *LINEAR_CANDIDATES):
        assert (result.vol[col] > 0).all()


def test_study_is_deterministic(frames, result):
    again = run_study(frames, CFG)
    pd.testing.assert_frame_equal(again.returns, result.returns)
    pd.testing.assert_frame_equal(again.vol, result.vol)


def test_the_first_fold_cannot_see_the_future(frames, result):
    """Scrambling prices long after fold 0 must leave every fold-0 prediction unchanged."""
    scrambled = {}
    for ticker, frame in frames.items():
        f = frame.copy()
        cut = int(len(f) * 0.75)
        rng = np.random.default_rng(99)
        f.iloc[cut:, f.columns.get_loc("adj_close")] *= np.exp(rng.normal(0, 0.5, len(f) - cut))
        scrambled[ticker] = f
    other = run_study(scrambled, CFG)
    for mine, theirs in ((result.returns, other.returns), (result.vol, other.vol)):
        a = mine[mine["fold"] == 0].reset_index(drop=True)
        b = theirs[theirs["fold"] == 0].reset_index(drop=True)
        model_cols = [c for c in a.columns if c not in ("date", "ticker", "fold", "actual")]
        pd.testing.assert_frame_equal(a[["date", "ticker", *model_cols]], b[["date", "ticker", *model_cols]])


# ------------------------------------------------------------------ comparison and verdicts

def _synthetic_table(candidate_noise: float, seed=0, n_dates=600, tickers=("A", "B", "C")):
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.bdate_range("2018-01-01", periods=n_dates).to_numpy(), len(tickers))
    n = len(dates)
    actual = rng.normal(0.0, 0.05, n)
    return pd.DataFrame({
        "date": dates,
        "ticker": np.tile(list(tickers), n_dates),
        "fold": (np.arange(n) // (n // 4)).clip(max=3),
        "actual": actual,
        "ref": np.zeros(n),
        "cand": actual + rng.normal(0.0, candidate_noise, n),   # candidate_noise = how wrong it is
    })


def test_a_clearly_better_candidate_passes_every_criterion():
    cmp = compare_models(_synthetic_table(0.005), "cand", "ref", "squared", n_boot=100)
    assert cmp["mean_gain"] > 0 and cmp["oos_r2_vs_reference"] > 0.9
    assert cmp["gain_ci95"][0] > 0 and cmp["dm_p_value"] < 1e-6 and cmp["win_fraction"] == 1.0
    verdict = return_skill_verdict(cmp)
    assert verdict["has_skill"] is True and all(verdict["criteria"].values())
    assert cmp["assets_significant_after_holm"] == 3


def test_a_clearly_worse_candidate_has_no_skill():
    cmp = compare_models(_synthetic_table(0.2), "cand", "ref", "squared", n_boot=100)
    assert cmp["mean_gain"] < 0 and cmp["oos_r2_vs_reference"] < 0
    verdict = return_skill_verdict(cmp)
    assert verdict["has_skill"] is False and verdict["criteria"]["oos_r2_above_zero"] is False
    assert cmp["assets_significant_after_holm"] == 0


def test_holm_adjusted_p_values_are_never_below_raw():
    cmp = compare_models(_synthetic_table(0.02), "cand", "ref", "squared", n_boot=100)
    for a in cmp["per_asset"]:
        assert a["p_value_holm"] >= a["p_value"] - 1e-12


def test_return_rule_requires_all_criteria_and_the_bonferroni_threshold():
    cmp = compare_models(_synthetic_table(0.005), "cand", "ref", "squared", n_boot=100)
    weakened = {**cmp, "dm_p_value": 0.02}          # significant at 5% but not after Bonferroni over 5
    verdict = return_skill_verdict(weakened, n_candidates=5)
    assert verdict["criteria"]["dm_p_below_bonferroni"] is False and verdict["has_skill"] is False
    assert return_skill_verdict(weakened, n_candidates=1)["criteria"]["dm_p_below_bonferroni"] is True
    folds_short = {**cmp, "win_fraction": 0.5}
    assert return_skill_verdict(folds_short)["has_skill"] is False


def test_volatility_rule_needs_interval_above_zero_and_enough_folds():
    cmp = compare_models(_synthetic_table(0.005), "cand", "ref", "absolute", n_boot=100)
    assert volatility_beats_verdict(cmp)["beats_reference"] is True
    assert volatility_beats_verdict({**cmp, "win_fraction": 0.4})["beats_reference"] is False
    assert volatility_beats_verdict({**cmp, "gain_ci95": [-0.001, 0.01]})["beats_reference"] is False


def test_compare_validates_inputs():
    table = _synthetic_table(0.01)
    with pytest.raises(KeyError):
        compare_models(table, "missing", "ref", "squared", n_boot=50)
    with pytest.raises(ValueError):
        compare_models(table, "cand", "ref", "cubic", n_boot=50)


def test_stage_report_has_every_comparison_and_follows_the_rules(result):
    from modules.forecasting.internal.study_compare import build_stage_report

    report = build_stage_report(result, n_boot=100)
    assert report["n_folds"] == len(result.folds) and report["n_test_rows"] == len(result.returns)
    assert set(report["returns"]["comparisons"]) == {
        "zero", "ridge", "elastic_net", "xgboost", "ensemble"}
    assert set(report["volatility"]["comparisons"]) == {
        "ar1_logvol", "ewma", "ridge", "elastic_net", "xgboost", "ensemble"}
    assert set(report["volatility"]["beyond_mean_reversion"]) == {
        f"{c}_vs_{b}" for c in ("ridge", "elastic_net", "xgboost", "ensemble")
        for b in ("ar1_logvol", "ewma")
    }
    for name, verdict in report["returns"]["skill_verdicts"].items():
        assert verdict["has_skill"] == all(verdict["criteria"].values())
        cmp = report["returns"]["comparisons"][name]
        assert verdict["criteria"]["oos_r2_above_zero"] == (cmp["oos_r2_vs_reference"] > 0)
    import json
    json.dumps(report)  # must be serialisable as-is


def test_xgboost_and_ensemble_columns_exist_and_ensemble_is_the_member_mean(result):
    from modules.forecasting.internal.study import ENSEMBLE_MEMBERS

    for table in (result.returns, result.vol):
        assert {"xgboost", "ensemble"} <= set(table.columns)
        assert table[["xgboost", "ensemble"]].notna().all().all()
        assert np.allclose(table["ensemble"], table[list(ENSEMBLE_MEMBERS)].mean(axis=1))
    assert (result.vol["xgboost"] > 0).all()
