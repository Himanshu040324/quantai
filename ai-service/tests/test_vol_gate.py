"""Step 8.2: the volatility gate override and honest forecast labelling.

The gate may be opened by a walk-forward report only if the pre-registered
rule is re-verified from the report's own numbers; a report whose summary
flag says "true" but whose numbers fail must NOT open it.
"""
import json

import pytest

from modules.forecasting.internal.inference import forecast_from_prices, load_models
from modules.forecasting.internal.model_export import ExportError, decide_vol_gate
from tests.test_forecast_serving import TODAY, build_artifacts, make_prices


def report(**over):
    base = {
        "n_folds": 28, "mae_persistence": 0.0823, "mae_xgboost": 0.0685,
        "mae_gain_ci95": [0.0107, 0.0181], "win_fraction": 0.964,
        "rule": {"min_win_fraction": 0.6, "requires_ci_lower_bound_above_zero": True},
        "xgboost_beats_persistence": True,
    }
    base.update(over)
    return base


def test_no_report_keeps_validation_verdict():
    assert decide_vol_gate(False, None)["beats"] is False
    assert decide_vol_gate(True, None) == {"beats": True, "source": "validation_split", "evidence": None}


def test_passing_report_opens_the_gate_and_records_evidence():
    d = decide_vol_gate(False, report())
    assert d["beats"] is True and d["source"] == "walk_forward_override"
    assert d["evidence"]["mae_xgboost"] == 0.0685 and d["evidence"]["n_folds"] == 28


@pytest.mark.parametrize("over", [
    {"mae_gain_ci95": [-0.001, 0.02]},   # CI includes zero
    {"mae_gain_ci95": [0.0, 0.02]},      # boundary is not "above zero"
    {"win_fraction": 0.59},              # below the pre-registered minimum
])
def test_failing_numbers_never_open_the_gate_even_if_flag_says_true(over):
    d = decide_vol_gate(False, report(**over))   # summary flag stays True in the fixture
    assert d["beats"] is False and d["source"] == "validation_split"


def test_failing_report_does_not_close_a_gate_validation_already_opened():
    assert decide_vol_gate(True, report(win_fraction=0.1))["beats"] is True


def test_malformed_report_is_rejected():
    with pytest.raises(ExportError):
        decide_vol_gate(False, {"n_folds": 3})


def test_closed_gate_labels_persistence_and_no_error_band(tmp_path):
    models = load_models(build_artifacts(tmp_path, vol_beats=False))
    f = forecast_from_prices(models, "SPY", make_prices(), TODAY)
    assert f.volatility_source == "persistence" and f.volatility_typical_error is None
    assert f.return_reason == "no_demonstrated_skill_prior_mean"
    assert models.info().xgb_vol_gate_source == "validation_split"
    assert models.info().xgb_vol_typical_error is None


def test_open_gate_exposes_measured_error_band(tmp_path):
    out = build_artifacts(tmp_path, meta_has_skill=True, vol_beats=True)
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["xgb_vol_gate"] = decide_vol_gate(False, report())
    (out / "manifest.json").write_text(json.dumps(manifest))
    models = load_models(out)
    f = forecast_from_prices(models, "SPY", make_prices(), TODAY)
    assert f.volatility_source == "xgboost" and f.volatility_typical_error == pytest.approx(0.0685)
    assert f.return_reason == "meta_model_has_cv_skill"
    assert models.info().xgb_vol_gate_source == "walk_forward_override"


def _study(ci_low=0.007, win=0.97):
    return {
        "first_test_date": "2008-03-05",
        "last_test_date": "2026-11-05",
        "volatility": {"comparisons": {"xgboost": {
            "n_folds": 39, "per_asset": [{}] * 16, "mean_loss_reference": 0.066,
            "mean_loss_candidate": 0.0565, "gain_ci95": [ci_low, 0.013], "win_fraction": win,
        }}},
    }


def test_study_report_opens_the_gate_and_records_its_row():
    d = decide_vol_gate(False, report(), _study())
    assert d["beats"] is True and d["source"] == "ml_study"
    assert d["evidence"]["row"] == "volatility.comparisons.xgboost" and d["evidence"]["n_assets"] == 16


def test_failing_study_report_never_opens_the_gate():
    for bad in (_study(ci_low=-0.001), _study(win=0.5)):
        d = decide_vol_gate(False, report(), bad)
        assert d["beats"] is False and d["source"] == "validation_split"
        assert d["evidence"]["passes"] is False


def test_malformed_study_report_is_an_error():
    with pytest.raises(ExportError):
        decide_vol_gate(False, None, {"volatility": {}})
