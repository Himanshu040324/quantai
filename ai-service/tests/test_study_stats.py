"""Statistics for the ML study: Diebold-Mariano, Newey-West, Holm, out-of-sample R-squared."""
import math

import numpy as np
import pytest

from modules.forecasting.internal.study_stats import (
    diebold_mariano,
    holm_adjust,
    newey_west_variance_of_mean,
    oos_r2,
    per_date_mean,
)


# ------------------------------------------------------------------ Newey-West

def test_lag_zero_is_the_plain_variance_of_the_mean():
    d = np.random.default_rng(0).normal(size=200)
    assert newey_west_variance_of_mean(d, lag=0) == pytest.approx(d.var(ddof=0) / len(d))


def test_positive_autocorrelation_inflates_the_variance():
    """A 20-day rolling mean of noise overlaps itself: ignoring that understates the variance."""
    noise = np.random.default_rng(1).normal(size=3000)
    overlapping = np.convolve(noise, np.ones(20) / 20, mode="valid")
    naive = newey_west_variance_of_mean(overlapping, lag=0)
    corrected = newey_west_variance_of_mean(overlapping, lag=19)
    assert corrected > 5 * naive  # true inflation is about 20x


def test_newey_west_rejects_bad_input():
    with pytest.raises(ValueError):
        newey_west_variance_of_mean(np.array([1.0]), lag=0)
    with pytest.raises(ValueError):
        newey_west_variance_of_mean(np.arange(5.0), lag=5)


# ------------------------------------------------------------------ Diebold-Mariano

def test_dm_detects_a_clear_improvement():
    rng = np.random.default_rng(2)
    baseline = rng.normal(1.0, 0.1, size=1500)
    candidate = baseline - 0.5 + rng.normal(0, 0.1, size=1500)  # clearly lower loss
    res = diebold_mariano(baseline, candidate, horizon=20)
    assert res.mean_gain > 0.4 and res.p_value < 1e-6 and res.n == 1500


def test_dm_is_exactly_antisymmetric():
    """Swapping the two models must give complementary one-sided p-values."""
    rng = np.random.default_rng(3)
    a = rng.normal(1.0, 0.3, size=800)
    b = a + rng.normal(0.0, 0.2, size=800)
    forward = diebold_mariano(a, b, horizon=20)
    backward = diebold_mariano(b, a, horizon=20)
    assert forward.mean_gain == pytest.approx(-backward.mean_gain)
    assert forward.statistic == pytest.approx(-backward.statistic)
    assert forward.p_value + backward.p_value == pytest.approx(1.0, abs=1e-9)


def test_dm_identical_losses_show_no_evidence():
    x = np.random.default_rng(4).normal(1.0, 0.2, size=500)
    res = diebold_mariano(x, x.copy(), horizon=20)
    assert res.mean_gain == 0.0 and res.p_value == 1.0


def test_dm_overlap_makes_it_more_conservative_than_ignoring_overlap():
    """With overlapping targets the honest p-value is larger than the naive horizon-1 one."""
    rng = np.random.default_rng(5)
    noise = rng.normal(size=3000)
    d = np.convolve(noise, np.ones(20) / 20, mode="valid") + 0.05  # clearly positive gain, overlapped
    base, cand = d + 1.0, np.full_like(d, 1.0)
    honest = diebold_mariano(base, cand, horizon=20).p_value
    naive = diebold_mariano(base, cand, horizon=1).p_value
    assert honest > naive


def test_dm_rejects_bad_input():
    with pytest.raises(ValueError):
        diebold_mariano(np.ones(10), np.ones(11), horizon=1)
    with pytest.raises(ValueError):
        diebold_mariano(np.ones(15), np.ones(15), horizon=20)  # not enough data for the lag
    with pytest.raises(ValueError):
        diebold_mariano(np.ones(50), np.ones(50), horizon=0)


# ------------------------------------------------------------------ Holm

def test_holm_known_values():
    # sorted p: 0.01, 0.03, 0.04 -> 3*0.01, max(0.06, 2*0.03), max(0.06, 1*0.04)
    adjusted = holm_adjust([0.04, 0.01, 0.03])
    assert adjusted == pytest.approx([0.06, 0.03, 0.06])


def test_holm_is_never_below_the_raw_p_value_and_capped_at_one():
    p = np.array([0.2, 0.5, 0.9, 0.001])
    adjusted = holm_adjust(p)
    assert (adjusted >= p - 1e-12).all() and (adjusted <= 1.0).all()


def test_holm_single_value_is_unchanged_and_empty_is_empty():
    assert holm_adjust([0.03]) == pytest.approx([0.03])
    assert len(holm_adjust([])) == 0


# ------------------------------------------------------------------ R-squared, per-date mean

def test_oos_r2_reference_perfect_and_worse():
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    ref = np.full(4, 2.5)
    assert oos_r2(actual, ref, ref) == pytest.approx(0.0)
    assert oos_r2(actual, actual, ref) == pytest.approx(1.0)
    assert oos_r2(actual, np.full(4, 10.0), ref) < 0.0


def test_oos_r2_undefined_when_reference_is_perfect():
    actual = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        oos_r2(actual, np.array([0.0, 0.0]), actual)


def test_per_date_mean_collapses_a_cross_section_to_one_number():
    dates = np.array(["2020-01-02", "2020-01-02", "2020-01-03"], dtype="datetime64[D]")
    out_dates, out = per_date_mean(np.array([1.0, 3.0, 5.0]), dates)
    assert list(out) == [2.0, 5.0] and len(out_dates) == 2
    assert not math.isnan(out.sum())
