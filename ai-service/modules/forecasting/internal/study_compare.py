"""Model-vs-reference comparison and the protocol's decision rules (docs/ML_Study_Protocol.md).

Inputs are the prediction tables from `study.run_study` (columns: date, ticker, fold, actual,
and one column per model). Pure NumPy/pandas.

Loss: squared error for returns, absolute error for volatility (the primary metrics in the
protocol). A "gain" is reference loss minus candidate loss, so positive favours the candidate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.forecasting.internal.metrics import block_bootstrap_mean_ci
from modules.forecasting.internal.study_stats import (
    diebold_mariano,
    holm_adjust,
    oos_r2,
    per_date_mean,
)

HORIZON = 20
ALPHA = 0.05
MIN_WIN_FRACTION = 0.6
BOOT_BLOCK = 20
BOOT_RESAMPLES = 2000
BOOT_SEED = 42
N_RETURN_CANDIDATES = 5   # Ridge, ElasticNet, XGBoost, LSTM, ensemble (fixed in the protocol)

CANDIDATES = ("ridge", "elastic_net", "xgboost", "ensemble")   # LSTM joins when its predictions exist
LOSS_KINDS = ("squared", "absolute")


def _loss(kind: str, actual: np.ndarray, pred: np.ndarray) -> np.ndarray:
    err = np.asarray(actual, dtype=float) - np.asarray(pred, dtype=float)
    if kind == "squared":
        return err**2
    if kind == "absolute":
        return np.abs(err)
    raise ValueError(f"unknown loss kind: {kind}")


def compare_models(
    frame: pd.DataFrame,
    candidate: str,
    reference: str,
    loss: str,
    n_boot: int = BOOT_RESAMPLES,
) -> dict:
    """Pooled and per-asset comparison of `candidate` against `reference`."""
    for col in (candidate, reference, "actual", "date", "ticker", "fold"):
        if col not in frame.columns:
            raise KeyError(f"column {col!r} missing from the prediction table")
    frame = frame.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)
    actual = frame["actual"].to_numpy(dtype=float)
    loss_ref = _loss(loss, actual, frame[reference].to_numpy())
    loss_cand = _loss(loss, actual, frame[candidate].to_numpy())
    gain = loss_ref - loss_cand
    dates = frame["date"].to_numpy()

    # pooled: one number per date (assets on a date are one cross-section)
    _, ref_by_date = per_date_mean(loss_ref, dates)
    _, cand_by_date = per_date_mean(loss_cand, dates)
    dm = diebold_mariano(ref_by_date, cand_by_date, horizon=HORIZON)
    ci_low, ci_high = block_bootstrap_mean_ci(
        gain, dates, block_len=BOOT_BLOCK, n_boot=n_boot, seed=BOOT_SEED
    )

    fold_gain = pd.Series(gain).groupby(frame["fold"].to_numpy()).mean()
    folds_won = int((fold_gain > 0).sum())

    out: dict = {
        "candidate": candidate,
        "reference": reference,
        "loss": loss,
        "n_rows": int(len(frame)),
        "n_dates": int(len(ref_by_date)),
        "mean_loss_reference": float(loss_ref.mean()),
        "mean_loss_candidate": float(loss_cand.mean()),
        "mean_gain": float(gain.mean()),
        "relative_gain": float(gain.mean() / loss_ref.mean()) if loss_ref.mean() > 0 else None,
        "gain_ci95": [ci_low, ci_high],
        "dm_statistic": dm.statistic,
        "dm_p_value": dm.p_value,
        "n_folds": int(len(fold_gain)),
        "folds_won": folds_won,
        "win_fraction": folds_won / len(fold_gain),
    }
    if loss == "squared":
        out["oos_r2_vs_reference"] = oos_r2(actual, frame[candidate].to_numpy(), frame[reference].to_numpy())
        out["direction_accuracy"] = float(np.mean((frame[candidate].to_numpy() > 0) == (actual > 0)))
        out["base_rate_up"] = float(np.mean(actual > 0))

    # per asset, Holm-corrected across assets
    per_asset = []
    for ticker, part in frame.groupby("ticker", sort=True):
        part_gain_ref = loss_ref[part.index]
        part_gain_cand = loss_cand[part.index]
        if len(part) <= HORIZON:
            continue
        res = diebold_mariano(part_gain_ref, part_gain_cand, horizon=HORIZON)
        per_asset.append({"ticker": ticker, "n": res.n, "mean_gain": res.mean_gain, "p_value": res.p_value})
    adjusted = holm_adjust([a["p_value"] for a in per_asset])
    for entry, p_adj in zip(per_asset, adjusted):
        entry["p_value_holm"] = float(p_adj)
        entry["significant_after_holm"] = bool(p_adj < ALPHA and entry["mean_gain"] > 0)
    out["per_asset"] = per_asset
    out["assets_significant_after_holm"] = int(sum(a["significant_after_holm"] for a in per_asset))
    return out


def return_skill_verdict(cmp: dict, n_candidates: int = N_RETURN_CANDIDATES) -> dict:
    """Protocol rule for return skill: ALL four criteria must hold."""
    criteria = {
        "oos_r2_above_zero": bool(cmp["oos_r2_vs_reference"] > 0),
        "bootstrap_ci_lower_above_zero": bool(cmp["gain_ci95"][0] > 0),
        "dm_p_below_bonferroni": bool(cmp["dm_p_value"] < ALPHA / n_candidates),
        "wins_at_least_60pct_of_folds": bool(cmp["win_fraction"] >= MIN_WIN_FRACTION),
    }
    return {
        "criteria": criteria,
        "bonferroni_threshold": ALPHA / n_candidates,
        "has_skill": all(criteria.values()),
    }


def volatility_beats_verdict(cmp: dict) -> dict:
    """Existing rule: pooled MAE-gain interval entirely above zero AND at least 60% of folds won."""
    criteria = {
        "bootstrap_ci_lower_above_zero": bool(cmp["gain_ci95"][0] > 0),
        "wins_at_least_60pct_of_folds": bool(cmp["win_fraction"] >= MIN_WIN_FRACTION),
    }
    return {"criteria": criteria, "beats_reference": all(criteria.values())}


POWER = 0.80
TRADING_DAYS = 252


def power_note(cmp: dict, alpha: float = ALPHA / N_RETURN_CANDIDATES, power: float = POWER) -> dict:
    """How big an effect this sample could reliably detect, and how much data the observed one needs.

    Uses the Diebold-Mariano statistic: its standard error is mean_gain / statistic. With a one-sided
    test at `alpha` and the given power, the minimum detectable mean gain is (z_alpha + z_power) * SE.
    Since SE shrinks with the square root of the sample, detecting the OBSERVED gain needs the sample
    multiplied by ((z_alpha + z_power) / statistic) ** 2. Assumes the effect and its noise stay as
    measured, which is the usual (optimistic) assumption of a power calculation.
    """
    from scipy import stats

    z = float(stats.norm.ppf(1 - alpha) + stats.norm.ppf(power))
    t = float(cmp["dm_statistic"])
    years = cmp["n_dates"] / TRADING_DAYS
    se = abs(cmp["mean_gain"] / t) if t else float("nan")
    mde_gain = z * se
    note = {
        "alpha": alpha,
        "power": power,
        "years_of_test_data": round(years, 1),
        "observed_dm_statistic": t,
        "min_detectable_oos_r2": mde_gain / cmp["mean_loss_reference"],
        "observed_oos_r2": cmp["oos_r2_vs_reference"],
    }
    note["years_needed_for_observed_effect"] = (
        round(years * (z / t) ** 2) if t > 0 else None   # None: the observed effect is not positive
    )
    return note


def build_stage_report(result, n_boot: int = BOOT_RESAMPLES) -> dict:
    """Assemble the stage-9.2a report: every comparison and verdict the protocol asks for.

    `result` is a `study.StudyResult`. Later stages add more candidate columns to the same
    tables and extend the lists below; the rules themselves do not change.
    """
    ret, vol = result.returns, result.vol
    candidates = tuple(c for c in CANDIDATES if c in ret.columns and c in vol.columns)

    return_cmps = {
        c: compare_models(ret, c, "hist_mean", "squared", n_boot)
        for c in ("zero", *candidates)
    }
    return_report = {
        "reference": "hist_mean",
        "comparisons": return_cmps,
        "skill_verdicts": {c: return_skill_verdict(return_cmps[c]) for c in candidates},
        # SECONDARY, added after the first results (not pre-registered): the historical mean is a
        # weak reference (predicting zero beats it), so also test each candidate against "zero".
        "secondary_vs_zero": {
            c: compare_models(ret, c, "zero", "squared", n_boot) for c in ("hist_mean", *candidates)
        },
    }

    vol_cmps = {
        c: compare_models(vol, c, "persistence", "absolute", n_boot)
        for c in ("ar1_logvol", "ewma", *candidates)
    }
    beyond = {
        f"{c}_vs_{base}": compare_models(vol, c, base, "absolute", n_boot)
        for c in candidates
        for base in ("ar1_logvol", "ewma")
    }
    vol_report = {
        "reference": "persistence",
        "comparisons": vol_cmps,
        "beats_persistence": {c: volatility_beats_verdict(vol_cmps[c]) for c in candidates},
        "beyond_mean_reversion": {k: volatility_beats_verdict(v) for k, v in beyond.items()},
        "beyond_mean_reversion_comparisons": beyond,
    }
    return_report["power_vs_zero"] = {
        c: power_note(cmp) for c, cmp in return_report["secondary_vs_zero"].items() if c != "hist_mean"
    }
    return {
        "n_folds": len(result.folds),
        "first_test_date": result.folds[0]["test_start"],
        "last_test_date": result.folds[-1]["test_end"],
        "n_test_rows": int(len(ret)),
        "excluded_tickers": result.excluded,
        "folds": result.folds,
        "returns": return_report,
        "volatility": vol_report,
    }
