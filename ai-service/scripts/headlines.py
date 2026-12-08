"""Headline numbers of every study, and the check that two runs agree (Phase 9.4b).

`headline_numbers(reports_dir)` flattens the numbers the write-up quotes (strategy metrics,
bootstrap intervals and verdicts, robustness rows, ML skill and error figures) into one
{"report/path": value} dict. `compare_headlines(a, b)` says which differ:

- numbers must agree within ABS_TOLERANCE (1e-6): on the same machine and library versions every
  step is deterministic and they agree exactly; the tolerance only absorbs float formatting;
- verdicts, booleans and counts must be identical.

Across machines (other BLAS/CPU/OS), last-digit float differences are possible; the verdicts and
the rounded numbers in the README must still match.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ABS_TOLERANCE = 1e-6
REPORT_FILES = ("backtest_main.json", "backtest_study.json", "ml_study.json", "walk_forward_volatility.json")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _backtest_main(r: dict) -> dict[str, Any]:
    out: dict[str, Any] = {"n_rebalances": r["n_rebalances"], "end_date": r["end_date"]}
    for s in r["strategies"]:
        for k in ("cagr", "annual_volatility", "sharpe", "sortino", "max_drawdown", "cvar_95_daily", "avg_turnover"):
            out[f"{s['id']}/{k}"] = s["metrics"][k]
    for group in ("comparisons", "versus_equal_weight"):
        for c in r[group]:
            key = f"{group}/{c['strategy_id']}-vs-{c['versus_id']}"
            for k in ("sharpe_difference", "sharpe_ci_low", "sharpe_ci_high", "verdict"):
                out[f"{key}/{k}"] = c[k]
    return out


def _tests(prefix: str, cmp: dict, out: dict) -> None:
    for metric, t in cmp.items():
        out[f"{prefix}/{metric}/difference"] = t["difference"]
        out[f"{prefix}/{metric}/ci_low"], out[f"{prefix}/{metric}/ci_high"] = t["ci95"]
        out[f"{prefix}/{metric}/verdict"] = t["verdict"]


def _backtest_study(r: dict) -> dict[str, Any]:
    out: dict[str, Any] = {"frozen_on": r["frozen_on"], "production_config_sha256": r["production_config_sha256"]}
    for v in r["variants"]:
        vid = v["variant"]["id"]
        for side in ("platform", "equal_weight"):
            for k in ("cagr", "sharpe", "max_drawdown"):
                out[f"{vid}/{side}/{k}"] = v[side][k]
        _tests(vid, v["platform_vs_equal"], out)
    for p in r["sub_periods"] + [{**r["holdout"], "period": "holdout"}]:
        out[f"{p['period']}/platform/total_return"] = p["platform"]["total_return"]
        out[f"{p['period']}/equal_weight/total_return"] = p["equal_weight"]["total_return"]
        _tests(p["period"], p["platform_vs_equal"], out)
    return out


def _ml_study(r: dict) -> dict[str, Any]:
    out: dict[str, Any] = {"n_folds": r["n_folds"], "n_test_rows": r["n_test_rows"]}
    ret, vol = r["returns"], r["volatility"]
    for name, c in ret["comparisons"].items():
        for k in ("oos_r2_vs_reference", "dm_p_value", "folds_won", "assets_significant_after_holm"):
            out[f"returns/{name}/{k}"] = c[k]
    for name, v in ret["skill_verdicts"].items():
        out[f"returns/{name}/has_skill"] = v["has_skill"]
    for name, c in ret["secondary_vs_zero"].items():
        out[f"returns_vs_zero/{name}/oos_r2"] = c["oos_r2_vs_reference"]
        out[f"returns_vs_zero/{name}/dm_p_value"] = c["dm_p_value"]
    for name, p in ret["power_vs_zero"].items():
        out[f"power/{name}/min_detectable_oos_r2"] = p["min_detectable_oos_r2"]
    for name, c in vol["comparisons"].items():
        out[f"volatility/{name}/mae"] = c["mean_loss_candidate"]
        out[f"volatility/{name}/ci_low"], out[f"volatility/{name}/ci_high"] = c["gain_ci95"]
        out[f"volatility/{name}/folds_won"] = c["folds_won"]
    for name, c in vol["beyond_mean_reversion_comparisons"].items():
        out[f"volatility_beyond/{name}/ci_low"], out[f"volatility_beyond/{name}/ci_high"] = c["gain_ci95"]
    for name, v in vol["beats_persistence"].items():
        out[f"volatility/{name}/beats_persistence"] = v["beats_reference"]
    return out


def _walk_forward(r: dict) -> dict[str, Any]:
    return {k: r[k] for k in ("n_folds", "n_test_samples", "mae_persistence", "mae_xgboost", "folds_won",
                              "xgboost_beats_persistence")}


EXTRACTORS = {
    "backtest_main.json": _backtest_main,
    "backtest_study.json": _backtest_study,
    "ml_study.json": _ml_study,
    "walk_forward_volatility.json": _walk_forward,
}


def headline_numbers(reports_dir: Path, files: tuple[str, ...] = REPORT_FILES) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in files:
        path = Path(reports_dir) / name
        if not path.exists():
            continue
        for k, v in EXTRACTORS[name](_read(path)).items():
            out[f"{name.removesuffix('.json')}/{k}"] = v
    return out


def compare_headlines(old: dict[str, Any], new: dict[str, Any], tol: float = ABS_TOLERANCE) -> list[str]:
    """Human-readable differences; empty means the two runs agree."""
    diffs = []
    for key in sorted(set(old) | set(new)):
        if key not in old or key not in new:
            diffs.append(f"{key}: only in {'new' if key in new else 'previous'} run")
            continue
        a, b = old[key], new[key]
        both_float = isinstance(a, float) and isinstance(b, float)
        if both_float:
            if not (math.isclose(a, b, rel_tol=0.0, abs_tol=tol) or (math.isnan(a) and math.isnan(b))):
                diffs.append(f"{key}: {a!r} -> {b!r}")
        elif a != b:
            diffs.append(f"{key}: {a!r} -> {b!r}")
    return diffs
