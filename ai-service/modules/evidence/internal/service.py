"""Build the evidence summary from the saved reports (Phase 9.6c).

Every sentence shown on the page is assembled here from report numbers, so the page, the
README and the generated tables all come from the same files.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from modules.explainability import evaluate_guard_cases

DEFAULT_REPORTS_DIR = Path(__file__).resolve().parents[3] / "reports"
REPO_URL = "https://github.com/Himanshu040324/quantai"
REPORT_FILES = {"ml": "ml_study.json", "backtest": "backtest_main.json", "study": "backtest_study.json"}
TABLES = ("T1_strategies", "T2_platform_vs_each", "T3_each_vs_equal_weight", "T4_robustness",
          "T5_sub_periods", "T6_ml_returns", "T7_ml_volatility", "T8_guard_evidence")
FIGURES = ("F1_growth", "F2_drawdown", "F3_robustness_sharpe", "F4_robustness_drawdown",
           "F5_ml_volatility", "F6_ml_returns")


class EvidenceUnavailable(Exception):
    """A required report is missing or unreadable."""


def _load(reports_dir: Path) -> dict[str, dict]:
    out = {}
    for key, name in REPORT_FILES.items():
        try:
            out[key] = json.loads((reports_dir / name).read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise EvidenceUnavailable(f"{name} not found; run `python -m scripts.reproduce`.") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise EvidenceUnavailable(f"{name} could not be read: {exc}") from exc
    return out


def _pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def _spct(x: float, d: int = 1) -> str:
    return f"{x * 100:+.{d}f}%"


def _ci(lo: float, hi: float, f) -> str:
    return f"[{f(lo)}, {f(hi)}]"


def _volatility_claim(ml: dict) -> dict:
    c = ml["volatility"]["comparisons"]["xgboost"]
    beyond = ml["volatility"]["beyond_mean_reversion_comparisons"]
    ar1, ewma = beyond["xgboost_vs_ar1_logvol"], beyond["xgboost_vs_ewma"]
    sig = sum(a["significant_after_holm"] for a in c["per_asset"])
    not_sig = [a["ticker"] for a in c["per_asset"] if not a["significant_after_holm"]]
    supported = c["gain_ci95"][0] > 0 and ar1["gain_ci95"][0] > 0 and ewma["gain_ci95"][0] > 0
    return {
        "id": "volatility",
        "title": "Volatility is forecastable",
        "supported": supported,
        "statement": (
            f"XGBoost's 20-day volatility error is {c['relative_gain'] * 100:.1f}% lower than persistence "
            f"(MAE {c['mean_loss_candidate']:.4f} vs {c['mean_loss_reference']:.4f}; 95% CI of the gain "
            f"{_ci(*c['gain_ci95'], lambda x: f'{x:+.4f}')}; {c['folds_won']} of {c['n_folds']} folds). "
            f"It also beats AR(1) in log-volatility ({ar1['folds_won']}/{ar1['n_folds']} folds) and EWMA "
            f"({ewma['folds_won']}/{ewma['n_folds']}). Significant after Holm correction on {sig} of "
            f"{len(c['per_asset'])} assets" + (f" (not {', '.join(not_sig)})." if not_sig else ".")
        ),
        "source": "ml_study.json: volatility.comparisons.xgboost",
    }


def _returns_claim(ml: dict) -> dict:
    ret = ml["returns"]
    x = ret["comparisons"]["xgboost"]
    z = ret["secondary_vs_zero"]["xgboost"]
    p = ret["power_vs_zero"]["xgboost"]
    zero_vs_mean = ret["comparisons"]["zero"]
    any_vs_zero = [n for n, c in ret["secondary_vs_zero"].items() if c["gain_ci95"][0] > 0]
    years = p.get("years_needed_for_observed_effect")
    return {
        "id": "returns",
        "title": "Returns are not forecastable here",
        "supported": not any_vs_zero,
        "statement": (
            f"Against the pre-registered reference (historical mean) XGBoost technically passes "
            f"(out-of-sample R² {_spct(x['oos_r2_vs_reference'], 2)}, Diebold-Mariano p {x['dm_p_value']:.3f}), "
            f"but predicting zero also beats the historical mean (R² {_spct(zero_vs_mean['oos_r2_vs_reference'], 2)}). "
            f"Against zero, a check added after the results, XGBoost's R² is {_spct(z['oos_r2_vs_reference'], 2)} "
            f"(p {z['dm_p_value']:.2f}) and no model's interval excludes zero. {p['years_of_test_data']:.0f} years of "
            f"test data can detect an R² of about {_pct(p['min_detectable_oos_r2'])}"
            + (f"; confirming +{z['oos_r2_vs_reference'] * 100:.2f}% would need about {years:,} years." if years else ".")
        ),
        "source": "ml_study.json: returns.secondary_vs_zero, returns.power_vs_zero",
    }


def _allocation_claims(bt: dict, st: dict) -> list[dict]:
    by_id = {s["id"]: s["metrics"] for s in bt["strategies"]}
    vs = {c["versus_id"]: c for c in bt["comparisons"]}
    prod = next(v for v in st["variants"] if v["variant"]["id"] == "production")["platform_vs_equal"]
    n = len(st["variants"])
    dd_wins = sum(v["platform_vs_equal"]["max_drawdown"]["verdict"] == "platform better" for v in st["variants"])
    sh_wins = sum(v["platform_vs_equal"]["sharpe"]["verdict"] == "platform better" for v in st["variants"])
    p, e = by_id["platform"], by_id["equal"]
    baselines = [("min_variance", "minimum variance"), ("risk_parity", "risk parity"), ("min_cvar", "minimum CVaR")]
    base_text = "; ".join(
        f"{label} {vs[i]['sharpe_difference']:+.2f} {_ci(vs[i]['sharpe_ci_low'], vs[i]['sharpe_ci_high'], lambda x: f'{x:+.2f}')}"
        for i, label in baselines if i in vs
    )
    return [
        {
            "id": "drawdown",
            "title": "The allocation's advantage is smaller losses",
            "supported": prod["max_drawdown"]["verdict"] == "platform better",
            "statement": (
                f"Maximum drawdown {_pct(p['max_drawdown'])} against equal weight's {_pct(e['max_drawdown'])} "
                f"(difference {prod['max_drawdown']['difference'] * 100:+.1f} points, 95% CI "
                f"{_ci(*prod['max_drawdown']['ci95'], lambda x: f'{x * 100:+.1f}')}); daily CVaR 95% "
                f"{_pct(p['cvar_95_daily'], 2)} vs {_pct(e['cvar_95_daily'], 2)} "
                f"({'significantly' if prod['cvar_95_daily']['verdict'] == 'platform better' else 'not significantly'} smaller). "
                f"The drawdown advantage holds in {dd_wins} of {n} sensitivity variants."
            ),
            "source": "backtest_main.json, backtest_study.json: variants[*].platform_vs_equal.max_drawdown",
        },
        {
            "id": "sharpe",
            "title": "It does not reliably beat equal weight on risk-adjusted return",
            "supported": prod["sharpe"]["verdict"] != "platform better",
            "statement": (
                f"Sharpe {p['sharpe']:.2f} vs {e['sharpe']:.2f}; difference {prod['sharpe']['difference']:+.2f} with "
                f"95% CI {_ci(*prod['sharpe']['ci95'], lambda x: f'{x:+.2f}')}. Equal weight earns the higher CAGR "
                f"({_pct(e['cagr'])} vs {_pct(p['cagr'])}). Significant in only {sh_wins} of {n} variants, "
                f"consistent with DeMiguel, Garlappi and Uppal (2009)."
            ),
            "source": "backtest_main.json: comparisons; backtest_study.json",
        },
        {
            "id": "baselines",
            "title": "It is indistinguishable from simple risk-based portfolios",
            "supported": all(vs[i]["verdict"] == "indistinguishable" for i, _ in baselines if i in vs),
            "statement": (
                f"Sharpe difference versus {base_text}. The benefit comes from spreading risk across asset "
                f"classes, not from the Black-Litterman return estimates."
            ),
            "source": "backtest_main.json: comparisons",
        },
    ]


def _manifest_summary(report: dict) -> dict[str, Any]:
    m = report.get("run_manifest") or {}
    return {
        "generated_at": report.get("generated_at") or m.get("generated_at"),
        "commit": (m.get("git") or {}).get("commit"),
        "data_sha256": (m.get("data") or {}).get("sha256"),
        "data_source": (m.get("data") or {}).get("source"),
    }


def build_evidence(reports_dir: Optional[Path] = None) -> dict[str, Any]:
    reports_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    r = _load(reports_dir)
    ml, bt, st = r["ml"], r["backtest"], r["study"]
    blob = f"{REPO_URL}/blob/master/ai-service/reports"
    return {
        "claims": [_volatility_claim(ml), _returns_claim(ml), *_allocation_claims(bt, st)],
        "ml_study": {
            "n_folds": ml["n_folds"], "n_test_rows": ml["n_test_rows"],
            "first_test_date": ml["first_test_date"], "last_test_date": ml["last_test_date"],
            "protocol": ml.get("protocol"),
        },
        "backtest": {
            "start_date": bt["start_date"], "end_date": bt["end_date"], "n_rebalances": bt["n_rebalances"],
            "cost_bps": bt["cost_bps"], "lookback_years": bt["lookback_years"], "risk_lambda": bt["risk_lambda"],
            "n_variants": len(st["variants"]),
        },
        "guard": evaluate_guard_cases(),
        "reproducibility": {
            "command": "cd ai-service && python -m scripts.reproduce",
            "reports": {k: _manifest_summary(v) for k, v in r.items()},
            "tables": [{"id": t, "url": f"{blob}/tables/{t}.md"} for t in TABLES],
            "figures": [{"id": f, "url": f"{blob}/figures/{f}.svg"} for f in FIGURES],
        },
        "limitations": [
            "Sentiment views cannot be backtested: only about 30 days of headlines exist.",
            "No untouched holdout remains; data after the frozen configuration date is the first true forward test.",
            "Results are in rupees; in each asset's listing currency the platform's CAGR is several points lower.",
            "Survivorship bias for the Indian single stocks (today's large caps); the Sensex benchmark omits dividends.",
            "The served forecasting models were trained on the original eight tickers; the 16-asset retrain is pending.",
            "The explanation guard checks numbers only, not meaning (see the guard evidence below).",
        ],
    }
