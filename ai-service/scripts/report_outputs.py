"""Every table and figure in the write-up, generated from the saved reports (Phase 9.4b).

From ai-service/:
    python -m scripts.report_outputs

Reads reports/backtest_main.json, backtest_study.json and ml_study.json and writes
reports/tables/*.md and *.csv (one per table) and reports/figures/*.svg. Nothing is typed by
hand: a number in the report should be copied from these files, and re-running regenerates them.
Figures are plain SVG built here (no plotting library), so identical reports give byte-identical
figures.
"""
from __future__ import annotations

import csv
import io
import json
import math
from datetime import date
from html import escape
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

REPORTS = Path("reports")
TABLES = REPORTS / "tables"
FIGURES = REPORTS / "figures"

# Reference categorical palette (light mode, fixed order), validated for CVD separation on the
# adjacent pairlist used by line charts. Several hues are below 3:1 on white, so every line is
# also direct-labelled. Colour follows the strategy, never its rank.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STRATEGY_ORDER = ["platform", "historical", "min_cvar", "min_variance", "risk_parity", "sixty_forty",
                  "equal", "benchmark"]
STRATEGY_COLOR = dict(zip(STRATEGY_ORDER, PALETTE))
DASHED = {"min_variance", "risk_parity", "sixty_forty", "equal", "benchmark"}
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
FONT = "font-family=\"Helvetica, Arial, sans-serif\""


# ---------------------------------------------------------------- formatting

def pct(v: Optional[float], d: int = 1) -> str:
    return "-" if v is None else f"{v * 100:.{d}f}%"


def spct(v: float, d: int = 1) -> str:
    return f"{v * 100:+.{d}f}%"


def num(v: Optional[float], d: int = 2) -> str:
    return "-" if v is None else f"{v:.{d}f}"


def snum(v: float, d: int = 2) -> str:
    return f"{v:+.{d}f}"


def ci(lo: float, hi: float, f: Callable[[float], str]) -> str:
    return f"[{f(lo)}, {f(hi)}]"


VERDICT_WORDS = {"platform better": "better", "platform worse": "worse", "indistinguishable": "no clear difference",
                 "better": "better", "worse": "worse"}


# ---------------------------------------------------------------- tables

def write_table(name: str, title: str, columns: Sequence[str], rows: Sequence[Sequence[Any]],
                notes: Sequence[str] = (), out_dir: Path = TABLES) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = [f"### {title}", "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    if notes:
        md += [""] + [f"{n}" for n in notes]
    (out_dir / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    w.writerows(rows)
    (out_dir / f"{name}.csv").write_text(buf.getvalue(), encoding="utf-8")


def strategy_tables(bt: dict, out_dir: Path = TABLES) -> None:
    rows = []
    for s in bt["strategies"]:
        m = s["metrics"]
        worst = "-" if m["worst_year"] is None else f"{spct(m['worst_year_return'])} ({m['worst_year']})"
        rows.append([s["name"], pct(m["cagr"]), pct(m["annual_volatility"]), num(m["sharpe"]), num(m["sortino"]),
                     pct(m["max_drawdown"]), pct(m["cvar_95_daily"], 2), worst,
                     f"{m['longest_underwater_days'] / 21:.0f} months", pct(m["avg_turnover"])])
    write_table(
        "T1_strategies", f"Table 1. Walk-forward backtest, {bt['start_date']} to {bt['end_date']} (INR)",
        ["Strategy", "CAGR", "Volatility", "Sharpe", "Sortino", "Max drawdown", "CVaR 95% (daily)",
         "Worst full year", "Longest under water", "Turnover / month"], rows,
        [f"{bt['n_rebalances']} monthly rebalances, risk aversion {bt['risk_lambda']}, {bt['lookback_years']}-year "
         f"window, {bt['cost_bps']:g} bps cost, Sharpe vs a {bt['risk_free_rate']:.0%} risk-free rate."], out_dir)

    def comp_rows(items, subject_key):
        return [[c[subject_key], c["versus_name"], snum(c["sharpe_difference"]),
                 ci(c["sharpe_ci_low"], c["sharpe_ci_high"], snum),
                 spct(c["annual_return_difference"]),
                 ci(c["annual_return_ci_low"], c["annual_return_ci_high"], spct), VERDICT_WORDS[c["verdict"]]]
                for c in items]

    cols = ["Strategy", "Versus", "Sharpe difference", "95% CI", "Return difference / yr", "95% CI", "Verdict"]
    write_table("T2_platform_vs_each", "Table 2. Platform minus each alternative (paired block bootstrap)",
                cols, comp_rows(bt["comparisons"], "strategy_name"), out_dir=out_dir)
    write_table("T3_each_vs_equal_weight", "Table 3. Each strategy minus equal weight (paired block bootstrap)",
                cols, comp_rows(bt["versus_equal_weight"], "strategy_name"), out_dir=out_dir)


def study_tables(st: dict, out_dir: Path = TABLES) -> None:
    def verdict(t, f):
        return f"{f(t['difference'])} {ci(*t['ci95'], f)} {VERDICT_WORDS[t['verdict']]}"

    pts = lambda x: f"{x * 100:+.1f}"  # noqa: E731 - percentage points
    pts2 = lambda x: f"{x * 100:+.2f}"  # noqa: E731
    rows = []
    for r in st["variants"]:
        v, p, e, c = r["variant"], r["platform"], r["equal_weight"], r["platform_vs_equal"]
        rows.append([v["group"], v["label"], f"{pct(p['cagr'])} / {num(p['sharpe'])} / {pct(p['max_drawdown'])}",
                     f"{pct(e['cagr'])} / {num(e['sharpe'])} / {pct(e['max_drawdown'])}",
                     verdict(c["sharpe"], snum), verdict(c["max_drawdown"], pts), verdict(c["cvar_95_daily"], pts2)])
    write_table(
        "T4_robustness", "Table 4. Sensitivity and ablation: platform minus equal weight, one setting changed per row",
        ["Group", "Setting", "Platform CAGR / Sharpe / MDD", "Equal weight CAGR / Sharpe / MDD",
         "Sharpe diff [95% CI]", "Max drawdown diff, pts [95% CI]", "Daily CVaR 95% diff, pts [95% CI]"], rows,
        ["Positive drawdown and CVaR differences mean the platform lost less."], out_dir)

    periods = st["sub_periods"] + [{**st["holdout"], "period": f"{st['holdout']['start'][:4]} onward (seen, not untouched)"}]
    rows = [[p["period"], f"{p['start']} to {p['end']}", spct(p["platform"]["total_return"]),
             spct(p["equal_weight"]["total_return"]), pct(p["platform"]["max_drawdown"]),
             pct(p["equal_weight"]["max_drawdown"]), verdict(p["platform_vs_equal"]["sharpe"], snum),
             verdict(p["platform_vs_equal"]["max_drawdown"], pts)] for p in periods]
    write_table("T5_sub_periods", "Table 5. Crisis windows and the most recent period (production settings)",
                ["Period", "Dates", "Platform return", "Equal weight return", "Platform MDD", "Equal weight MDD",
                 "Sharpe diff [95% CI]", "MDD diff, pts [95% CI]"], rows, out_dir=out_dir)


def ml_tables(ml: dict, out_dir: Path = TABLES) -> None:
    ret = ml["returns"]
    rows = []
    for name, c in ret["comparisons"].items():
        z = ret["secondary_vs_zero"].get(name)
        rows.append([name, f"{c['oos_r2_vs_reference'] * 100:+.2f}%", f"{c['dm_p_value']:.3f}",
                     f"{c['folds_won']}/{c['n_folds']}", f"{c['assets_significant_after_holm']}/{len(c['per_asset'])}",
                     str(ret["skill_verdicts"][name]["has_skill"]) if name in ret["skill_verdicts"] else "baseline",
                     "-" if z is None else f"{z['oos_r2_vs_reference'] * 100:+.2f}%",
                     "-" if z is None else f"{z['dm_p_value']:.3f}"])
    write_table(
        "T6_ml_returns", "Table 6. 20-day return forecasts, 16 assets, expanding walk-forward",
        ["Model", "OOS R² vs historical mean", "DM p", "Folds won", "Assets significant (Holm)",
         "Passes pre-registered rule", "OOS R² vs zero (added after results)", "DM p vs zero"], rows,
        [f"{ml['n_folds']} folds, {ml['n_test_rows']:,} test rows, {ml['first_test_date']} to {ml['last_test_date']}. "
         "Rules: docs/ML_Study_Protocol.md."], out_dir)

    vol = ml["volatility"]
    rows = []
    for name, c in vol["comparisons"].items():
        rows.append([name, "persistence", f"{c['mean_loss_candidate']:.4f}", f"{c['mean_loss_reference']:.4f}",
                     f"{c['relative_gain'] * 100:+.1f}%", ci(*c["gain_ci95"], lambda x: f"{x:+.4f}"),
                     f"{c['folds_won']}/{c['n_folds']}"])
    for key, c in vol["beyond_mean_reversion_comparisons"].items():
        rows.append([c["candidate"], c["reference"], f"{c['mean_loss_candidate']:.4f}", f"{c['mean_loss_reference']:.4f}",
                     f"{c['relative_gain'] * 100:+.1f}%", ci(*c["gain_ci95"], lambda x: f"{x:+.4f}"),
                     f"{c['folds_won']}/{c['n_folds']}"])
    write_table("T7_ml_volatility", "Table 7. 20-day volatility forecasts: mean absolute error vs baselines",
                ["Model", "Baseline", "Model MAE", "Baseline MAE", "Error reduction", "Gain 95% CI", "Folds won"],
                rows, out_dir=out_dir)


def guard_table(out_dir: Path = TABLES) -> None:
    from modules.explainability import evaluate_guard_cases  # noqa: PLC0415

    ev = evaluate_guard_cases()
    rows = [[c["id"], c["category"], c["reply"], "yes" if c["reply_is_wrong"] else "no",
             "yes" if c["guard_flagged"] else "no", c["outcome"]] for c in ev["cases"]]
    counts = ", ".join(f"{k}: {v}" for k, v in ev["counts"].items())
    write_table(
        "T8_guard_evidence", "Table 8. Explanation guard on adversarial replies (real guard, fixed facts)",
        ["Case", "Category", "Reply", "Reply wrong?", "Guard flagged?", "Outcome"], rows,
        ["Facts: " + " ".join(f"[{f['id']}] {f['text']}" for f in ev["facts"]), f"Counts: {counts}.",
         ev["what_happens_on_a_flag"], ev["not_caught"]], out_dir)


# ---------------------------------------------------------------- SVG figures

def _f(x: float) -> str:
    return f"{x:.1f}"


def _svg(width: int, height: int, body: list[str], title: str) -> str:
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(title)}">',
        f"<title>{escape(title)}</title>",
        f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
        *body, "</svg>", ""])


def _text(x, y, s, size=12, color=TEXT, anchor="start", weight="normal") -> str:
    return (f'<text x="{_f(x)}" y="{_f(y)}" {FONT} font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(s)}</text>')


def _nice_step(span: float, target: int = 6) -> float:
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)


def _spread_labels(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Push label positions apart (keeping order) so none overlap; clamp to [lo, hi]."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        out[b] = max(out[b], out[a] + gap)
    overflow = out[order[-1]] - hi if order else 0
    if overflow > 0:
        for i in order:
            out[i] -= overflow
    for k in range(len(order) - 2, -1, -1):
        a, b = order[k], order[k + 1]
        out[a] = min(out[a], out[b] - gap)
    return [max(lo, y) for y in out]


def line_chart(series: list[dict], title: str, subtitle: str, *, log: bool, y_fmt: Callable[[float], str],
               y_max: Optional[float] = None, width: int = 960, height: int = 520,
               end_label: Optional[Callable[[dict], str]] = None) -> str:
    """series: [{name, points: [(iso date, value)], color, dash, width}] -> SVG text.

    Each line is direct-labelled at its right end with `end_label(series)` (default: name and
    final value)."""
    left, right, top, bottom = 64, 250, 70, 46
    pw, ph = width - left - right, height - top - bottom
    xs = [date.fromisoformat(d).toordinal() for s in series for d, _ in s["points"]]
    vals = [v for s in series for _, v in s["points"]]
    x0, x1 = min(xs), max(xs)
    tf = math.log10 if log else (lambda v: v)
    lo_v, hi_v = min(vals), (y_max if y_max is not None else max(vals))
    if log:
        candidates = [m * 10 ** k for k in range(-1, 6) for m in (1, 2, 5)]
        ticks = [t for t in candidates if lo_v * 0.9 <= t <= hi_v * 1.1]
        y0, y1 = tf(min([lo_v] + ticks)), tf(max([hi_v] + ticks))
    else:
        step = _nice_step(hi_v - lo_v)
        start = math.floor(lo_v / step) * step
        ticks = [start + i * step for i in range(int(round((hi_v - start) / step)) + 1)]
        y0, y1 = start, max(hi_v, ticks[-1])
    sx = lambda d: left + (date.fromisoformat(d).toordinal() - x0) / (x1 - x0) * pw  # noqa: E731
    sy = lambda v: top + (1 - (tf(v) - y0) / (y1 - y0)) * ph  # noqa: E731

    body = [_text(left, 26, title, 16, weight="bold"), _text(left, 46, subtitle, 12, TEXT_2)]
    for t in ticks:
        y = sy(t)
        body.append(f'<line x1="{left}" x2="{left + pw}" y1="{_f(y)}" y2="{_f(y)}" stroke="{GRID}" stroke-width="1"/>')
        body.append(_text(left - 8, y + 4, y_fmt(t), 11, TEXT_2, "end"))
    first_year, last_year = date.fromordinal(x0).year, date.fromordinal(x1).year
    for yr in range(first_year + 1, last_year + 1):
        if (yr - first_year) % 2:
            continue
        x = sx(f"{yr}-01-01")
        body.append(_text(x, top + ph + 20, str(yr), 11, TEXT_2, "middle"))
    body.append(f'<line x1="{left}" x2="{left + pw}" y1="{_f(top + ph)}" y2="{_f(top + ph)}" stroke="{TEXT_2}" stroke-width="1"/>')
    for s in series:
        d = " ".join(f"{'M' if i == 0 else 'L'}{_f(sx(dt))},{_f(sy(v))}" for i, (dt, v) in enumerate(s["points"]))
        dash = ' stroke-dasharray="6 4"' if s.get("dash") else ""
        body.append(f'<path d="{d}" fill="none" stroke="{s["color"]}" stroke-width="{s.get("width", 2)}" '
                    f'stroke-linejoin="round" stroke-linecap="round"{dash}/>')
    ends = [sy(s["points"][-1][1]) for s in series]
    label_ys = _spread_labels(ends, 14, top, top + ph)
    for s, y_end, y_lab in zip(series, ends, label_ys):
        x = left + pw + 6
        body.append(f'<line x1="{_f(x)}" x2="{_f(x + 10)}" y1="{_f(y_end)}" y2="{_f(y_lab)}" stroke="{s["color"]}" stroke-width="1"/>')
        body.append(f'<rect x="{_f(x + 12)}" y="{_f(y_lab - 5)}" width="10" height="10" rx="2" fill="{s["color"]}"/>')
        label = end_label(s) if end_label else f"{s['name']} {y_fmt(s['points'][-1][1])}"
        body.append(_text(x + 26, y_lab + 4, label, 11))
    return _svg(width, height, body, title)


def forest_plot(rows: list[dict], title: str, subtitle: str, x_label: str, x_fmt: Callable[[float], str],
                width: int = 900) -> str:
    """rows: [{label, est, lo, hi, emphasis}] -> horizontal estimate + 95% CI per row, zero line."""
    row_h, left, right, top = 26, 360, 40, 74
    height = top + row_h * len(rows) + 56
    pw = width - left - right
    lo_v = min(min(r["lo"] for r in rows), 0.0)
    hi_v = max(max(r["hi"] for r in rows), 0.0)
    pad = (hi_v - lo_v) * 0.05
    lo_v, hi_v = lo_v - pad, hi_v + pad
    sx = lambda v: left + (v - lo_v) / (hi_v - lo_v) * pw  # noqa: E731
    body = [_text(16, 26, title, 16, weight="bold"), _text(16, 46, subtitle, 12, TEXT_2)]
    step = _nice_step(hi_v - lo_v)
    t = math.ceil(lo_v / step) * step
    bottom = top + row_h * len(rows)
    while t <= hi_v + 1e-12:
        x = sx(t)
        body.append(f'<line x1="{_f(x)}" x2="{_f(x)}" y1="{top - 6}" y2="{_f(bottom)}" stroke="{GRID}" stroke-width="1"/>')
        body.append(_text(x, bottom + 18, x_fmt(t), 11, TEXT_2, "middle"))
        t += step
    body.append(f'<line x1="{_f(sx(0))}" x2="{_f(sx(0))}" y1="{top - 6}" y2="{_f(bottom)}" stroke="{TEXT}" stroke-width="1.5"/>')
    body.append(_text(left + pw / 2, bottom + 40, x_label, 12, TEXT_2, "middle"))
    for i, r in enumerate(rows):
        y = top + row_h * i + row_h / 2
        excludes_zero = r["lo"] > 0 or r["hi"] < 0
        color = PALETTE[0] if excludes_zero else TEXT_2
        weight = "bold" if r.get("emphasis") else "normal"
        body.append(_text(left - 12, y + 4, r["label"], 12, TEXT, "end", weight))
        body.append(f'<line x1="{_f(sx(r["lo"]))}" x2="{_f(sx(r["hi"]))}" y1="{_f(y)}" y2="{_f(y)}" stroke="{color}" stroke-width="2" stroke-linecap="round"/>')
        body.append(f'<circle cx="{_f(sx(r["est"]))}" cy="{_f(y)}" r="5" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
    body.append(_text(16, height - 10, "Blue: 95% interval excludes zero. Grey: it includes zero.", 11, TEXT_2))
    return _svg(width, height, body, title)


def figures(bt: dict, st: dict, ml: dict, out_dir: Path = FIGURES) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {s["id"]: s for s in bt["strategies"]}

    def series(ids, key):
        return [{"name": by_id[i]["name"], "id": i, "color": STRATEGY_COLOR[i], "dash": i in DASHED,
                 "width": 3 if i == "platform" else 1.75,
                 "points": [(p["date"], p[key]) for p in by_id[i]["curve"]]} for i in ids if i in by_id]

    files = {
        "F1_growth.svg": line_chart(
            series(STRATEGY_ORDER, "value"), "Growth of 100, walk-forward backtest (INR, log scale)",
            f"{bt['start_date']} to {bt['end_date']}, monthly rebalance, {bt['cost_bps']:g} bps cost. Dashed: rule-based baselines.",
            log=True, y_fmt=lambda v: f"{v:,.0f}"),
        "F2_drawdown.svg": line_chart(
            series(["platform", "min_variance", "equal", "benchmark"], "drawdown"),
            "Drawdown from previous high", "Daily drawdown sampled at month ends (intra-month lows can be deeper); "
            "0% = at a new high. Labels: worst daily drawdown.",
            log=False, y_fmt=lambda v: f"{v * 100:.0f}%", y_max=0.0,
            end_label=lambda s: f"{s['name']} (worst {by_id[s['id']]['metrics']['max_drawdown'] * 100:.0f}%)"),
    }
    variants = st["variants"]

    def variant_label(v: dict) -> str:
        if v["id"] == "production":
            return "Production settings"
        return f"{v['group']}: {v['label'].split(' (')[0]}"
    files["F3_robustness_sharpe.svg"] = forest_plot(
        [{"label": variant_label(v["variant"]), "est": v["platform_vs_equal"]["sharpe"]["difference"],
          "lo": v["platform_vs_equal"]["sharpe"]["ci95"][0], "hi": v["platform_vs_equal"]["sharpe"]["ci95"][1],
          "emphasis": v["variant"]["id"] == "production"} for v in variants],
        "Sharpe ratio: platform minus equal weight", "One setting changed per row; production in bold.",
        "Sharpe difference", lambda x: f"{x:+.1f}")
    files["F4_robustness_drawdown.svg"] = forest_plot(
        [{"label": variant_label(v["variant"]), "est": v["platform_vs_equal"]["max_drawdown"]["difference"],
          "lo": v["platform_vs_equal"]["max_drawdown"]["ci95"][0], "hi": v["platform_vs_equal"]["max_drawdown"]["ci95"][1],
          "emphasis": v["variant"]["id"] == "production"} for v in variants],
        "Maximum drawdown: platform minus equal weight", "Positive = the platform's worst fall was smaller.",
        "Difference in percentage points", lambda x: f"{x * 100:+.0f}")
    vol_rows = [{"label": f"{n} vs persistence", "est": c["mean_gain"], "lo": c["gain_ci95"][0], "hi": c["gain_ci95"][1],
                 "emphasis": n == "xgboost"} for n, c in ml["volatility"]["comparisons"].items()]
    vol_rows += [{"label": f"{c['candidate']} vs {c['reference']}", "est": c["mean_gain"], "lo": c["gain_ci95"][0],
                  "hi": c["gain_ci95"][1], "emphasis": False}
                 for c in ml["volatility"]["beyond_mean_reversion_comparisons"].values() if c["candidate"] == "xgboost"]
    files["F5_ml_volatility.svg"] = forest_plot(
        vol_rows, "20-day volatility: reduction in mean absolute error", "Positive = the model's error is smaller than the baseline's.",
        "MAE gain (annualised volatility units)", lambda x: f"{x:+.4f}")
    ret_rows = []
    for name, c in ml["returns"]["secondary_vs_zero"].items():
        ref = c["mean_loss_reference"]
        ret_rows.append({"label": f"{name} vs predicting zero", "est": c["mean_gain"] / ref,
                         "lo": c["gain_ci95"][0] / ref, "hi": c["gain_ci95"][1] / ref, "emphasis": name == "xgboost"})
    beating = [r["label"].split(" vs ")[0] for r in ret_rows if r["lo"] > 0]
    verdict = f"Intervals excluding zero: {', '.join(beating)}." if beating else "No model's interval excludes zero."
    files["F6_ml_returns.svg"] = forest_plot(
        ret_rows, "20-day returns: out-of-sample R² against predicting zero",
        f"Check added after the results (not pre-registered). {verdict}",
        "Out-of-sample R²", lambda x: f"{x * 100:+.1f}%")
    for name, text in files.items():
        (out_dir / name).write_text(text, encoding="utf-8")
    return sorted(files)


def load_reports(reports_dir: Path = REPORTS) -> tuple[dict, dict, dict]:
    read = lambda n: json.loads((reports_dir / n).read_text(encoding="utf-8"))  # noqa: E731
    return read("backtest_main.json"), read("backtest_study.json"), read("ml_study.json")


def main(reports_dir: Path = REPORTS) -> None:
    bt, st, ml = load_reports(reports_dir)
    tables, figs = reports_dir / "tables", reports_dir / "figures"
    strategy_tables(bt, tables)
    study_tables(st, tables)
    ml_tables(ml, tables)
    guard_table(tables)
    names = figures(bt, st, ml, figs)
    print(f"tables -> {tables}/ ({len(list(tables.glob('*.md')))}); figures -> {figs}/ ({', '.join(names)})")


if __name__ == "__main__":
    main()
