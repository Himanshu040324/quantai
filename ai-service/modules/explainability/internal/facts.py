"""
Builds the numbered facts the LLM is allowed to use. Pure functions over the outputs of
Phases 3-5 (duck-typed on their public response objects); no I/O, no LLM.
"""
import numpy as np

from modules.explainability.internal.formatting import inr, pct, points
from modules.explainability.internal.grounding import Fact

CAP_TOLERANCE = 1e-4
TOP_CORRELATIONS = 2


def _number_facts(sentences: list[str]) -> list[Fact]:
    return [Fact(id=f"F{i}", text=s) for i, s in enumerate(sentences, start=1)]


def allocation_facts(ticker: str, bl, assumptions, cap: float) -> list[Fact]:
    """Facts explaining why `ticker` got its Black-Litterman weight.

    `bl` is a BlackLittermanResponse; `assumptions` a ReturnAssumptions (public contracts).
    """
    weights = {a.ticker: a.weight for a in bl.allocations}
    shift = next(s for s in bl.weight_shifts if s.ticker == ticker)
    tickers = list(assumptions.tickers)
    i = tickers.index(ticker)
    weight = weights[ticker]
    rank = sorted(weights.values(), reverse=True).index(weight) + 1

    sentences = [
        f"{ticker} receives a weight of {pct(weight)} (rank {rank} of {len(weights)}); "
        f"an equal split would give {pct(1 / len(weights))}.",
    ]

    if weight >= cap - CAP_TOLERANCE:
        sentences.append(
            f"Binding constraint: {ticker} is held at the {pct(cap, 0)} maximum a single asset may have."
        )
    elif weight <= CAP_TOLERANCE:
        sentences.append(f"Binding constraint: {ticker} is held at 0% because short-selling is not allowed.")
    else:
        sentences.append(
            f"No constraint binds {ticker}: its weight comes from the risk/return trade-off "
            f"(the {pct(cap, 0)} single-asset cap is not reached)."
        )

    sentences.append(
        f"Risk assumption: annual volatility {pct(float(np.sqrt(assumptions.covariance[i, i])))} "
        f"and expected annual return {pct(float(assumptions.expected_returns[i]))}; "
        f"the investor's risk-aversion setting is {bl.risk_lambda:g}."
    )

    others = [(abs(float(c)), j, float(c)) for j, c in enumerate(_correlations(assumptions.covariance)[i]) if j != i]
    for _, j, c in sorted(others, reverse=True)[:TOP_CORRELATIONS]:
        sentences.append(f"Correlation of {ticker} with {tickers[j]} is {c:.2f}.")

    view = next((v for v in bl.views if v.ticker == ticker), None)
    if view is None:
        reason = bl.skipped_views.get(ticker, "no view was formed")
        sentences.append(f"No sentiment or forecast view applies to {ticker} ({reason}).")
    else:
        if view.sentiment_score is not None:
            sentences.append(
                f"News sentiment for {ticker} is {view.sentiment_score:+.2f} on a -1 to +1 scale "
                f"from {view.n_headlines} recent headlines."
            )
        moved = "raised" if view.posterior_return > view.prior_return else "lowered"
        sentences.append(
            f"The view {moved} expected return from {pct(view.prior_return)} (neutral prior) "
            f"to {pct(view.posterior_return)}."
        )

    direction = "more" if shift.shift > 0 else "less"
    sentences.append(
        f"Without any views the weight would be {pct(shift.prior_weight)}; the views changed it by "
        + ("0.0 percentage points." if abs(shift.shift) < 5e-4 else f"{points(shift.shift)} ({direction})." )
    )
    sentences.append(
        f"Using Phase 3's plain historical-return optimizer instead would give {pct(shift.historical_weight)}."
    )
    return _number_facts(sentences)


def _correlations(cov: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


def what_if_facts(baseline, scenario, applied: dict, horizon_years: int, base_horizon_years: int) -> list[Fact]:
    """Facts comparing the user's current plan with the what-if plan.

    `baseline` / `scenario` are SimulationResponse objects; `applied` holds the
    parameters that changed (minor units for money).
    """
    changes = []
    if "monthly_contribution" in applied:
        changes.append(
            f"monthly investment {inr(baseline.monthly_contribution)} -> {inr(scenario.monthly_contribution)}"
        )
    if "horizon_years" in applied:
        changes.append(f"horizon {base_horizon_years} years -> {horizon_years} years")
    if "target_amount" in applied:
        changes.append(f"goal {inr(applied['target_amount'])}")

    sentences = [
        "What changed: " + "; ".join(changes) + ".",
        f"Total money put in: {inr(baseline.total_contributed)} before, {inr(scenario.total_contributed)} after.",
        f"Median final wealth: {inr(baseline.terminal.p50)} before, {inr(scenario.terminal.p50)} after.",
        f"Bad case (5th percentile) final wealth: {inr(baseline.terminal.p5)} before, "
        f"{inr(scenario.terminal.p5)} after; good case (95th percentile): "
        f"{inr(baseline.terminal.p95)} before, {inr(scenario.terminal.p95)} after.",
        f"Probability of ending below the money put in: {pct(baseline.probability_of_loss, 0)} before, "
        f"{pct(scenario.probability_of_loss, 0)} after.",
    ]
    if scenario.probability_of_target is not None:
        goal = inr(scenario.target_amount)
        if baseline.probability_of_target is not None and baseline.target_amount == scenario.target_amount:
            sentences.append(
                f"Probability of reaching {goal}: {pct(baseline.probability_of_target, 0)} before, "
                f"{pct(scenario.probability_of_target, 0)} after."
            )
        else:
            sentences.append(f"Probability of reaching {goal}: {pct(scenario.probability_of_target, 0)}.")
    sentences.append(
        f"Based on {scenario.n_paths} simulated futures with expected portfolio return "
        f"{pct(scenario.assumptions.portfolio_expected_return)} and volatility "
        f"{pct(scenario.assumptions.portfolio_volatility)} a year."
    )
    return _number_facts(sentences)
