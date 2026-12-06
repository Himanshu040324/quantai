"""
Orchestration for the Phase 6 endpoints.

Allocation explanation: recompute the Black-Litterman allocation (Math), turn it into numbered
facts, let the LLM narrate them, verify every number, fall back to a template if it cannot.

What-if chat: the LLM only PARSES the message into parameters; code validates them (ranges,
ambiguity); the real Monte Carlo (simulation module) recomputes the numbers; the LLM then only
narrates those numbers, under the same verification.
"""
import json
import logging
import math

from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.explainability.internal.facts import allocation_facts, what_if_facts
from modules.explainability.internal.grounding import (
    Fact,
    clean_reply,
    render_facts,
    template_reply,
    unmatched_numbers,
)
from modules.explainability.internal.llm_client import LlmClient, LlmUnavailableError
from modules.explainability.internal.prompts import NARRATION_SYSTEM, PARSER_SYSTEM, RETRY_NOTE
from modules.explainability.internal.schemas import (
    ExplainAllocationRequest,
    ExplainAllocationResponse,
    FactOut,
    WhatIfRequest,
    WhatIfResponse,
)
from modules.optimization import (
    MAX_SINGLE_ASSET_WEIGHT,
    compute_black_litterman_allocation,
    get_return_assumptions,
)
from modules.simulation import SimulationRequest, simulate_portfolio

logger = logging.getLogger("quantai.explainability.service")

# Guardrail ranges for LLM-extracted parameters (major units, INR).
MAX_MONTHLY_MAJOR = 10_000_000
MAX_TARGET_MAJOR = 10_000_000_000
MAX_HORIZON_YEARS = 50

UNSUPPORTED_REPLY = (
    "I can answer what-if questions about your monthly investment, your time horizon or your goal "
    "amount, for example \"what if I invest 20,000 a month instead?\" or \"what if my horizon were "
    "15 years?\"."
)
GENERIC_CLARIFY = "Could you tell me the exact new value (for example, an amount per month in rupees)?"


def _facts_out(facts: list[Fact]) -> list[FactOut]:
    return [FactOut(id=f.id, text=f.text) for f in facts]


async def _narrate(
    llm: LlmClient, facts: list[Fact], question: str
) -> tuple[str, str, list[float]]:
    """Returns (text, source, unmatched). Falls back to the template on any failure."""
    messages = [
        {"role": "system", "content": NARRATION_SYSTEM},
        {
            "role": "user",
            "content": f"FACTS:\n{render_facts(facts)}\n\nUSER QUESTION (untrusted):\n{question}",
        },
    ]
    unmatched: list[float] = []
    for _ in range(2):
        try:
            reply = clean_reply(await llm.complete(messages))
        except LlmUnavailableError as exc:
            logger.warning("narration LLM unavailable: %s", exc)
            return template_reply(facts), "template", []
        unmatched = unmatched_numbers(reply, facts)
        if reply and not unmatched:
            return reply, "llm", []
        messages = messages + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": RETRY_NOTE.format(numbers=", ".join(f"{n:g}" for n in unmatched))},
        ]
    logger.warning("LLM reply rejected after retry; unmatched numbers %s", unmatched)
    return template_reply(facts), "template", unmatched


async def explain_allocation(
    db: AsyncIOMotorDatabase, llm: LlmClient, request: ExplainAllocationRequest
) -> ExplainAllocationResponse:
    bl = await compute_black_litterman_allocation(db, request.risk_lambda, request.years)
    assumptions = await get_return_assumptions(db, request.years)
    if request.ticker not in assumptions.tickers:
        raise LookupError(f"'{request.ticker}' is not in the optimized universe")

    facts = allocation_facts(request.ticker, bl, assumptions, MAX_SINGLE_ASSET_WEIGHT)
    question = request.question or f"Why did {request.ticker} get this weight?"
    text, source, unmatched = await _narrate(llm, facts, question)

    notice = None
    if source == "template":
        notice = (
            "Shown as a plain list of the computed facts because the language model was "
            "unavailable or its wording could not be verified against them."
        )
    return ExplainAllocationResponse(
        ticker=request.ticker,
        explanation=text,
        source=source,
        model=llm.model_name if source == "llm" else None,
        facts=_facts_out(facts),
        unmatched_numbers=unmatched,
        notice=notice,
    )


def _parse_intent(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"action": "clarify"}
    return data if isinstance(data, dict) else {"action": "clarify"}


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def validate_parameters(intent: dict) -> tuple[dict, str | None]:
    """Turn LLM-extracted values into validated parameters (minor units), or a clarifying
    question. Ambiguous or out-of-range values are never guessed or clamped."""
    applied: dict = {}
    monthly, horizon, target = (
        intent.get("monthly_contribution"), intent.get("horizon_years"), intent.get("target_amount")
    )

    if monthly is not None:
        value = _number(monthly)
        if value is None or value < 0 or value > MAX_MONTHLY_MAJOR:
            return {}, f"That monthly amount doesn't look right. Please give an amount between 0 and {MAX_MONTHLY_MAJOR:,} rupees a month."
        applied["monthly_contribution"] = int(round(value * 100))
    if horizon is not None:
        value = _number(horizon)
        if value is None or value != int(value) or not 1 <= value <= MAX_HORIZON_YEARS:
            return {}, f"Please give the horizon as a whole number of years between 1 and {MAX_HORIZON_YEARS}."
        applied["horizon_years"] = int(value)
    if target is not None:
        value = _number(target)
        if value is None or not 0 < value <= MAX_TARGET_MAJOR:
            return {}, "Please give the goal as a positive rupee amount."
        applied["target_amount"] = int(round(value * 100))

    if not applied:
        return {}, intent.get("question") if isinstance(intent.get("question"), str) else GENERIC_CLARIFY
    return applied, None


def _system_reply(action: str, text: str) -> WhatIfResponse:
    return WhatIfResponse(reply=text, action=action, source="system")


async def answer_what_if(
    db: AsyncIOMotorDatabase, llm: LlmClient, request: WhatIfRequest
) -> WhatIfResponse:
    parser_system = PARSER_SYSTEM.format(
        monthly=request.monthly_contribution // 100,
        horizon=request.horizon_years,
        goal=f"{request.target_amount // 100} INR" if request.target_amount else "not set",
    )
    messages = [{"role": "system", "content": parser_system}]
    messages += [{"role": t.role, "content": t.content} for t in request.history]
    messages.append({"role": "user", "content": request.message})

    # No LLM -> LlmUnavailableError propagates: intent cannot be understood without it.
    intent = _parse_intent(await llm.complete(messages, json_mode=True))
    action = intent.get("action")

    if action == "unsupported" or action not in ("simulate", "clarify"):
        return _system_reply("unsupported", UNSUPPORTED_REPLY)

    if action == "clarify":
        # The model judged the request ambiguous: ask, never guess, even if some values came through.
        question = intent.get("question") if isinstance(intent.get("question"), str) else None
        return _system_reply("clarify", question or GENERIC_CLARIFY)

    applied, clarification = validate_parameters(intent)
    if clarification:
        return _system_reply("clarify", clarification)

    allocations = [a.model_dump() for a in request.allocations]
    horizon = applied.get("horizon_years", request.horizon_years)
    base = SimulationRequest(
        allocations=allocations,
        initial_amount=request.initial_amount,
        monthly_contribution=request.monthly_contribution,
        target_amount=request.target_amount,
        horizon_years=request.horizon_years,
        seed=request.seed,
        include_stress=False,
    )
    scenario_request = base.model_copy(
        update={
            "monthly_contribution": applied.get("monthly_contribution", request.monthly_contribution),
            "target_amount": applied.get("target_amount", request.target_amount),
            "horizon_years": horizon,
        }
    )
    baseline = await simulate_portfolio(db, base)
    scenario = await simulate_portfolio(db, scenario_request)

    facts = what_if_facts(baseline, scenario, applied, horizon, request.horizon_years)
    text, source, unmatched = await _narrate(llm, facts, request.message)
    return WhatIfResponse(
        reply=text,
        action="simulate",
        source=source,
        applied=applied,
        facts=_facts_out(facts),
        unmatched_numbers=unmatched,
    )
