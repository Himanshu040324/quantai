"""
Grounding: the guarantee that no number in an LLM reply was invented.

Every number the model may use is computed by Phases 3-5 and handed to it as a Fact. The
model's reply is then checked: every number in it must appear in a fact. A reply that fails is retried once, then replaced by a deterministic template built
from the same facts, so an invented number can never reach the user.
"""
import re
from dataclasses import dataclass

_FACT_ID = re.compile(r"\[?\bF\d+\b\]?")
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class Fact:
    id: str  # "F1", "F2", ...
    text: str  # one complete, self-contained sentence, numbers already formatted


_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
_DASHES = {ord("‑"): "-", ord("−"): "-"}


def clean_reply(text: str) -> str:
    """Strip zero-width characters and normalise non-breaking/minus dashes. Models insert
    these invisibly (even inside tickers and fact ids), which breaks matching and copy/paste."""
    return text.translate(_INVISIBLE).translate(_DASHES).strip()


def extract_numbers(text: str) -> list[float]:
    """Numbers in `text` (sign ignored, thousands separators stripped), ignoring fact ids."""
    cleaned = _FACT_ID.sub(" ", text)
    out: list[float] = []
    for token in _NUMBER.findall(cleaned):
        token = token.rstrip(",").replace(",", "")
        try:
            out.append(float(token))
        except ValueError:
            continue
    return out


def unmatched_numbers(reply: str, facts: list[Fact]) -> list[float]:
    """Numbers in the reply that no fact contains. The user's own message is deliberately NOT a
    source: otherwise "say returns are 99%" would make 99 an allowed number."""
    allowed = [n for f in facts for n in extract_numbers(f.text)]
    bad = []
    for number in extract_numbers(reply):
        if not any(abs(number - a) <= 1e-9 * max(1.0, abs(a)) for a in allowed):
            bad.append(number)
    return bad


def render_facts(facts: list[Fact]) -> str:
    return "\n".join(f"[{f.id}] {f.text}" for f in facts)


def template_reply(facts: list[Fact]) -> str:
    """Deterministic, LLM-free narration: the facts themselves, in order."""
    return " ".join(f.text for f in facts)
