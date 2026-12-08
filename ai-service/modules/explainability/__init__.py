"""
Public contract for the explainability module (Phase 6, Gen AI).

The LLM narrates numbers computed by the Math layer and parses what-if intent; it never
decides an allocation and every number it states is verified against computed facts.

Exposes:
- `router`: the explanation and what-if routes.
- `evaluate_guard_cases`: the adversarial evidence for the number guard (Phase 9.6c), used by
  the evidence module and the report tables.
"""
from modules.explainability.internal.guard_evidence import evaluate_guard_cases
from modules.explainability.internal.router import router

__all__ = ["router", "evaluate_guard_cases"]
