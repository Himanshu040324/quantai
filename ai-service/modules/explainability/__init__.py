"""
Public contract for the explainability module (Phase 6, Gen AI).

The LLM narrates numbers computed by the Math layer and parses what-if intent; it never
decides an allocation and every number it states is verified against computed facts.

Exposes `router` only; other modules have no need to call into it.
"""
from modules.explainability.internal.router import router

__all__ = ["router"]
