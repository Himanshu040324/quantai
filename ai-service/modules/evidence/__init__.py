"""
Public contract for the evidence module (Phase 9.6c).

Read-only summary of the saved study reports (ML study, main backtest, robustness study) plus
the explanation-guard evidence, for the app's Methodology and Evidence page. Nothing is
recomputed on a request except the guard cases, which are pure and instant.

Exposes:
- `router`: GET /evidence.
- `build_evidence`: the same summary, callable in-process.
"""
from modules.evidence.internal.router import router
from modules.evidence.internal.service import EvidenceUnavailable, build_evidence

__all__ = ["router", "build_evidence", "EvidenceUnavailable"]
