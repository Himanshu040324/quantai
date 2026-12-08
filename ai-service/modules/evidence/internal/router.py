"""GET /evidence: the Methodology and Evidence page's data (read-only)."""
from fastapi import APIRouter, HTTPException

from modules.evidence.internal.service import EvidenceUnavailable, build_evidence

router = APIRouter(prefix="/evidence", tags=["evidence"])


@router.get("")
async def evidence() -> dict:
    try:
        return build_evidence()
    except EvidenceUnavailable as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
