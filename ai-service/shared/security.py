"""Service-to-service authentication for ai-service.

ai-service has no user accounts: the Express gateway authenticates users and decides which
profile-derived values (risk level, capital, horizon) to send. When deployed on a public host
the service must therefore accept only calls that carry the gateway's shared secret, or anyone
could call /explain and /backtest directly and spend the LLM quota.

Enforced only when INTERNAL_API_KEY is configured, so local development needs no setup.
GET /health stays open for the host's health check.
"""
import hmac
import logging

from fastapi import Request
from fastapi.responses import JSONResponse

from shared.config import get_settings

logger = logging.getLogger("quantai.security")

INTERNAL_KEY_HEADER = "x-internal-key"
OPEN_PATHS = frozenset({"/health"})


async def require_internal_key(request: Request, call_next):
    key = get_settings().internal_api_key
    if key and request.url.path not in OPEN_PATHS:
        supplied = request.headers.get(INTERNAL_KEY_HEADER, "")
        if not hmac.compare_digest(supplied.encode(), key.encode()):
            logger.warning("rejected %s %s: missing or wrong internal key", request.method, request.url.path)
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
    return await call_next(request)
