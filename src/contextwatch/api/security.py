"""API-key authentication dependency."""

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, status

from contextwatch.core.config import settings

__all__ = ["require_api_key"]


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Require a configured API key on every non-health endpoint."""
    expected = settings.API_KEY
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API key is not configured.",
        )
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key (set the X-API-Key header).",
        )
