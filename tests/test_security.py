"""Tests for the opt-in API-key authentication dependency."""
from __future__ import annotations

import pytest
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

from contextwatch.api.main import create_app
from contextwatch.api import security
from contextwatch.core.config import settings


@pytest.mark.asyncio
async def test_auth_rejects_unconfigured_key(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "")
    with pytest.raises(HTTPException) as exc:
        await security.require_api_key(x_api_key=None)
    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_auth_rejects_missing_key(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "s3cret")
    with pytest.raises(HTTPException) as exc:
        await security.require_api_key(x_api_key=None)
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_auth_rejects_wrong_key(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "s3cret")
    with pytest.raises(HTTPException) as exc:
        await security.require_api_key(x_api_key="nope")
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_auth_accepts_correct_key(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "s3cret")
    assert await security.require_api_key(x_api_key="s3cret") is None


@pytest.mark.asyncio
async def test_logs_route_requires_authentication_before_database_access(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "s3cret")
    secured_app = create_app()
    async with AsyncClient(transport=ASGITransport(app=secured_app), base_url="http://test") as client:
        response = await client.get("/api/v1/logs")
    assert response.status_code == 401


def test_wildcard_cors_configuration_is_rejected(monkeypatch):
    monkeypatch.setattr(settings, "CORS_ALLOW_ORIGINS", "*")
    with pytest.raises(RuntimeError, match="explicit origins"):
        create_app()
