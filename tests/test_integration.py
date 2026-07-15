"""
Integration tests - requires docker compose up to be running.

Run: uv run pytest tests/test_integration.py -v -m integration

These tests prove the full pipeline works end-to-end:
raw log -> API -> normalization -> model -> DB -> response
"""

from __future__ import annotations

import json
import time

import pytest
import requests

from contextwatch.core.config import settings

BASE_URL = "http://localhost:8000/api/v1"
AUTH_HEADERS = {"X-API-Key": settings.API_KEY}

pytestmark = pytest.mark.integration


def _wait_for_api(timeout_seconds: int = 60) -> None:
    """Wait for the API health endpoint to become available."""
    deadline = time.time() + timeout_seconds
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            response = requests.get(f"{BASE_URL}/health", timeout=5)
            if response.status_code == 200:
                return
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc
        time.sleep(2)
    raise RuntimeError("API did not become ready in time") from last_error


def test_full_pipeline_single_mcp_log() -> None:
    """Classify a real MCP log and verify it is stored and retrievable."""
    _wait_for_api()
    log = {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {"name": "nonexistent_phantom_tool", "arguments": {"action": "fake"}},
        "id": "integration_test_1",
        "session_id": "integration_session",
    }

    response = requests.post(f"{BASE_URL}/logs/single", json={"raw_log": log}, headers=AUTH_HEADERS, timeout=30)
    assert response.status_code == 201
    payload = response.json()
    assert payload["success"] is True
    log_id = payload["data"]["id"]
    assert payload["data"]["anomaly_class"] in {
        "NORMAL",
        "TOOL_HALLUCINATION",
        "CONTEXT_POISONING",
        "DELEGATION_CHAIN_FAILURE",
        "REGISTRY_OVERFLOW",
    }

    fetched = requests.get(f"{BASE_URL}/logs/{log_id}", headers=AUTH_HEADERS, timeout=30)
    assert fetched.status_code == 200
    assert fetched.json()["data"]["id"] == log_id
    assert fetched.json()["data"]["embedding"] is not None
    assert len(fetched.json()["data"]["embedding"]) == 128


def test_full_pipeline_batch_upload() -> None:
    """Upload a JSONL batch and wait for the background job to complete."""
    _wait_for_api()
    lines = []
    for index in range(10):
        lines.append(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "params": {"name": "web_search", "arguments": {"query": f"test {index}"}},
                    "id": f"batch_test_{index}",
                    "session_id": f"batch_session_{index}",
                }
            )
        )

    content = "\n".join(lines).encode("utf-8")
    response = requests.post(
        f"{BASE_URL}/logs/batch",
        files={"file": ("integration_test.jsonl", content, "text/plain")},
        headers=AUTH_HEADERS,
        timeout=30,
    )
    assert response.status_code == 202
    job_id = response.json()["data"]["job_id"]

    final_job = None
    for _ in range(30):
        time.sleep(1)
        job_response = requests.get(f"{BASE_URL}/jobs/{job_id}", headers=AUTH_HEADERS, timeout=30)
        final_job = job_response.json()["data"]
        if final_job["status"] == "DONE":
            break
        assert final_job["status"] in {"PENDING", "RUNNING"}

    assert final_job is not None
    assert final_job["status"] == "DONE"
    assert final_job["processed_logs"] == 10
    assert final_job["failed_logs"] == 0


def test_stats_overview_after_inserts() -> None:
    """Stats endpoint returns class distribution after inserts."""
    _wait_for_api()
    response = requests.get(f"{BASE_URL}/stats/overview", headers=AUTH_HEADERS, timeout=30)
    assert response.status_code == 200
    payload = response.json()["data"]
    assert payload["total_logs"] > 0
    assert "class_distribution" in payload
    assert "source_breakdown" in payload


def test_similar_logs_pgvector() -> None:
    """Get one stored log and verify the similarity endpoint responds."""
    _wait_for_api()
    response = requests.get(f"{BASE_URL}/logs?limit=1", headers=AUTH_HEADERS, timeout=30)
    items = response.json()["data"]["items"]
    if not items:
        pytest.skip("No logs in DB - run the single/batch tests first")

    log_id = items[0]["id"]
    similar_response = requests.get(f"{BASE_URL}/stats/similar/{log_id}", headers=AUTH_HEADERS, timeout=30)
    assert similar_response.status_code == 200
    similar = similar_response.json()["data"]["similar_logs"]
    assert all(item["id"] != log_id for item in similar)
