"""
Thin API client for Streamlit pages.

Reads API_BASE_URL from the environment and always returns (data, error)
tuples instead of raising exceptions into the UI layer.
"""

from __future__ import annotations

import os
from typing import Any

import requests

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "")

__all__ = ["API_BASE_URL", "APIClient", "api"]


class APIClient:
    """Small HTTP client for the ContextWatch FastAPI backend."""

    def __init__(self, base_url: str = API_BASE_URL) -> None:
        """Initialize the API client."""
        self.base_url = base_url.rstrip("/")
        self.timeout = 30
        # The same API key is required by every protected backend route.
        self.headers = {"X-API-Key": API_KEY} if API_KEY else {}

    def health(self) -> tuple[dict[str, Any] | None, str | None]:
        """GET /api/v1/health."""
        return self._get("/api/v1/health")

    def classify_single(self, raw_log: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        """POST /api/v1/logs/single."""
        return self._post("/api/v1/logs/single", json={"raw_log": raw_log})

    def classify_batch(
        self, file_bytes: bytes, filename: str
    ) -> tuple[dict[str, Any] | None, str | None]:
        """POST /api/v1/logs/batch."""
        files = {"file": (filename, file_bytes, "application/jsonl")}
        return self._post("/api/v1/logs/batch", files=files)

    def get_job(self, job_id: str) -> tuple[dict[str, Any] | None, str | None]:
        """GET /api/v1/jobs/{job_id}."""
        return self._get(f"/api/v1/jobs/{job_id}")

    def list_logs(
        self,
        anomaly_class: str | None = None,
        source_system: str | None = None,
        batch_job_id: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """GET /api/v1/logs."""
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if anomaly_class:
            params["anomaly_class"] = anomaly_class
        if source_system:
            params["source_system"] = source_system
        if batch_job_id:
            params["batch_job_id"] = batch_job_id
        return self._get("/api/v1/logs", params=params)

    def get_stats_overview(self) -> tuple[dict[str, Any] | None, str | None]:
        """GET /api/v1/stats/overview."""
        return self._get("/api/v1/stats/overview")

    def get_similar_logs(self, log_id: str) -> tuple[dict[str, Any] | None, str | None]:
        """GET /api/v1/stats/similar/{log_id}."""
        return self._get(f"/api/v1/stats/similar/{log_id}")

    def get_log(self, log_id: str) -> tuple[dict[str, Any] | None, str | None]:
        """GET /api/v1/logs/{log_id}."""
        return self._get(f"/api/v1/logs/{log_id}")

    def get_rca(self, log_id: str) -> tuple[dict[str, Any] | None, str | None]:
        """GET /api/v1/rca/{log_id}"""
        return self._get(f"/api/v1/rca/{log_id}")

    def get_eval_report(self) -> tuple[dict[str, Any] | None, str | None]:
        """GET /api/v1/eval/report — the consolidated honest evaluation report."""
        return self._get("/api/v1/eval/report")

    def score_session(
        self, events: list[dict[str, Any]], session_id: str | None = None
    ) -> tuple[dict[str, Any] | None, str | None]:
        """POST /api/v1/sessions/score — self-supervised session anomaly score."""
        return self._post("/api/v1/sessions/score", json={"events": events, "session_id": session_id})

    def _get(self, path: str, params: dict[str, Any] | None = None) -> tuple[Any, str | None]:
        """Internal GET with error handling."""
        try:
            response = requests.get(
                f"{self.base_url}{path}", params=params, timeout=self.timeout,
                headers=self.headers,
            )
            return self._parse_response(response)
        except requests.exceptions.ConnectionError:
            return None, "Cannot connect to API — is the backend running?"
        except requests.exceptions.Timeout:
            return None, "API request timed out"
        except Exception as exc:  # pragma: no cover - defensive UI boundary
            return None, str(exc)

    def _post(
        self,
        path: str,
        json: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> tuple[Any, str | None]:
        """Internal POST with error handling."""
        try:
            response = requests.post(
                f"{self.base_url}{path}", json=json, files=files, timeout=self.timeout,
                headers=self.headers,
            )
            return self._parse_response(response)
        except requests.exceptions.ConnectionError:
            return None, "Cannot connect to API — is the backend running?"
        except requests.exceptions.Timeout:
            return None, "API request timed out"
        except Exception as exc:  # pragma: no cover - defensive UI boundary
            return None, str(exc)

    def _parse_response(self, response: requests.Response) -> tuple[Any, str | None]:
        """Parse a standard ContextWatch API envelope."""
        try:
            body = response.json()
        except ValueError:
            if response.ok:
                return None, "API returned a non-JSON response"
            return None, response.text or f"HTTP {response.status_code}"

        if response.ok and isinstance(body, dict) and body.get("success") is True:
            return body.get("data"), None

        if isinstance(body, dict):
            message = body.get("error") or body.get("detail") or f"HTTP {response.status_code}"
            return None, message

        return None, f"HTTP {response.status_code}"


api = APIClient()
