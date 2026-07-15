"""Session-level anomaly scoring (self-supervised sequence detector).

The per-line endpoints answer "is *this event* anomalous?". This endpoint answers
"is *this session* behaving abnormally?" using the DeepLog-style sequence detector
trained on NORMAL sessions only — so it flags novel, sequence-level anomalies
(broken delegation chains, registry bursts, out-of-order protocol use) that no
per-line classifier or signature rule can see.

Design: request-scoped buffering. The caller posts the whole ordered list of a
session's raw events and gets one anomaly score back. This is deliberately
stateless (no in-process per-session buffer), so it behaves correctly across
workers and survives restarts — unlike the legacy in-RAM SessionTracker.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from contextwatch.api.security import require_api_key
from contextwatch.core.classifier import ClassifierService, get_classifier
from contextwatch.core.normalizer import extract_session_id

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/sessions", tags=["Sessions"])


class SessionScoreInput(BaseModel):
    """An ordered buffer of a single session's raw protocol events."""

    events: list[dict] = Field(..., min_length=1, description="Ordered raw MCP/A2A logs")
    session_id: str = Field(..., min_length=1)


def _validate_session_events(session_id: str, events: list[dict]) -> None:
    event_session_ids = {sid for event in events if (sid := extract_session_id(event))}
    if event_session_ids and event_session_ids != {session_id}:
        raise HTTPException(status_code=422, detail="All events must belong to the submitted session_id")
    order = [event.get("event_index", event.get("turn")) for event in events]
    numeric = [value for value in order if isinstance(value, (int, float))]
    if numeric and numeric != sorted(numeric):
        raise HTTPException(status_code=422, detail="Events must be in ascending event_index or turn order")


@router.post("/score")
async def score_session(
    body: SessionScoreInput,
    classifier: ClassifierService = Depends(get_classifier),
    _: None = Depends(require_api_key),
) -> JSONResponse:
    """Return the session anomaly score + per-event surprise breakdown."""
    _validate_session_events(body.session_id, body.events)
    result = classifier.score_session(body.events)
    if not result.get("available"):
        raise HTTPException(status_code=503, detail=result.get("reason", "sequence detector unavailable"))
    result["session_id"] = body.session_id
    return JSONResponse(status_code=200, content={"success": True, "data": result, "error": None})
