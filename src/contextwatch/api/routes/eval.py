"""Serve the honest evaluation report to the UI.

The Streamlit container has no access to ``artifacts/`` (only the app container
mounts it), so the credibility dashboard fetches the consolidated honest report
through the API rather than the filesystem. Regenerate the file with
``uv run python -m evaluation.run_all``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/eval", tags=["Eval"])

REPORT_PATH = Path("artifacts/reports/honest_eval_report.json")


@router.get("/report")
async def get_eval_report() -> JSONResponse:
    """Return the consolidated 3-detector honest evaluation report."""
    if not REPORT_PATH.exists():
        return JSONResponse(
            status_code=404,
            content={"success": False, "data": None,
                     "error": "Honest eval report not found — run `python -m evaluation.run_all`."},
        )
    try:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:  # pragma: no cover - defensive
        return JSONResponse(
            status_code=500,
            content={"success": False, "data": None, "error": f"Could not read report: {exc}"},
        )
    return JSONResponse(status_code=200, content={"success": True, "data": report, "error": None})
