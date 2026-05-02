"""
GET /api/v1/rca/{log_id}  — Per-log Root Cause Analysis
"""
from __future__ import annotations

import uuid
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from contextwatch.db.session import get_db
from contextwatch.db.repository import LogRepository
from contextwatch.core.rca_engine import RCAEngine

router  = APIRouter()
_engine = RCAEngine()


@router.get("/rca/{log_id}")
async def get_rca(
    log_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """
    Run Root Cause Analysis for a specific classified log.
    """
    # Verify log exists in PostgreSQL
    log_repo = LogRepository(db)
    log = await log_repo.get_by_id(log_id)
    if not log:
        raise HTTPException(status_code=404, detail="Log not found in database")
    
    # Run RCA from Neo4j
    result = await _engine.analyze(str(log_id))
    
    return JSONResponse(content={
        "success": True,
        "data": result.to_dict(),
        "error": None,
    })
