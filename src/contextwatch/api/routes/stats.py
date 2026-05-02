"""
GET /api/v1/stats/overview       — class distribution, totals
GET /api/v1/stats/similar/{id}   — pgvector top-5 similar logs
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from contextwatch.api.schemas.log import LogResponse
from contextwatch.db.repository import LogRepository
from contextwatch.db.session import get_db

__all__ = ["router"]

router = APIRouter(prefix="/api/v1/stats", tags=["Stats"])


@router.get("/overview")
async def stats_overview(db: AsyncSession = Depends(get_db)) -> JSONResponse:
	"""Get aggregate statistics for all stored logs."""
	repo = LogRepository(db)
	stats = await repo.get_stats_overview()
	return JSONResponse(content={"success": True, "data": stats, "error": None})


@router.get("/similar/{log_id}")
async def similar_logs(log_id: uuid.UUID, db: AsyncSession = Depends(get_db)) -> JSONResponse:
	"""Find logs with embeddings similar to the specified log."""
	repo = LogRepository(db)
	log = await repo.get_by_id(log_id)
	if not log:
		raise HTTPException(status_code=404, detail="Log not found")
	if log.embedding is None:
		raise HTTPException(status_code=422, detail="Log has no embedding")

	similar = await repo.find_similar(log.embedding, limit=5)
	# Exclude the query log itself from results
	similar = [s for s in similar if s.id != log_id][:5]
	items = [LogResponse.model_validate(s).model_dump(mode="json") for s in similar]
	return JSONResponse(
		content={
			"success": True,
			"data": {"query_log_id": str(log_id), "similar_logs": items},
			"error": None,
		},
	)
