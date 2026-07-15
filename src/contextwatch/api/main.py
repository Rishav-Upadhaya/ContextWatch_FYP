"""FastAPI application for ContextWatch."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from starlette.exceptions import HTTPException as StarletteHTTPException

from contextwatch.api.routes import jobs, logs, stats, sessions
from contextwatch.api.routes import rca, eval as eval_route
from contextwatch.api.security import require_api_key
from contextwatch.core.classifier import get_classifier
from contextwatch.core.config import settings
from contextwatch.db.graph import close_graph_driver, get_graph_driver, init_graph_constraints
from contextwatch.db.session import AsyncSessionLocal

__all__ = ["app", "create_app"]

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
	"""Load model on startup, clean up on shutdown."""
	logger.info("ContextWatch starting up...")

	classifier = get_classifier()
	try:
		classifier.load()
		logger.info("ClassifierService ready")
	except Exception:
		logger.exception("Classifier failed to load during startup")
		if settings.APP_ENV.lower() not in {"development", "test"}:
			raise

	neo4j_ok = await init_graph_constraints()
	if neo4j_ok:
		logger.info("Neo4j KG ready")
	else:
		logger.warning("Neo4j unavailable — graph features disabled")

	logger.info("Application ready.")
	yield

	await close_graph_driver()
	logger.info("ContextWatch shutting down...")


def create_app() -> FastAPI:
	"""Create the FastAPI application instance."""
	app = FastAPI(
		title="ContextWatch API",
		version="1.0.0",
		description="AI-powered anomaly detection and classification API",
		lifespan=lifespan,
	)

	origins = [o.strip() for o in settings.CORS_ALLOW_ORIGINS.split(",") if o.strip()]
	if not origins or "*" in origins:
		raise RuntimeError("CORS_ALLOW_ORIGINS must contain explicit origins")
	app.add_middleware(
		CORSMiddleware,
		allow_origins=origins or ["*"],
		allow_credentials=False,
		allow_methods=["*"],
		allow_headers=["*"],
	)

	secured = [Depends(require_api_key)]
	app.include_router(logs.router, dependencies=secured)
	app.include_router(jobs.router, dependencies=secured)
	app.include_router(stats.router, dependencies=secured)
	app.include_router(sessions.router, dependencies=secured)
	app.include_router(eval_route.router, dependencies=secured)
	app.include_router(rca.router, prefix="/api/v1", tags=["rca"], dependencies=secured)

	@app.get("/api/v1/health", tags=["Health"])
	async def health_check() -> JSONResponse:
		"""Check database connectivity and return health status."""
		classifier = get_classifier()
		db_ok = False
		neo4j_ok = False
		try:
			async with AsyncSessionLocal() as session:
				await session.execute(text("SELECT 1"))
			db_ok = True
		except Exception:  # pragma: no cover - defensive for infra issues
			pass

		try:
			driver = await get_graph_driver()
			if driver is not None:
				await driver.verify_connectivity()
				neo4j_ok = True
		except Exception:  # pragma: no cover - defensive for infra issues
			pass

		return JSONResponse(
			status_code=200 if (db_ok and classifier.is_loaded) else 503,
			content={
				"success": True,
				"data": {
					"status": "ok" if (db_ok and classifier.is_loaded) else "degraded",
					"db_connected": db_ok,
					"neo4j_connected": neo4j_ok,
					**classifier.health(),
				},
				"error": None,
			},
		)

	@app.exception_handler(StarletteHTTPException)
	async def http_exception_handler(
		request: Request, exc: StarletteHTTPException
	) -> JSONResponse:
		"""Return a consistent envelope for HTTP exceptions."""
		if exc.status_code == 404:
			return JSONResponse(
				status_code=404,
				content={
					"success": False,
					"data": None,
					"error": "Not Found",
				},
			)
		return JSONResponse(
			status_code=exc.status_code,
			content={
				"success": False,
				"data": None,
				"error": exc.detail,
			},
		)

	@app.exception_handler(Exception)
	async def unhandled_exception_handler(
		request: Request, exc: Exception
	) -> JSONResponse:
		"""Return a consistent envelope for 500 responses."""
		logger.exception("Unhandled exception")
		return JSONResponse(
			status_code=500,
			content={
				"success": False,
				"data": None,
				"error": "Internal Server Error",
			},
		)

	return app


app = create_app()
