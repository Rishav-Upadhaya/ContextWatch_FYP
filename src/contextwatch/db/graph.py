"""
Neo4j graph database connection for ContextWatch.

Uses the official neo4j Python async driver.
Provides a context manager for graph sessions.

Graceful degradation: if Neo4j is unavailable, operations
log a warning and return None — classification is never blocked.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from neo4j import AsyncDriver, AsyncGraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable

from contextwatch.core.config import settings

logger = logging.getLogger(__name__)

__all__ = ["get_graph_driver", "get_graph_session", "init_graph_constraints", "close_graph_driver"]

_driver: Optional[AsyncDriver] = None


async def get_graph_driver() -> Optional[AsyncDriver]:
    """Return the singleton Neo4j async driver, or None if unavailable."""
    global _driver

    if not settings.NEO4J_ENABLED:
        return None

    if _driver is None:
        try:
            _driver = AsyncGraphDatabase.driver(
                settings.NEO4J_URI,
                auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
                max_connection_lifetime=3600,
                max_connection_pool_size=10,
            )
            await _driver.verify_connectivity()
            logger.info("Neo4j connected: %s", settings.NEO4J_URI)
        except (ServiceUnavailable, AuthError, Exception) as exc:
            logger.warning("Neo4j unavailable: %s. Graph features disabled.", exc)
            if _driver is not None:
                await _driver.close()
            _driver = None

    return _driver


@asynccontextmanager
async def get_graph_session():
    """Async context manager for Neo4j sessions.

    Yields None if Neo4j is unavailable — callers must handle None.
    """
    driver = await get_graph_driver()
    if driver is None:
        yield None
        return

    async with driver.session(database="neo4j") as session:
        try:
            yield session
        except Exception as exc:
            logger.error("Neo4j session error: %s", exc)
            raise


async def init_graph_constraints() -> bool:
    """Create Neo4j constraints and indexes at app startup."""
    constraints = [
        "CREATE CONSTRAINT session_id_unique IF NOT EXISTS FOR (s:Session) REQUIRE s.id IS UNIQUE",
        "CREATE CONSTRAINT log_id_unique IF NOT EXISTS FOR (l:Log) REQUIRE l.id IS UNIQUE",
        "CREATE CONSTRAINT tool_name_unique IF NOT EXISTS FOR (t:Tool) REQUIRE t.name IS UNIQUE",
        "CREATE CONSTRAINT agent_name_unique IF NOT EXISTS FOR (a:Agent) REQUIRE a.name IS UNIQUE",
        "CREATE CONSTRAINT attack_hash_unique IF NOT EXISTS FOR (a:Attack) REQUIRE a.pattern_hash IS UNIQUE",
        "CREATE INDEX log_anomaly_class IF NOT EXISTS FOR (l:Log) ON (l.anomaly_class)",
        "CREATE INDEX log_timestamp IF NOT EXISTS FOR (l:Log) ON (l.timestamp)",
        "CREATE INDEX session_protocol IF NOT EXISTS FOR (s:Session) ON (s.protocol)",
    ]

    async with get_graph_session() as session:
        if session is None:
            return False

        for constraint in constraints:
            try:
                await session.run(constraint)
            except Exception as exc:
                logger.warning("Constraint creation warning (may already exist): %s", exc)

        logger.info("Neo4j constraints and indexes initialized")
        return True


async def close_graph_driver() -> None:
    """Close the Neo4j driver on app shutdown."""
    global _driver
    if _driver is not None:
        await _driver.close()
        _driver = None
        logger.info("Neo4j driver closed")