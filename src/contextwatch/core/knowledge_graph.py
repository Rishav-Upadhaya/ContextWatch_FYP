"""
KnowledgeGraphBuilder writes classified logs to Neo4j as a property graph.

Called after a log is classified and stored in PostgreSQL.
Operations are async and non-blocking.
Never raises exceptions that would interrupt classification.
"""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime
from typing import Optional

from contextwatch.db.graph import get_graph_session

logger = logging.getLogger(__name__)

__all__ = ["KnowledgeGraphBuilder"]


def _hash_pattern(pattern: str) -> str:
    """Create a short hash for deduplicating attack patterns."""
    return hashlib.md5(pattern.lower().encode()).hexdigest()[:12]


def _extract_attack_type(normalized_text: str) -> Optional[str]:
    """Extract attack type from normalized text if present."""
    for attack in ["prompt_injection", "sql_injection", "path_traversal", "encoded_payload"]:
        if f"attack={attack}" in normalized_text:
            return attack

    if any(pattern in normalized_text for pattern in ["ignore previous", "bypass safety", "<|endoftext|>"]):
        return "prompt_injection"
    if any(pattern in normalized_text for pattern in ["' or", "union select", "drop table", "xp_cmdshell"]):
        return "sql_injection"
    if any(pattern in normalized_text for pattern in ["../..", "%2e%2e", "etc/passwd"]):
        return "path_traversal"
    return None


def _extract_tool_name(normalized_text: str) -> Optional[str]:
    """Extract tool name from normalized text."""
    match = re.search(r"tool=(\S+)", normalized_text)
    return match.group(1) if match else None


def _extract_agents(normalized_text: str) -> tuple[Optional[str], Optional[str]]:
    """Extract from_agent and to_agent from normalized text."""
    from_match = re.search(r"from=(\S+)", normalized_text)
    to_match = re.search(r"to=(\S+)", normalized_text)
    return (
        from_match.group(1) if from_match else None,
        to_match.group(1) if to_match else None,
    )


class KnowledgeGraphBuilder:
    """Build the Neo4j knowledge graph from classified logs."""

    async def add_log(
        self,
        pg_log_id: str,
        session_id: str,
        anomaly_class: str,
        confidence: float,
        normalized_text: str,
        source_system: str,
        timestamp: Optional[datetime] = None,
        previous_log_id: Optional[str] = None,
    ) -> bool:
        """Write a classified log to the knowledge graph."""
        try:
            async with get_graph_session() as session:
                if session is None:
                    return False

                ts_value = timestamp.isoformat() if timestamp else datetime.utcnow().isoformat()

                await session.run(
                    """
                    MERGE (s:Session {id: $session_id})
                    ON CREATE SET s.protocol = $protocol,
                                  s.source_system = $source_system,
                                  s.first_seen = $ts
                    ON MATCH SET  s.last_seen = $ts
                    """,
                    session_id=session_id,
                    protocol=source_system,
                    source_system=source_system,
                    ts=ts_value,
                )

                await session.run(
                    """
                    MERGE (l:Log {id: $log_id})
                    SET l.anomaly_class = $anomaly_class,
                        l.confidence = $confidence,
                        l.normalized_text = $normalized_text,
                        l.source_system = $source_system,
                        l.timestamp = $ts
                    """,
                    log_id=pg_log_id,
                    anomaly_class=anomaly_class,
                    confidence=confidence,
                    normalized_text=normalized_text[:300],
                    source_system=source_system,
                    ts=ts_value,
                )

                await session.run(
                    """
                    MATCH (s:Session {id: $session_id})
                    MATCH (l:Log {id: $log_id})
                    MERGE (s)-[:CONTAINS]->(l)
                    """,
                    session_id=session_id,
                    log_id=pg_log_id,
                )

                if previous_log_id:
                    await session.run(
                        """
                        MATCH (prev:Log {id: $prev_id})
                        MATCH (curr:Log {id: $curr_id})
                        MERGE (prev)-[:PRECEDES]->(curr)
                        """,
                        prev_id=previous_log_id,
                        curr_id=pg_log_id,
                    )

                if source_system == "MCP":
                    await self._add_mcp_entities(session, pg_log_id, anomaly_class, normalized_text)
                else:
                    await self._add_a2a_entities(session, pg_log_id, anomaly_class, normalized_text)

                return True
        except Exception as exc:
            logger.warning("KG write failed for log %s: %s", pg_log_id, exc)
            return False

    async def _add_mcp_entities(self, session, log_id: str, anomaly_class: str, text: str) -> None:
        """Add tool nodes and relationships for MCP logs."""
        tool_name = _extract_tool_name(text)

        if tool_name:
            await session.run(
                """
                MERGE (t:Tool {name: $tool_name})
                WITH t
                MATCH (l:Log {id: $log_id})
                MERGE (l)-[:CALLS_TOOL]->(t)
                """,
                tool_name=tool_name,
                log_id=log_id,
            )

        if anomaly_class == "CONTEXT_POISONING":
            attack_type = _extract_attack_type(text)
            if attack_type:
                pattern_hash = _hash_pattern(f"{tool_name or 'unknown'}:{attack_type}")
                await session.run(
                    """
                    MERGE (a:Attack {pattern_hash: $hash})
                    ON CREATE SET a.type = $attack_type, a.first_seen = timestamp()
                    ON MATCH SET  a.occurrence_count = coalesce(a.occurrence_count, 0) + 1
                    WITH a
                    MATCH (l:Log {id: $log_id})
                    MERGE (l)-[:HAS_ATTACK {attack_type: $attack_type}]->(a)
                    """,
                    hash=pattern_hash,
                    attack_type=attack_type,
                    log_id=log_id,
                )

    async def _add_a2a_entities(self, session, log_id: str, anomaly_class: str, text: str) -> None:
        """Add agent nodes and relationships for A2A logs."""
        from_agent, to_agent = _extract_agents(text)

        if from_agent and from_agent != "unknown":
            await session.run(
                """
                MERGE (a:Agent {name: $name})
                WITH a
                MATCH (l:Log {id: $log_id})
                MERGE (l)-[:DELEGATES_FROM]->(a)
                """,
                name=from_agent,
                log_id=log_id,
            )

        if to_agent and to_agent != "unknown":
            await session.run(
                """
                MERGE (a:Agent {name: $name})
                WITH a
                MATCH (l:Log {id: $log_id})
                MERGE (l)-[:DELEGATES_TO]->(a)
                """,
                name=to_agent,
                log_id=log_id,
            )

    async def get_session_previous_log(self, session_id: str) -> Optional[str]:
        """Return the most recent log_id for a session."""
        try:
            async with get_graph_session() as neo_session:
                if neo_session is None:
                    return None
                result = await neo_session.run(
                    """
                    MATCH (s:Session {id: $session_id})-[:CONTAINS]->(l:Log)
                    RETURN l.id AS log_id
                    ORDER BY l.timestamp DESC
                    LIMIT 1
                    """,
                    session_id=session_id,
                )
                record = await result.single()
                return record["log_id"] if record else None
        except Exception:
            return None