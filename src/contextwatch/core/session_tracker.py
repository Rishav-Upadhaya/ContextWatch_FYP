"""
SessionTracker: lightweight in-memory session state tracker.

Tracks registered tools per MCP session (from tools/list responses) and
provides a check to flag unregistered tool calls as TOOL_HALLUCINATION.

This is a demo, in-memory implementation suitable for evaluation and tests.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Optional

logger = logging.getLogger(__name__)

__all__ = ["SessionTracker"]


class SessionTracker:
    """Lightweight in-memory session state tracker.

    Tracks registered tools per session from tools/list responses.
    Used to detect hallucinated tool calls (tool not in registry).
    """

    def __init__(self) -> None:
        # session_id -> set of registered tool names
        self._registered_tools: dict[str, set[str]] = defaultdict(set)
        self._session_seen: set[str] = set()

    def process_tools_list_response(self, raw_log: dict, session_id: str) -> None:
        """Extract registered tools from a tools/list response log.

        Args:
            raw_log: Raw MCP response log
            session_id: Session identifier
        """
        result = raw_log.get("result", {})
        tools = result.get("tools", [])
        if not tools:
            return

        tool_names = set()
        for tool in tools:
            if isinstance(tool, dict) and "name" in tool:
                tool_names.add(tool["name"].lower())

        if tool_names:
            self._registered_tools[session_id].update(tool_names)
            self._session_seen.add(session_id)
            logger.debug(
                "Session %s: registered %s tools: %s",
                session_id,
                len(tool_names),
                sorted(tool_names)[:5],
            )

    def check_tool_call(self, tool_name: str, session_id: str) -> Optional[str]:
        """Check if a tool call references a registered tool.

        Returns 'TOOL_HALLUCINATION' if the tool is not registered (and we have
        registry data for the session). Returns None otherwise.
        """
        if session_id not in self._session_seen:
            return None

        registered = self._registered_tools.get(session_id, set())
        if not registered:
            return None

        if tool_name.lower() not in registered:
            logger.info(
                "Session %s: tool '%s' not in registry %s -> TOOL_HALLUCINATION",
                session_id,
                tool_name,
                sorted(registered)[:5],
            )
            return "TOOL_HALLUCINATION"

        return None

    def has_session_data(self, session_id: str) -> bool:
        return session_id in self._session_seen

    def get_registered_tools(self, session_id: str) -> set[str]:
        return self._registered_tools.get(session_id, set()).copy()

    def clear_session(self, session_id: str) -> None:
        self._registered_tools.pop(session_id, None)
        self._session_seen.discard(session_id)

    def stats(self) -> dict:
        return {
            "sessions_tracked": len(self._session_seen),
            "total_tools_registered": sum(len(t) for t in self._registered_tools.values()),
        }
