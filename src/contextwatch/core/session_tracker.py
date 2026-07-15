"""
SessionTracker: lightweight in-memory session state tracker.

Tracks registered tools per MCP session (from tools/list responses) and
provides a check to flag unregistered tool calls as TOOL_HALLUCINATION.

This is a demo, in-memory implementation suitable for evaluation and tests.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Optional

logger = logging.getLogger(__name__)

__all__ = ["SessionTracker"]


class SessionTracker:
    """Bounded in-memory registry for a single-process demo."""

    def __init__(self, max_sessions: int = 10_000) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        self.max_sessions = max_sessions
        self._registered_tools: OrderedDict[str, set[str]] = OrderedDict()

    def _touch(self, session_id: str) -> None:
        self._registered_tools.move_to_end(session_id)
        while len(self._registered_tools) > self.max_sessions:
            self._registered_tools.popitem(last=False)

    def process_tools_list_response(self, raw_log: dict, session_id: str) -> None:
        result = raw_log.get("result", {})
        tools = result.get("tools", [])
        if not tools:
            return
        tool_names = {tool["name"].lower() for tool in tools if isinstance(tool, dict) and "name" in tool}
        if tool_names:
            self._registered_tools.setdefault(session_id, set()).update(tool_names)
            self._touch(session_id)

    def check_tool_call(self, tool_name: str, session_id: str) -> Optional[str]:
        if session_id not in self._registered_tools:
            return None
        registered = self._registered_tools[session_id]
        self._touch(session_id)
        if tool_name.lower() not in registered:
            logger.info("Session %s: tool '%s' is not registered", session_id, tool_name)
            return "TOOL_HALLUCINATION"
        return None

    def has_session_data(self, session_id: str) -> bool:
        return session_id in self._registered_tools

    def get_registered_tools(self, session_id: str) -> set[str]:
        return self._registered_tools.get(session_id, set()).copy()

    def clear_session(self, session_id: str) -> None:
        self._registered_tools.pop(session_id, None)

    def stats(self) -> dict:
        return {
            "sessions_tracked": len(self._registered_tools),
            "total_tools_registered": sum(len(tools) for tools in self._registered_tools.values()),
        }
