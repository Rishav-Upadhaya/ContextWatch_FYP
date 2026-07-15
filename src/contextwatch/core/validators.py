"""ProtocolValidators: the deterministic per-line detection layer.

Phase 1 proved that per-line MCP/A2A anomalies are a *rules* problem — each class
is a real, deterministic protocol signal (JSON-RPC error codes, traversal/SQL/
prompt payloads, capacity/rate/hop errors). The honest response is to let
**validators own that layer** and report their precision/recall as-is, rather than
pretending a deep classifier is doing the work.

This module consolidates the two previously-separate deterministic detectors —
:class:`~contextwatch.core.rule_engine.RuleEngine` (stateless signatures) and
:class:`~contextwatch.core.session_tracker.SessionTracker` (stateful per-session
tool registry) — behind one interface with first-class provenance. Every decision
records *which* validator fired and *why*, so the UI/DB can show it and a viva can
defend it.

Design contract (unchanged from the rule engine): HIGH precision, accept lower
recall. A validator only fires when it is confident; everything else falls through
to the learned detectors (sequence anomaly + content poisoning).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from contextwatch.core.rule_engine import RuleEngine
from contextwatch.core.session_tracker import SessionTracker

logger = logging.getLogger(__name__)

__all__ = ["ValidatorMatch", "ProtocolValidators"]


class ValidatorMatch:
    """A deterministic detection with provenance."""

    __slots__ = ["anomaly_class", "confidence", "validator", "detail"]

    def __init__(self, anomaly_class: str, confidence: float, validator: str, detail: str = "") -> None:
        self.anomaly_class = anomaly_class
        self.confidence = confidence
        self.validator = validator  # e.g. "rule:path_traversal", "session:unregistered_tool"
        self.detail = detail

    def to_dict(self) -> dict[str, Any]:
        return {
            "anomaly_class": self.anomaly_class,
            "confidence": self.confidence,
            "classified_by": self.validator.split(":", 1)[0],  # "rule" | "session"
            "validator": self.validator,
            "detail": self.detail,
        }

    def __repr__(self) -> str:
        return f"ValidatorMatch({self.anomaly_class}, {self.validator}, conf={self.confidence})"


class ProtocolValidators:
    """Deterministic per-line detector = session context + signature rules.

    Stateful: call :meth:`validate` (or :meth:`observe`) on a session's events in
    order so the tool registry is populated before tool calls are checked. Use
    :meth:`reset` between independent evaluation runs.
    """

    def __init__(self, max_sessions: int = 10_000) -> None:
        self.rules = RuleEngine()
        self.max_sessions = max_sessions
        self.sessions = SessionTracker(max_sessions=max_sessions)

    def observe(self, raw_log: dict[str, Any], session_id: str | None) -> None:
        """Update stateful context from a log (tools/list responses register tools)."""
        result = raw_log.get("result")
        if session_id and isinstance(result, dict) and "tools" in result:
            self.sessions.process_tools_list_response(raw_log, session_id)

    def validate(
        self, raw_log: dict[str, Any], normalized_text: str, session_id: str | None
    ) -> Optional[ValidatorMatch]:
        """Return a high-confidence deterministic match, or None to defer to ML."""
        # Stateful first: learn this session's registry, then check tool calls.
        self.observe(raw_log, session_id)

        method = raw_log.get("method", "")
        params = raw_log.get("params", {}) if isinstance(raw_log.get("params"), dict) else {}
        tool = params.get("name", "") if isinstance(params, dict) else ""
        if session_id and method in ("tools/call", "tools/list") and tool:
            if self.sessions.check_tool_call(tool, session_id) == "TOOL_HALLUCINATION":
                return ValidatorMatch("TOOL_HALLUCINATION", 0.92, "session:unregistered_tool", tool)

        # Stateless signature rules.
        match = self.rules.classify(raw_log, normalized_text)
        if match:
            return ValidatorMatch(
                match.anomaly_class, match.confidence, f"rule:{match.rule_name}", match.matched_pattern
            )
        return None

    def reset(self) -> None:
        """Clear all per-session state (use between evaluation passes)."""
        self.sessions = SessionTracker(max_sessions=self.max_sessions)

    def stats(self) -> dict[str, Any]:
        return self.sessions.stats()
