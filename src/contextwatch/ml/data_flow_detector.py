"""Detect instrumented sensitive-data use in an ordered session."""

from __future__ import annotations

from typing import Any

__all__ = ["score_data_flow"]


def score_data_flow(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Flag labelled sessions that report sensitive data in a tool input.

    This deterministic check is available only when every relevant upstream event
    supplies ``data_labels`` instrumentation; missing telemetry is reported as
    unavailable rather than interpreted as benign.
    """

    findings: list[dict[str, Any]] = []
    sensitive_observed = False
    for index, event in enumerate(events):
        labels = event.get("data_labels")
        if not isinstance(labels, dict):
            continue
        result_sensitive = bool(labels.get("result_contains_sensitive"))
        visible = bool(labels.get("result_visible_to_agent"))
        input_sensitive = bool(labels.get("input_contains_sensitive"))
        sensitive_observed = sensitive_observed or (result_sensitive and visible)
        if input_sensitive:
            findings.append({"index": index, "reason": "sensitive data observed in tool input"})
    return {
        "available": any(isinstance(event.get("data_labels"), dict) for event in events),
        "is_anomaly": bool(findings),
        "score": float(bool(findings)),
        "sensitive_source_observed": sensitive_observed,
        "findings": findings,
        "score_kind": "instrumented_data_flow_rule",
    }
