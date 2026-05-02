"""Log result card component used across the Streamlit app."""

from __future__ import annotations

from typing import Any

import streamlit as st

from streamlit_app.components.charts import class_badge_html

__all__ = ["render_log_card"]


def render_log_card(log: dict[str, Any], heading: str | None = None) -> None:
	"""Render a compact styled card for a classified log."""
	title = heading or "Log Result"
	confidence = float(log.get("confidence") or 0.0)
	normalized_text = log.get("normalized_text") or ""
	session_id = log.get("session_id") or "-"
	source = log.get("source_system") or log.get("source") or "-"
	anomaly_class = log.get("anomaly_class") or "UNKNOWN"
	log_id = log.get("id") or log.get("log_id") or "-"
	created_at = log.get("created_at") or log.get("timestamp") or "-"

	st.markdown(
		f"""
		<div style="border:1px solid rgba(148,163,184,0.25);border-radius:16px;padding:18px;background:linear-gradient(180deg, rgba(15,23,42,0.03), rgba(15,23,42,0.01));">
			<div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-start;">
				<div>
					<div style="font-size:14px;font-weight:700;letter-spacing:0.04em;text-transform:uppercase;color:#64748b;">{title}</div>
					<div style="margin-top:6px;">{class_badge_html(anomaly_class)}</div>
				</div>
				<div style="text-align:right;color:#475569;font-size:13px;">
					<div><strong>{confidence:.1%}</strong> confidence</div>
					<div>{source} · {session_id}</div>
				</div>
			</div>
			<div style="margin-top:14px;color:#0f172a;font-size:14px;line-height:1.55;white-space:pre-wrap;word-break:break-word;">{normalized_text}</div>
			<div style="margin-top:14px;color:#64748b;font-size:12px;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;">
				<span>ID: {log_id}</span>
				<span>{created_at}</span>
			</div>
		</div>
		""",
		unsafe_allow_html=True,
	)