"""
ContextWatch - Streamlit Demo Application.

Pages:
	1. Classify - single log classification with real-time results
	2. Batch Analysis - upload JSONL, track job progress, view results table
	3. Dashboard - system statistics and analytics
"""

from __future__ import annotations

import streamlit as st

from streamlit_app.components.api_client import api

__all__ = []


st.set_page_config(
	page_title="ContextWatch",
	page_icon="🔍",
	layout="wide",
	initial_sidebar_state="expanded",
)


def _status_markdown(label: str, color: str) -> str:
	return (
		f'<span style="display:inline-flex;align-items:center;gap:8px;">'
		f'<span style="width:10px;height:10px;border-radius:50%;background:{color};display:inline-block;"></span>'
		f"{label}</span>"
	)


with st.sidebar:
	st.title("🔍 ContextWatch")
	st.caption("MCP / A2A Log Anomaly Detection")
	st.divider()

	health_data, health_error = api.health()
	if health_error:
		st.warning(health_error)
	else:
		model_ready = bool(health_data.get("model_loaded"))
		db_ready = bool(health_data.get("db_connected"))
		if model_ready and db_ready:
			st.markdown(_status_markdown("API healthy", "#22c55e"), unsafe_allow_html=True)
			st.caption("Model loaded and database connected")
		elif db_ready:
			st.markdown(_status_markdown("API degraded", "#f59e0b"), unsafe_allow_html=True)
			st.caption("Database is reachable, but the model is not ready")
		else:
			st.markdown(_status_markdown("API unavailable", "#ef4444"), unsafe_allow_html=True)
			st.caption("Backend connection failed")

	st.divider()
	st.caption("Final Year Project - BSc CSIT")
	st.caption("Tribhuvan University")