"""Analytics dashboard page."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import streamlit as st

import numpy as np
import plotly.graph_objects as go

from streamlit_app.components.api_client import api
from streamlit_app.components.charts import (
	CLASS_COLORS,
	class_badge_html,
	class_distribution_donut,
	source_breakdown_bar,
)
from streamlit_app.components.log_card import render_log_card


@st.cache_data(ttl=30)
def _cached_logs_for_scatter(limit: int = 200) -> tuple[dict[str, Any] | None, str | None]:
	return api.list_logs(limit=limit, offset=0)


def _embedding_scatter(items: list[dict[str, Any]]):
	"""PCA-project stored 128-d embeddings to 2-D, colored by anomaly class."""
	from sklearn.decomposition import PCA

	vecs, labels = [], []
	for it in items:
		emb = it.get("embedding")
		if isinstance(emb, list) and any(abs(float(x)) > 1e-9 for x in emb):
			vecs.append(emb)
			labels.append(it.get("anomaly_class") or "UNKNOWN")
	if len(vecs) < 3:
		st.info("Need at least 3 logs with real embeddings to plot the embedding space. "
				"Classify a few more logs.")
		return
	coords = PCA(n_components=2, random_state=42).fit_transform(np.asarray(vecs, dtype=float))
	fig = go.Figure()
	for cls in sorted(set(labels)):
		idx = [i for i, lab in enumerate(labels) if lab == cls]
		fig.add_scatter(
			x=coords[idx, 0], y=coords[idx, 1], mode="markers", name=cls,
			marker=dict(size=9, color=CLASS_COLORS.get(cls, "#6b7280"),
						line=dict(width=0.5, color="#1f2937")),
		)
	fig.update_layout(height=420, margin=dict(t=10, b=10),
					  xaxis_title="PC1", yaxis_title="PC2",
					  legend=dict(orientation="h"), paper_bgcolor="rgba(0,0,0,0)")
	st.plotly_chart(fig, use_container_width=True)
	st.caption(f"{len(vecs)} logs · PCA(2) of the LogBERT encoder embeddings · "
			   "clusters by class show the embedding space is semantically organised.")

__all__ = []


@st.cache_data(ttl=30)
def _cached_stats() -> tuple[dict[str, Any] | None, str | None]:
	return api.get_stats_overview()


@st.cache_data(ttl=30)
def _cached_recent_logs(limit: int = 20) -> tuple[dict[str, Any] | None, str | None]:
	return api.list_logs(limit=limit, offset=0)


def _aggregate_source_breakdown(items: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
	"""Build MCP vs A2A counts per anomaly class from log rows."""
	aggregated: dict[str, dict[str, int]] = defaultdict(lambda: {"MCP": 0, "A2A": 0})
	for item in items:
		class_name = item.get("anomaly_class") or "UNKNOWN"
		source = item.get("source_system") or item.get("source") or "UNKNOWN"
		if source not in {"MCP", "A2A"}:
			continue
		aggregated[class_name][source] = aggregated[class_name].get(source, 0) + 1
	return dict(aggregated)


def _recent_logs_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
	"""Prepare display rows for the recent logs table."""
	return [
		{
			"created_at": item.get("created_at") or "",
			"source": item.get("source_system") or item.get("source") or "",
			"anomaly_class": class_badge_html(item.get("anomaly_class") or "UNKNOWN"),
			"confidence": f"{float(item.get('confidence') or 0.0):.1%}",
			"session_id": item.get("session_id") or "",
		}
		for item in items
	]


st.title("Analytics Dashboard")
st.caption("System-wide statistics, recent activity, and semantic similarity search.")

if st.checkbox("Auto-refresh (30s)"):
	time.sleep(30)
	st.rerun()

stats_data, stats_error = _cached_stats()
recent_data, recent_error = _cached_recent_logs(20)

if stats_error:
	st.error(stats_error)
else:
	stats = stats_data or {}
	total_logs = int(stats.get("total_logs") or 0)
	class_distribution = stats.get("class_distribution") or {}
	avg_confidence = float(stats.get("average_confidence") or 0.0)
	normal_logs = int(class_distribution.get("NORMAL") or 0)
	anomaly_rate = ((total_logs - normal_logs) / total_logs * 100.0) if total_logs else 0.0
	most_common_class = "N/A"
	if class_distribution:
		most_common_class = max(class_distribution.items(), key=lambda item: item[1])[0]

	if total_logs == 0:
		st.info("No data yet — classify some logs first.")
	else:
		kpis = st.columns(4)
		kpis[0].metric("Total Logs", total_logs)
		kpis[1].metric("Anomaly Rate", f"{anomaly_rate:.1f}%")
		kpis[2].metric("Most Common Anomaly", most_common_class)
		kpis[3].metric("Avg Confidence", f"{avg_confidence:.1%}")

		chart_left, chart_right = st.columns(2, gap="large")
		with chart_left:
			st.plotly_chart(class_distribution_donut(class_distribution), use_container_width=True)
		with chart_right:
			recent_items = recent_data.get("items", []) if isinstance(recent_data, dict) else []
			st.plotly_chart(
				source_breakdown_bar(_aggregate_source_breakdown(recent_items)),
				use_container_width=True,
			)

		st.divider()
		st.subheader("Embedding Space")
		st.caption("Each point is a classified log projected from the 128-d encoder embedding.")
		scatter_data, scatter_error = _cached_logs_for_scatter(200)
		if scatter_error:
			st.error(scatter_error)
		else:
			_embedding_scatter(scatter_data.get("items", []) if isinstance(scatter_data, dict) else [])

		st.divider()
		st.subheader("Recent Logs")
		if recent_error:
			st.error(recent_error)
		else:
			recent_items = recent_data.get("items", []) if isinstance(recent_data, dict) else []
			if not recent_items:
				st.info("No recent logs yet.")
			else:
				table_rows = _recent_logs_rows(recent_items)
				selection = st.dataframe(
					table_rows,
					use_container_width=True,
					hide_index=True,
					on_select="rerun",
					selection_mode="single-row",
				)
				selected_rows = getattr(getattr(selection, "selection", None), "rows", []) or []
				if selected_rows:
					selected_index = selected_rows[0]
					selected_log = recent_items[selected_index]
					render_log_card(selected_log, heading="Recent log details")
					with st.expander("Normalized text", expanded=False):
						st.code(selected_log.get("normalized_text", ""), language="text")

		st.divider()
		st.subheader("Similar Logs Explorer")
		log_id = st.text_input("Log ID (UUID)", placeholder="Paste a log ID from the table above")
		if st.button("Find Similar", use_container_width=True):
			if not log_id.strip():
				st.error("Enter a log ID first.")
			else:
				with st.spinner("Searching for similar logs..."):
					data, error = api.get_similar_logs(log_id.strip())
				if error:
					st.error(error)
				else:
					similar_logs = data.get("similar_logs", []) if isinstance(data, dict) else []
					if not similar_logs:
						st.info("No similar logs found.")
					else:
						for log in similar_logs:
							with st.expander(
								f"{log.get('anomaly_class', 'UNKNOWN')} · {float(log.get('confidence', 0.0)):.1%} · {log.get('session_id', '-')}",
								expanded=False,
							):
								st.markdown(
									class_badge_html(log.get("anomaly_class") or "UNKNOWN"),
									unsafe_allow_html=True,
								)
								st.write(f"Source: {log.get('source_system', '-')}")
								st.code(log.get("normalized_text", ""), language="text")