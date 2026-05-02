"""
Reusable Plotly chart components for ContextWatch dashboard.

All charts use the standard CLASS_COLORS palette.
"""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go

CLASS_COLORS = {
	"NORMAL": "#22c55e",
	"TOOL_HALLUCINATION": "#ef4444",
	"CONTEXT_POISONING": "#f97316",
	"DELEGATION_CHAIN_FAILURE": "#8b5cf6",
	"REGISTRY_OVERFLOW": "#06b6d4",
}

__all__ = [
	"CLASS_COLORS",
	"class_badge_html",
	"class_distribution_donut",
	"confidence_histogram",
	"source_breakdown_bar",
]


def _figure_layout(fig: go.Figure, title: str) -> go.Figure:
	fig.update_layout(
		title=title,
		margin=dict(l=10, r=10, t=48, b=10),
		paper_bgcolor="rgba(0,0,0,0)",
		plot_bgcolor="rgba(0,0,0,0)",
		font=dict(size=13),
	)
	return fig


def class_distribution_donut(class_counts: dict[str, int]) -> go.Figure:
	"""Donut chart of log counts per anomaly class."""
	labels = list(CLASS_COLORS.keys())
	values = [int(class_counts.get(label, 0)) for label in labels]
	fig = go.Figure(
		data=[
			go.Pie(
				labels=labels,
				values=values,
				hole=0.58,
				marker=dict(colors=[CLASS_COLORS[label] for label in labels]),
				textinfo="label+percent",
				insidetextorientation="radial",
			)
		]
	)
	fig.update_traces(textfont_size=12)
	return _figure_layout(fig, "Class Distribution")


def source_breakdown_bar(data: dict[str, dict[str, int]]) -> go.Figure:
	"""Grouped bar chart: MCP vs A2A per anomaly class."""
	labels = list(CLASS_COLORS.keys())
	sources = ["MCP", "A2A"]
	fig = go.Figure()
	for source in sources:
		fig.add_trace(
			go.Bar(
				x=labels,
				y=[int(data.get(label, {}).get(source, 0)) for label in labels],
				name=source,
			)
		)
	fig.update_layout(barmode="group")
	return _figure_layout(fig, "MCP vs A2A by Class")


def confidence_histogram(confidences: list[float]) -> go.Figure:
	"""Histogram of confidence scores across all classified logs."""
	fig = px.histogram(x=confidences, nbins=12, labels={"x": "Confidence"})
	fig.update_traces(marker_color="#3b82f6")
	return _figure_layout(fig, "Confidence Distribution")


def class_badge_html(class_name: str) -> str:
	"""Return HTML string for a colored class badge."""
	color = CLASS_COLORS.get(class_name, "#6b7280")
	return (
		f'<span style="background:{color};color:white;padding:2px 8px;'
		'border-radius:12px;font-size:12px;font-weight:bold">'
		f"{class_name}</span>"
	)