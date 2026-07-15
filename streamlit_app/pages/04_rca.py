"""
Page 4: Root Cause Analysis Explorer

User enters a log UUID → system runs RCA → displays:
  - pyvis interactive graph (drag, zoom, click nodes)
  - findings panel (human-readable root causes)
  - metadata panel (anomaly class, confidence, session)
"""

import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from streamlit_app.components.api_client import api

st.set_page_config(page_title="RCA Explorer — ContextWatch", layout="wide")

# ─── Page header ──────────────────────────────────────────────────────────────
st.title("🔍 Root Cause Analysis")
st.caption(
    "Enter a log ID to trace its anomaly back to its root cause. "
    "The knowledge graph shows relationships between logs, tools, agents, and attack patterns."
)

# ─── How to get a log ID ──────────────────────────────────────────────────────
with st.expander("ℹ️ How to get a log ID", expanded=False):
    st.markdown("""
    1. Go to **Classify** page → classify a log → copy the `id` from the result card
    2. Go to **Dashboard** page → click any log in the Recent Logs table → copy its `id`
    3. Use the **API**: `GET /api/v1/logs?limit=5` → pick any `id` from the response
    """)

st.divider()

# ─── Input ────────────────────────────────────────────────────────────────────
col_input, col_btn = st.columns([4, 1])
with col_input:
    log_id = st.text_input(
        "Log UUID",
        placeholder="e.g. 3f8a1c2d-4b5e-6f7a-8b9c-0d1e2f3a4b5c",
        help="The UUID of a classified log from PostgreSQL",
    )
with col_btn:
    st.write("")
    st.write("")
    run_rca = st.button("🔎 Run RCA", type="primary", use_container_width=True)

# ─── Example log IDs from recent logs ─────────────────────────────────────────
recent_data, err = api.list_logs(limit=5)
if recent_data and recent_data.get('items'):
    st.caption("Recent logs you can analyse:")
    cols = st.columns(min(5, len(recent_data['items'])))
    for i, item in enumerate(recent_data['items'][:5]):
        with cols[i]:
            cls = item.get('anomaly_class', 'NORMAL')
            cls_colors = {
                'NORMAL':                   '🟢',
                'TOOL_HALLUCINATION':       '🔴',
                'CONTEXT_POISONING':        '🟠',
                'DELEGATION_CHAIN_FAILURE': '🟣',
                'REGISTRY_OVERFLOW':        '🔵',
            }
            icon = cls_colors.get(cls, '⚪')
            short_id = item['id'][:8] + '...'
            if st.button(f"{icon} {short_id}", key=f"quick_{i}", use_container_width=True):
                log_id = item['id']
                run_rca = True


def _render_pyvis_graph(nodes: list, edges: list, anomaly_class: str) -> str:
        """
        Build a pyvis network and return the HTML string.
        Dark theme matching ContextWatch's UI.
        """
        net = Network(
                height="480px",
                width="100%",
                bgcolor="#0f172a",
                font_color="#e2e8f0",
                directed=True,
        )

        # Physics config for readable layout
        net.set_options("""
        {
            "physics": {
                "enabled": true,
                "barnesHut": {
                    "gravitationalConstant": -4000,
                    "centralGravity": 0.3,
                    "springLength": 120,
                    "springConstant": 0.04
                },
                "stabilization": {"iterations": 100}
            },
            "interaction": {
                "hover": true,
                "tooltipDelay": 100,
                "zoomView": true,
                "dragView": true
            },
            "edges": {
                "smooth": {"type": "curvedCW", "roundness": 0.2}
            }
        }
        """)

        # Add nodes
        for node in nodes:
                net.add_node(
                        node['id'],
                        label=node.get('label', str(node['id'])[:12]),
                        title=node.get('title', ''),
                        color=node.get('color', '#94a3b8'),
                        size=node.get('size', 18),
                        shape=node.get('shape', 'dot'),
                        borderWidth=node.get('borderWidth', 1),
                        font=node.get('font', {'color': 'white', 'size': 10}),
                )

        # Add edges
        for edge in edges:
                net.add_edge(
                        edge['from'],
                        edge['to'],
                        label=edge.get('label', ''),
                        color=edge.get('color', {'color': '#475569'}),
                        arrows=edge.get('arrows', 'to'),
                        font=edge.get('font', {'size': 8, 'color': '#94a3b8'}),
                )

        # Generate HTML
        path = "/tmp/rca_graph.html"
        net.save_graph(path)
        with open(path, "r", encoding="utf-8") as f:
                return f.read()

# ─── RCA execution ───────────────────────────────────────────────────────────
if run_rca and log_id:
    log_id = log_id.strip()
    
    with st.spinner("Running root cause analysis..."):
        rca_data, err = api.get_rca(log_id)
    
    if err:
        st.error(f"RCA failed: {err}")
        if "not found in knowledge graph" in (err or '').lower():
            st.info(
                "💡 The log exists in the database but hasn't been written to the "
                "knowledge graph yet. Wait 2–3 seconds after classifying and try again."
            )
        st.stop()
    
    if not rca_data:
        st.warning("No RCA data returned.")
        st.stop()
    
    # ─── Neo4j unavailable warning ────────────────────────────────────────────
    if not rca_data.get('neo4j_available', True):
        st.error(
            "⚠️ Neo4j is not running. "
            "Start the full stack with `docker compose up -d` and try again."
        )
        st.stop()
    
    anomaly_class = rca_data.get('anomaly_class', 'UNKNOWN')
    findings      = rca_data.get('findings', [])
    graph         = rca_data.get('graph', {'nodes': [], 'edges': []})
    p_at_3        = rca_data.get('precision_at_3', 0.0)
    
    CLASS_COLORS = {
        'NORMAL':                   '#22c55e',
        'TOOL_HALLUCINATION':       '#ef4444',
        'CONTEXT_POISONING':        '#f97316',
        'DELEGATION_CHAIN_FAILURE': '#8b5cf6',
        'REGISTRY_OVERFLOW':        '#06b6d4',
    }
    badge_color = CLASS_COLORS.get(anomaly_class, '#94a3b8')
    
    # ─── Header metrics ───────────────────────────────────────────────────────
    m1, m2, m3 = st.columns(3)
    m1.markdown(
        f'<div style="background:{badge_color};padding:12px;border-radius:8px;text-align:center;">'
        f'<b style="color:white;font-size:14px">{anomaly_class}</b></div>',
        unsafe_allow_html=True
    )
    m2.metric("Root Causes Found", len(findings))
    m3.metric("RCA Precision@3", f"{p_at_3:.0%}")
    
    st.divider()
    
    # ─── Two-column layout ───────────────────────────────────────────────────
    left_col, right_col = st.columns([3, 2])
    
    with left_col:
        st.subheader("Knowledge Graph")
        nodes = graph.get('nodes', [])
        edges = graph.get('edges', [])
        
        if not nodes:
            st.info("No graph data available for this log yet.")
        else:
            html = _render_pyvis_graph(nodes, edges, anomaly_class)
            components.html(html, height=500, scrolling=False)
            st.caption(
                "🟢 = NORMAL  🔴 = TOOL_HALLUCINATION  🟠 = CONTEXT_POISONING  "
                "🟣 = DELEGATION  🔵 = REGISTRY  🟡 = Tool  🟩 = Agent  ⭐ = Attack"
            )
    
    with right_col:
        st.subheader("Root Cause Findings")
        
        if not findings:
            st.info("No findings available.")
        else:
            for i, finding in enumerate(findings, 1):
                icon = "🔴" if i == 1 else ("🟡" if i == 2 else "🔵")
                st.markdown(
                    f'<div style="background:#1e293b;border-left:3px solid {badge_color};'
                    f'padding:10px 14px;border-radius:4px;margin-bottom:8px;'>
                    f'<span style="color:{badge_color};font-weight:bold">{icon} Finding {i}</span><br>'
                    f'<span style="color:#e2e8f0;font-size:14px">{finding}</span></div>',
                    unsafe_allow_html=True
                )
        
        st.divider()
        st.subheader("Log Details")
        st.code(log_id, language=None)
        st.caption(f"Graph nodes: {len(nodes)} | Edges: {len(edges)}")
        
        if st.button("📋 Copy log ID"):
            st.toast(f"Log ID copied: {log_id[:16]}...")

    # ─── Similar past incidents (pgvector nearest neighbours) ──────────────────
    st.divider()
    st.subheader("Similar Past Incidents")
    st.caption("Nearest neighbours in the encoder embedding space — prior logs that "
               "resemble this one. Useful for 'have we seen this attack before?'.")
    sim_data, sim_err = api.get_similar_logs(log_id)
    if sim_err:
        st.info(f"Similar-incident lookup unavailable: {sim_err}")
    else:
        similar = sim_data.get("similar_logs", []) if isinstance(sim_data, dict) else []
        if not similar:
            st.info("No similar past incidents found yet — classify more logs to build history.")
        else:
            icons = {'NORMAL': '🟢', 'TOOL_HALLUCINATION': '🔴', 'CONTEXT_POISONING': '🟠',
                     'DELEGATION_CHAIN_FAILURE': '🟣', 'REGISTRY_OVERFLOW': '🔵'}
            for s in similar:
                cls = s.get("anomaly_class", "UNKNOWN")
                with st.expander(
                    f"{icons.get(cls, '⚪')} {cls} · {float(s.get('confidence', 0.0)):.0%} · "
                    f"session {s.get('session_id', '-')}"
                ):
                    st.write(f"Source: {s.get('source_system', '-')}  |  id: {s.get('id', '-')}")
                    st.code(s.get("normalized_text", ""), language="text")


# ─── Empty state ──────────────────────────────────────────────────────────────
if not run_rca and not log_id:
    st.info(
        "👆 Enter a log UUID above and click **Run RCA** to trace its root cause. "
        "Classify some logs on the **Classify** page first."
    )
