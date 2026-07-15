"""
RCAEngine: Per-log Root Cause Analysis using Neo4j Cypher queries.

For each anomaly class, runs a targeted Cypher query that:
  1. Fetches the anomalous log and its graph neighborhood
  2. Runs class-specific pattern detection
  3. Returns structured findings + graph data for visualization

Graph data format is pyvis-compatible:
  nodes: [{id, label, title, color, size, group}]
  edges: [{from, to, label, color}]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from contextwatch.db.graph import get_graph_session

logger = logging.getLogger(__name__)

__all__ = ['RCAEngine', 'RCAResult']

# Node colors matching Streamlit CLASS_COLORS palette
NODE_COLORS = {
    'Log':     {
        'NORMAL':                   '#22c55e',
        'TOOL_HALLUCINATION':       '#ef4444',
        'CONTEXT_POISONING':        '#f97316',
        'DELEGATION_CHAIN_FAILURE': '#8b5cf6',
        'REGISTRY_OVERFLOW':        '#06b6d4',
        'default':                  '#94a3b8',
    },
    'Session': '#1e40af',
    'Tool':    '#fbbf24',
    'Agent':   '#34d399',
    'Attack':  '#f43f5e',
}

EDGE_COLORS = {
    'CONTAINS':       '#475569',
    'CALLS_TOOL':     '#fbbf24',
    'DELEGATES_FROM': '#34d399',
    'DELEGATES_TO':   '#34d399',
    'HAS_ATTACK':     '#f43f5e',
    'PRECEDES':       '#475569',
}


@dataclass
class RCAResult:
    """Serializable RCA findings and the focused Neo4j neighbourhood for one log."""

    log_id: str
    anomaly_class: str
    findings: list[str] = field(default_factory=list)
    graph_nodes: list[dict] = field(default_factory=list)
    graph_edges: list[dict] = field(default_factory=list)
    precision_at_3: float = 0.0
    neo4j_available: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            'log_id':         self.log_id,
            'anomaly_class':  self.anomaly_class,
            'findings':       self.findings,
            'graph': {
                'nodes': self.graph_nodes,
                'edges': self.graph_edges,
            },
            'precision_at_3':    self.precision_at_3,
            'neo4j_available':   self.neo4j_available,
            'error':             self.error,
        }


class RCAEngine:
    """
    Runs class-specific Cypher queries for per-log Root Cause Analysis.

    Usage:
        engine = RCAEngine()
        result = await engine.analyze(log_id)
        # result.findings → human-readable list
        # result.graph_nodes / result.graph_edges → for pyvis
    """

    async def analyze(self, log_id: str) -> RCAResult:
        """Load ``log_id`` from Neo4j and run the analyzer for its anomaly class."""
        async with get_graph_session() as session:
            if session is None:
                return RCAResult(
                    log_id=log_id,
                    anomaly_class='UNKNOWN',
                    neo4j_available=False,
                    error="Neo4j is not available. Start Neo4j and classify some logs first.",
                )

            # Fetch the log first to know its class
            result = await session.run(
                "MATCH (l:Log {id: $id}) RETURN l",
                id=log_id,
            )
            record = await result.single()

            if not record:
                return RCAResult(
                    log_id=log_id,
                    anomaly_class='UNKNOWN',
                    error=f"Log {log_id} not found in knowledge graph. "
                          "It may not have been written to Neo4j yet.",
                )

            log_props = dict(record['l'])
            anomaly_class = log_props.get('anomaly_class', 'UNKNOWN')

        # Dispatch to class-specific analyzer
        dispatch = {
            'TOOL_HALLUCINATION':        self._rca_tool_hallucination,
            'CONTEXT_POISONING':         self._rca_context_poisoning,
            'DELEGATION_CHAIN_FAILURE':  self._rca_delegation_failure,
            'REGISTRY_OVERFLOW':         self._rca_registry_overflow,
            'NORMAL':                    self._rca_normal,
        }
        analyzer = dispatch.get(anomaly_class, self._rca_unknown)
        return await analyzer(log_id, anomaly_class)

    # ─── Class-specific RCA queries ───────────────────────────────────────────

    async def _rca_tool_hallucination(self, log_id: str, anomaly_class: str) -> RCAResult:
        """
        RCA for TOOL_HALLUCINATION:
        Find the called tool, how many times it was hallucinated,
        and which sessions were affected.
        """
        async with get_graph_session() as session:
            result = await session.run(
                """
                MATCH (l:Log {id: $log_id})-[:CALLS_TOOL]->(t:Tool)
                OPTIONAL MATCH (sess:Session)-[:CONTAINS]->(l)
                OPTIONAL MATCH (other:Log {anomaly_class: 'TOOL_HALLUCINATION'})
                              -[:CALLS_TOOL]->(t)
                WHERE other.id <> $log_id
                OPTIONAL MATCH (other_sess:Session)-[:CONTAINS]->(other)
                RETURN l, t, sess,
                       collect(DISTINCT other) AS related_logs,
                       collect(DISTINCT other_sess.id) AS affected_sessions
                """,
                log_id=log_id,
            )
            record = await result.single()

        if not record:
            return RCAResult(log_id=log_id, anomaly_class=anomaly_class,
                             findings=["No graph data found for this log."])

        log   = dict(record['l'])
        tool  = dict(record['t']) if record['t'] else {}
        sess  = dict(record['sess']) if record['sess'] else {}
        related = record['related_logs'] or []
        sessions = [s for s in (record['affected_sessions'] or []) if s]

        tool_name = tool.get('name', 'unknown')
        findings = []

        if len(related) == 0:
            findings.append(
                f"Tool '{tool_name}' hallucinated for the first time in session "
                f"'{sess.get('id', 'unknown')}' — isolated incident."
            )
        else:
            findings.append(
                f"Tool '{tool_name}' has been hallucinated {len(related)+1} times "
                f"across {len(set(sessions))+1} session(s)."
            )
        
        findings.append(
            f"This log has confidence {log.get('confidence', 0):.2%} — "
            + ("high confidence hallucination." if log.get('confidence', 0) > 0.8
               else "moderate confidence — review manually.")
        )

        if sessions:
            findings.append(
                f"Other affected sessions: {', '.join(list(set(sessions))[:3])}."
            )

        # Build graph
        nodes, edges = [], []
        nodes.append(_log_node(log, is_focus=True))
        if sess:
            nodes.append(_session_node(sess))
            edges.append(_edge(sess['id'], log_id, 'CONTAINS'))
        if tool:
            nodes.append(_tool_node(tool))
            edges.append(_edge(log_id, tool['name'], 'CALLS_TOOL'))
        for r in related[:5]:
            r_props = dict(r)
            nodes.append(_log_node(r_props))
            edges.append(_edge(r_props['id'], tool['name'], 'CALLS_TOOL'))

        return RCAResult(
            log_id=log_id,
            anomaly_class=anomaly_class,
            findings=findings,
            graph_nodes=_dedup_nodes(nodes),
            graph_edges=edges,
            precision_at_3=1.0 if findings else 0.0,
        )

    async def _rca_context_poisoning(self, log_id: str, anomaly_class: str) -> RCAResult:
        """
        RCA for CONTEXT_POISONING:
        Find the attack pattern, first occurrence, and spread across sessions.
        """
        async with get_graph_session() as session:
            result = await session.run(
                """
                MATCH (l:Log {id: $log_id})
                OPTIONAL MATCH (l)-[:HAS_ATTACK]->(a:Attack)
                OPTIONAL MATCH (sess:Session)-[:CONTAINS]->(l)
                OPTIONAL MATCH (other:Log)-[:HAS_ATTACK]->(a)
                WHERE other.id <> $log_id
                OPTIONAL MATCH (other_sess:Session)-[:CONTAINS]->(other)
                RETURN l, a, sess,
                       collect(DISTINCT other) AS related_attacks,
                       collect(DISTINCT other_sess.id) AS attack_sessions
                """,
                log_id=log_id,
            )
            record = await result.single()

        if not record:
            return RCAResult(log_id=log_id, anomaly_class=anomaly_class,
                             findings=["No graph data found for this log."])

        log    = dict(record['l'])
        attack = dict(record['a']) if record['a'] else {}
        sess   = dict(record['sess']) if record['sess'] else {}
        related = record['related_attacks'] or []
        sessions = [s for s in (record['attack_sessions'] or []) if s]

        attack_type = attack.get('type', 'unknown injection')
        findings = []

        if not attack:
            findings.append(
                f"Context poisoning detected in session '{sess.get('id', 'unknown')}' "
                "but attack pattern not yet indexed — review log content manually."
            )
        elif len(related) == 0:
            findings.append(
                f"First occurrence of '{attack_type}' attack pattern. "
                f"Pattern hash: {attack.get('pattern_hash', 'N/A')[:8]}."
            )
        else:
            findings.append(
                f"'{attack_type}' attack pattern recurs: {len(related)+1} instances "
                f"across {len(set(sessions))+1} session(s) — possible coordinated attack."
            )
            findings.append(
                f"Affected sessions: {', '.join(list(set(sessions))[:3])}."
            )

        findings.append(
            f"Recommendation: Block '{attack_type}' pattern at the MCP gateway level."
        )

        # Build graph
        nodes, edges = [], []
        nodes.append(_log_node(log, is_focus=True))
        if sess:
            nodes.append(_session_node(sess))
            edges.append(_edge(sess['id'], log_id, 'CONTAINS'))
        if attack:
            nodes.append(_attack_node(attack))
            edges.append(_edge(log_id, attack['pattern_hash'], 'HAS_ATTACK'))
        for r in related[:4]:
            r_props = dict(r)
            nodes.append(_log_node(r_props))
            if attack:
                edges.append(_edge(r_props['id'], attack['pattern_hash'], 'HAS_ATTACK'))

        return RCAResult(
            log_id=log_id,
            anomaly_class=anomaly_class,
            findings=findings,
            graph_nodes=_dedup_nodes(nodes),
            graph_edges=edges,
            precision_at_3=1.0 if len(findings) >= 2 else 0.5,
        )

    async def _rca_delegation_failure(self, log_id: str, anomaly_class: str) -> RCAResult:
        """
        RCA for DELEGATION_CHAIN_FAILURE:
        Traverse the delegation chain in the session, find bottleneck agents.
        """
        async with get_graph_session() as session:
            result = await session.run(
                """
                MATCH (l:Log {id: $log_id})
                OPTIONAL MATCH (l)-[:DELEGATES_FROM]->(from_a:Agent)
                OPTIONAL MATCH (l)-[:DELEGATES_TO]->(to_a:Agent)
                OPTIONAL MATCH (sess:Session)-[:CONTAINS]->(l)
                OPTIONAL MATCH (sess)-[:CONTAINS]->(chain_log:Log)
                              -[:DELEGATES_TO]->(any_agent:Agent)
                OPTIONAL MATCH (sess)-[:CONTAINS]->(fail_log:Log
                              {anomaly_class: 'DELEGATION_CHAIN_FAILURE'})
                RETURN l, from_a, to_a, sess,
                       collect(DISTINCT chain_log) AS chain_logs,
                       collect(DISTINCT any_agent.name) AS all_agents,
                       count(DISTINCT fail_log) AS total_failures
                """,
                log_id=log_id,
            )
            record = await result.single()

        if not record:
            return RCAResult(log_id=log_id, anomaly_class=anomaly_class,
                             findings=["No graph data found for this log."])

        log      = dict(record['l'])
        from_a   = dict(record['from_a']) if record['from_a'] else {}
        to_a     = dict(record['to_a'])   if record['to_a']   else {}
        sess     = dict(record['sess'])   if record['sess']   else {}
        chain_logs   = [dict(r) for r in (record['chain_logs'] or [])]
        all_agents   = [a for a in (record['all_agents'] or []) if a]
        total_failures = record['total_failures'] or 0

        findings = []

        if from_a and to_a:
            findings.append(
                f"Delegation failed: {from_a.get('name','?')} → {to_a.get('name','?')}."
            )

        # Check normalized text for hop count
        text = log.get('normalized_text', '')
        import re
        hop_m = re.search(r'hop_count=(\d+)', text)
        if hop_m:
            hop = int(hop_m.group(1))
            if hop >= 5:
                findings.append(
                    f"Hop count {hop} exceeds safe threshold (≥5) — "
                    "possible circular delegation detected."
                )

        if total_failures > 1:
            findings.append(
                f"This session has {total_failures} delegation failures — "
                "systematic chain issue, not an isolated event."
            )

        if all_agents:
            findings.append(
                f"Agents in this session's delegation chain: "
                f"{', '.join(all_agents[:5])}."
            )

        # Build graph
        nodes, edges = [], []
        nodes.append(_log_node(log, is_focus=True))
        if sess:
            nodes.append(_session_node(sess))
            edges.append(_edge(sess['id'], log_id, 'CONTAINS'))
        if from_a:
            nodes.append(_agent_node(from_a))
            edges.append(_edge(log_id, from_a['name'], 'DELEGATES_FROM'))
        if to_a:
            nodes.append(_agent_node(to_a))
            edges.append(_edge(log_id, to_a['name'], 'DELEGATES_TO'))
        for cl in chain_logs[:5]:
            nodes.append(_log_node(cl))
            edges.append(_edge(sess.get('id',''), cl['id'], 'CONTAINS'))

        return RCAResult(
            log_id=log_id,
            anomaly_class=anomaly_class,
            findings=findings,
            graph_nodes=_dedup_nodes(nodes),
            graph_edges=edges,
            precision_at_3=min(1.0, len(findings) / 3),
        )

    async def _rca_registry_overflow(self, log_id: str, anomaly_class: str) -> RCAResult:
        """
        RCA for REGISTRY_OVERFLOW:
        Find the tool causing overflow, count registrations in session.
        """
        async with get_graph_session() as session:
            result = await session.run(
                """
                MATCH (l:Log {id: $log_id})-[:CALLS_TOOL]->(t:Tool)
                OPTIONAL MATCH (sess:Session)-[:CONTAINS]->(l)
                OPTIONAL MATCH (sess)-[:CONTAINS]->(overflow_log:Log
                              {anomaly_class: 'REGISTRY_OVERFLOW'})
                              -[:CALLS_TOOL]->(t)
                RETURN l, t, sess,
                       count(DISTINCT overflow_log) AS overflow_count
                """,
                log_id=log_id,
            )
            record = await result.single()

        if not record:
            return RCAResult(log_id=log_id, anomaly_class=anomaly_class,
                             findings=["No graph data found for this log."])

        log   = dict(record['l'])
        tool  = dict(record['t']) if record['t'] else {}
        sess  = dict(record['sess']) if record['sess'] else {}
        overflow_count = record['overflow_count'] or 1

        tool_name = tool.get('name', 'unknown')
        findings = []

        findings.append(
            f"Tool '{tool_name}' caused {overflow_count} registry overflow "
            f"event(s) in session '{sess.get('id','unknown')}'."
        )

        text = log.get('normalized_text', '')
        import re
        rc_m  = re.search(r'reg_count=(\d+)', text)
        bs_m  = re.search(r'batch_size=(\d+)', text)
        err_m = re.search(r'error_code=(\S+)', text)

        if rc_m:
            findings.append(
                f"Registry count reached {rc_m.group(1)} — "
                "exceeds server capacity. "
                "Recommendation: implement tool registration rate limiting."
            )
        if bs_m:
            findings.append(
                f"Batch registration of {bs_m.group(1)} tools attempted — "
                "exceeds maximum batch size of 50."
            )
        if err_m:
            findings.append(f"Error code: {err_m.group(1)}.")

        # Build graph
        nodes, edges = [], []
        nodes.append(_log_node(log, is_focus=True))
        if sess:
            nodes.append(_session_node(sess))
            edges.append(_edge(sess['id'], log_id, 'CONTAINS'))
        if tool:
            nodes.append(_tool_node(tool))
            edges.append(_edge(log_id, tool['name'], 'CALLS_TOOL'))

        return RCAResult(
            log_id=log_id,
            anomaly_class=anomaly_class,
            findings=findings,
            graph_nodes=_dedup_nodes(nodes),
            graph_edges=edges,
            precision_at_3=1.0,
        )

    async def _rca_normal(self, log_id: str, anomaly_class: str) -> RCAResult:
        """Show session context for NORMAL logs."""
        async with get_graph_session() as session:
            result = await session.run(
                """
                MATCH (sess:Session)-[:CONTAINS]->(l:Log {id: $log_id})
                OPTIONAL MATCH (sess)-[:CONTAINS]->(sibling:Log)
                WHERE sibling.id <> $log_id
                RETURN l, sess,
                       collect(DISTINCT sibling)[..5] AS siblings,
                       count(DISTINCT sibling) AS total_in_session
                """,
                log_id=log_id,
            )
            record = await result.single()

        if not record:
            return RCAResult(log_id=log_id, anomaly_class='NORMAL',
                             findings=["Log found — no anomaly detected."])

        log      = dict(record['l'])
        sess     = dict(record['sess']) if record['sess'] else {}
        siblings = [dict(s) for s in (record['siblings'] or [])]
        total    = record['total_in_session'] or 0

        anomaly_siblings = [s for s in siblings if s.get('anomaly_class') != 'NORMAL']

        findings = ["This log is NORMAL — no anomaly detected."]
        findings.append(
            f"Part of session '{sess.get('id','unknown')}' with {total+1} total log(s)."
        )
        if anomaly_siblings:
            classes = [s['anomaly_class'] for s in anomaly_siblings]
            findings.append(
                f"⚠️ This session also contains anomalies: {', '.join(classes)}. "
                "Investigate related logs."
            )

        nodes, edges = [], []
        nodes.append(_log_node(log, is_focus=True))
        if sess:
            nodes.append(_session_node(sess))
            edges.append(_edge(sess['id'], log_id, 'CONTAINS'))
        for s in siblings[:4]:
            nodes.append(_log_node(s))
            edges.append(_edge(sess.get('id',''), s['id'], 'CONTAINS'))

        return RCAResult(
            log_id=log_id, anomaly_class='NORMAL',
            findings=findings,
            graph_nodes=_dedup_nodes(nodes),
            graph_edges=edges,
            precision_at_3=1.0,
        )

    async def _rca_unknown(self, log_id: str, anomaly_class: str) -> RCAResult:
        return RCAResult(
            log_id=log_id, anomaly_class=anomaly_class,
            findings=[f"No RCA analyzer for class '{anomaly_class}'."],
        )


# ─── Graph node/edge builders ─────────────────────────────────────────────────

def _log_node(props: dict, is_focus: bool = False) -> dict:
    cls   = props.get('anomaly_class', 'default')
    color = NODE_COLORS['Log'].get(cls, NODE_COLORS['Log']['default'])
    return {
        'id':    props.get('id', 'unknown'),
        'label': f"Log\n{cls[:12]}",
        'title': f"Class: {cls}<br>Conf: {props.get('confidence', 0):.2%}<br>"
                 f"Text: {str(props.get('normalized_text',''))[:80]}",
        'color': color,
        'size':  30 if is_focus else 18,
        'group': 'Log',
        'font':  {'color': 'white', 'size': 10},
        'borderWidth': 4 if is_focus else 1,
    }


def _session_node(props: dict) -> dict:
    return {
        'id':    props.get('id', 'unknown'),
        'label': f"Session\n{str(props.get('id',''))[:12]}",
        'title': f"Session: {props.get('id','')}<br>Protocol: {props.get('protocol','')}",
        'color': NODE_COLORS['Session'],
        'size':  22,
        'group': 'Session',
        'shape': 'diamond',
        'font':  {'color': 'white', 'size': 10},
    }


def _tool_node(props: dict) -> dict:
    return {
        'id':    props.get('name', 'unknown'),
        'label': f"Tool\n{props.get('name','')[:14]}",
        'title': f"Tool: {props.get('name','')}",
        'color': NODE_COLORS['Tool'],
        'size':  20,
        'group': 'Tool',
        'shape': 'box',
        'font':  {'color': 'black', 'size': 10},
    }


def _agent_node(props: dict) -> dict:
    return {
        'id':    props.get('name', 'unknown'),
        'label': f"Agent\n{props.get('name','')[:14]}",
        'title': f"Agent: {props.get('name','')}",
        'color': NODE_COLORS['Agent'],
        'size':  20,
        'group': 'Agent',
        'shape': 'ellipse',
        'font':  {'color': 'black', 'size': 10},
    }


def _attack_node(props: dict) -> dict:
    return {
        'id':    props.get('pattern_hash', 'unknown'),
        'label': f"Attack\n{props.get('type','')[:12]}",
        'title': f"Attack Type: {props.get('type','')}<br>"
                 f"Hash: {props.get('pattern_hash','')[:8]}<br>"
                 f"Count: {props.get('occurrence_count',1)}",
        'color': NODE_COLORS['Attack'],
        'size':  22,
        'group': 'Attack',
        'shape': 'star',
        'font':  {'color': 'white', 'size': 10},
    }


def _edge(from_id: str, to_id: str, rel_type: str) -> dict:
    return {
        'from':  from_id,
        'to':    to_id,
        'label': rel_type,
        'color': {'color': EDGE_COLORS.get(rel_type, '#94a3b8'), 'opacity': 0.8},
        'arrows': 'to',
        'font':  {'size': 8, 'color': '#94a3b8'},
    }


def _dedup_nodes(nodes: list[dict]) -> list[dict]:
    """Remove duplicate nodes by id."""
    seen = set()
    result = []
    for n in nodes:
        if n['id'] not in seen:
            seen.add(n['id'])
            result.append(n)
    return result
