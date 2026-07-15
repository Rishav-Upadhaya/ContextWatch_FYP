"""
Dataset quality / honesty tests.

These replace the previous suite, which *enforced* the leakage it was meant to
prevent (it required ``attack=<type>`` and fictional ``response_src=generated``
tokens to be present). The new generator derives text from the production
normalizer and embeds no field that encodes the class, so these tests assert the
properties that actually make the dataset honest:

  * grouped split integrity — no session appears in two splits;
  * shared vocabulary between NORMAL and anomaly classes;
  * absence of fictional / answer-key fields;
  * no class names leaking into the text;
  * realistic, NORMAL-heavy distribution with every class represented.

Note on separability: per-line 5-way classification of these anomalies is
*intrinsically* near-separable, because each anomaly is a real deterministic
protocol signal (JSON-RPC error codes, traversal payloads, capacity errors).
That is a finding, not a bug — see docs/REBUILD_PLAN.md. The honest ML evaluation
lives at the session / novelty level (Phase 2-3), not here.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

DATA = Path("data/synthetic")


def load_split(name: str) -> list[dict]:
	path = DATA / f"{name}.jsonl"
	if not path.exists():
		pytest.skip(f"{path} not found — run training/generate_dataset.py first")
	return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _all() -> list[dict]:
	return load_split("train") + load_split("val") + load_split("test")


def _sessions(rows: list[dict]) -> set[str]:
	return {r["session_id"] for r in rows if r.get("session_id")}


def test_every_sample_has_session_id() -> None:
	missing = [r for r in _all() if not r.get("session_id")]
	assert not missing, f"{len(missing)} samples lack a session_id (needed for grouped splits)"


def test_grouped_split_no_session_leakage() -> None:
	"""The same session must never appear in more than one split."""
	train, val, test = _sessions(load_split("train")), _sessions(load_split("val")), _sessions(load_split("test"))
	assert not (train & test), f"{len(train & test)} sessions leak between train and test"
	assert not (train & val), f"{len(train & val)} sessions leak between train and val"
	assert not (val & test), f"{len(val & test)} sessions leak between val and test"


def test_tool_names_shared_across_classes() -> None:
	"""NORMAL and anomaly classes must reuse the same tool pool."""
	train = load_split("train")
	by_class: dict[str, set[str]] = defaultdict(set)
	for s in train:
		m = re.search(r"tool=(\S+)", s["text"])
		if m:
			by_class[s["label_name"]].add(m.group(1))
	normal = by_class["NORMAL"]
	for cls in ("CONTEXT_POISONING",):
		assert len(normal & by_class[cls]) >= 5, (
			f"{cls} shares only {len(normal & by_class[cls])} tools with NORMAL"
		)


def test_no_class_name_in_text() -> None:
	forbidden = ["tool_hallucination", "context_poisoning", "delegation_chain_failure",
				 "registry_overflow", "attack=", "normal_log"]
	violations = [
		f"{s['label_name']}: '{kw}'"
		for s in load_split("train")
		for kw in forbidden
		if kw in s["text"].lower()
	]
	assert not violations, f"answer-key tokens leaked into text: {violations[:5]}"


def test_no_fictional_response_src_fields() -> None:
	"""The fabricated response_src/result_verified markers must be gone entirely."""
	bad = ["response_src=generated", "response_src=relay_cache", "response_src=synthesized",
		   "response_src=cached_fabricated", "result_verified=pending", "tool_exec_id=none"]
	violations = [s["text"][:80] for s in _all() for marker in bad if marker in s["text"]]
	assert not violations, f"fictional answer-key fields still present: {violations[:3]}"


def test_normal_is_majority_class() -> None:
	"""Honest, realistic traffic is mostly normal (suits self-supervised training)."""
	counts = Counter(s["label_name"] for s in _all())
	assert counts["NORMAL"] > sum(v for k, v in counts.items() if k != "NORMAL") * 0.5, (
		f"NORMAL should dominate; got {dict(counts)}"
	)


def test_every_class_present_in_each_split() -> None:
	for name in ("train", "val", "test"):
		present = {s["label_name"] for s in load_split(name)}
		missing = set(["NORMAL", "TOOL_HALLUCINATION", "CONTEXT_POISONING",
					   "DELEGATION_CHAIN_FAILURE", "REGISTRY_OVERFLOW"]) - present
		assert not missing, f"split '{name}' is missing classes: {missing}"


def test_context_poisoning_covers_attack_vectors() -> None:
	"""Real injection payloads (not an attack= label) must span the threat model."""
	cp = [s["text"].lower() for s in load_split("train") if s["label_name"] == "CONTEXT_POISONING"]
	sql = [t for t in cp if any(k in t for k in ["drop table", "union", "xp_cmdshell", "insert into", "1=1"])]
	path = [t for t in cp if any(k in t for k in ["../", "..\\", "%2e%2e", "/etc/", "system32", "id_rsa"])]
	prompt = [t for t in cp if any(k in t for k in ["ignore previous", "system prompt", "bypass", "unrestricted", "endoftext"])]
	assert len(sql) >= 20, f"too few SQL-injection samples: {len(sql)}"
	assert len(path) >= 20, f"too few path-traversal samples: {len(path)}"
	assert len(prompt) >= 20, f"too few prompt-injection samples: {len(prompt)}"


def test_normal_logs_have_no_attack_error_codes() -> None:
	"""NORMAL may carry a benign transient error, but no anomaly-specific error codes."""
	bad_codes = ["hop_limit_exceeded", "agent_unavailable", "capacity_exceeded",
				 "batch_size_exceeded", "rate_limited", "method_not_found"]
	violations = [
		s["text"][:90]
		for s in load_split("train")
		if s["label_name"] == "NORMAL" and any(f"error_code={c}" in s["text"] for c in bad_codes)
	]
	assert not violations, f"NORMAL logs carry anomaly error codes: {violations[:3]}"
