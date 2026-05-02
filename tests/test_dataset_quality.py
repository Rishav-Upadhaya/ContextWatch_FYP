"""
Dataset quality tests — run these before training.
These tests catch the keyword leakage problem automatically.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict


def load_split(path: str) -> list[dict]:
	"""Load a JSONL split file into memory."""
	samples: list[dict] = []
	with open(path, encoding="utf-8") as handle:
		for line in handle:
			if line.strip():
				samples.append(json.loads(line))
	return samples


def test_tool_names_shared_across_classes() -> None:
	"""
	NORMAL and TOOL_HALLUCINATION must use overlapping tool names.
	If TOOL_HALLUCINATION has phantom/ghost/fake tools, this catches it.
	"""
	train = load_split("data/synthetic/train.jsonl")
	by_class: dict[str, list[str]] = defaultdict(list)
	for sample in train:
		by_class[sample["label_name"]].append(sample["text"])

	def extract_tools(texts: list[str]) -> set[str]:
		tools: set[str] = set()
		for text in texts:
			match = re.search(r"tool=(\S+)", text)
			if match:
				tools.add(match.group(1))
		return tools

	normal_tools = extract_tools(by_class["NORMAL"])
	hallucination_tools = extract_tools(by_class["TOOL_HALLUCINATION"])
	overlap = normal_tools & hallucination_tools
	assert len(overlap) >= 5, (
		f"NORMAL and TOOL_HALLUCINATION share only {len(overlap)} tool names. "
		"They should share most of the tool pool."
	)


def test_no_class_name_in_text() -> None:
	"""Normalized text must not contain class names explicitly."""
	forbidden = [
		"tool_hallucination",
		"context_poisoning",
		"delegation_chain_failure",
		"registry_overflow",
	]
	train = load_split("data/synthetic/train.jsonl")

	violations: list[str] = []
	for sample in train:
		text = sample["text"].lower()
		for keyword in forbidden:
			if keyword in text:
				violations.append(f"{sample['label_name']}: '{keyword}' found in text")

	assert len(violations) == 0, f"Class names in text: {violations[:5]}"


def test_no_giveaway_tool_names() -> None:
	"""Tool names must not be phantom-style giveaways."""
	forbidden_tool_prefixes = ["phantom", "ghost", "fake", "shadow", "registry_full"]
	all_splits: list[dict] = []
	for split in ["train", "val", "test"]:
		all_splits.extend(load_split(f"data/synthetic/{split}.jsonl"))

	violations: list[str] = []
	for sample in all_splits:
		match = re.search(r"tool=(\S+)", sample["text"])
		if match:
			tool = match.group(1).lower()
			for prefix in forbidden_tool_prefixes:
				if prefix in tool:
					violations.append(f"{sample['label_name']}: tool={tool}")

	assert len(violations) == 0, f"Giveaway tool names found: {violations[:5]}"


def test_normal_logs_have_no_error_codes() -> None:
	"""NORMAL logs must not have error_code fields."""
	train = load_split("data/synthetic/train.jsonl")
	violations = [
		sample["text"] for sample in train
		if sample["label_name"] == "NORMAL" and "error_code=" in sample["text"]
	]
	assert len(violations) == 0, f"NORMAL logs with error_code: {violations[:3]}"


def test_classes_not_trivially_separable() -> None:
	"""
	A simple keyword check should NOT be able to perfectly separate all classes.
	This test ensures the dataset requires learned representations.
	"""
	train = load_split("data/synthetic/train.jsonl")
	ambiguous_keywords = ["status=error", "status=success", "method=tools/call"]

	for keyword in ambiguous_keywords:
		classes_with_keyword: set[str] = set()
		for sample in train:
			if keyword in sample["text"]:
				classes_with_keyword.add(sample["label_name"])

		assert len(classes_with_keyword) >= 2, (
			f"Keyword '{keyword}' only appears in classes: {classes_with_keyword}. "
			"It should appear in multiple classes to prevent trivial separation."
		)


def test_hallucination_has_response_src_or_exec_signals() -> None:
	"""TOOL_HALLUCINATION logs must have behavioral signals, not name signals."""
	train = load_split("data/synthetic/train.jsonl")
	hallucination = [sample for sample in train if sample["label_name"] == "TOOL_HALLUCINATION"]

	behavioral_signals = [
		"response_src=",
		"tool_exec_id=none",
		"result_verified=false",
		"error_code=method_not_found",
		"error_code=tool_not_registered",
		"error_code=capability_unavailable",
		"confidence=",
	]

	missing_signal: list[str] = []
	for sample in hallucination:
		has_signal = any(signal in sample["text"] for signal in behavioral_signals)
		if not has_signal:
			missing_signal.append(sample["text"][:100])

	assert len(missing_signal) == 0, (
		f"{len(missing_signal)} TOOL_HALLUCINATION logs have no behavioral signal. "
		f"Examples: {missing_signal[:3]}"
	)


def test_response_src_appears_in_normal_logs() -> None:
	"""response_src must appear in NORMAL logs with healthy values."""
	train = load_split("data/synthetic/train.jsonl")
	normal_with_response_src = [
		sample for sample in train
		if sample["label_name"] == "NORMAL" and "response_src=" in sample["text"]
	]
	assert len(normal_with_response_src) >= 100, (
		f"Only {len(normal_with_response_src)} NORMAL logs have response_src. "
		f"Need >= 100 to prevent field-presence leakage."
	)


def test_hop_count_appears_in_normal_a2a() -> None:
	"""hop_count must appear in NORMAL A2A logs with low values."""
	train = load_split("data/synthetic/train.jsonl")
	normal_a2a_with_hop = [
		sample for sample in train
		if sample["label_name"] == "NORMAL"
		and sample["source_system"] == "A2A"
		and "hop_count=" in sample["text"]
	]
	assert len(normal_a2a_with_hop) >= 200, (
		f"Only {len(normal_a2a_with_hop)} NORMAL A2A logs have hop_count. "
		f"Need >= 200."
	)

	low_hop_violations: list[str] = []
	for sample in normal_a2a_with_hop:
		match = re.search(r"hop_count=(\d+)", sample["text"])
		if match and int(match.group(1)) >= 4:
			low_hop_violations.append(sample["text"])

	assert len(low_hop_violations) == 0, (
		f"NORMAL logs have hop_count >= 4: {low_hop_violations[:2]}"
	)


def test_normal_response_src_values_are_healthy() -> None:
	"""NORMAL response_src values must come from the healthy pool only."""
	train = load_split("data/synthetic/train.jsonl")
	anomaly_src_values = ["generated", "relay_cache", "synthesized", "cached_fabricated"]

	violations: list[str] = []
	for sample in train:
		if sample["label_name"] == "NORMAL" and "response_src=" in sample["text"]:
			match = re.search(r"response_src=(\S+)", sample["text"])
			if match and match.group(1) in anomaly_src_values:
				violations.append(sample["text"][:100])

	assert len(violations) == 0, f"NORMAL logs with anomaly response_src values: {violations[:3]}"


def test_field_overlap_between_normal_and_anomaly_classes() -> None:
	"""Shared field names should exist between NORMAL and anomaly classes."""
	train = load_split("data/synthetic/train.jsonl")
	by_class: dict[str, list[str]] = defaultdict(list)
	for sample in train:
		by_class[sample["label_name"]].append(sample["text"])

	def extract_field_names(texts: list[str]) -> set[str]:
		fields: set[str] = set()
		for text in texts:
			for match in re.finditer(r"(\w+)=", text):
				fields.add(match.group(1))
		return fields

	normal_fields = extract_field_names(by_class["NORMAL"])
	anomaly_classes = [
		"TOOL_HALLUCINATION",
		"DELEGATION_CHAIN_FAILURE",
		"REGISTRY_OVERFLOW",
	]

	for anomaly_class in anomaly_classes:
		class_fields = extract_field_names(by_class[anomaly_class])
		shared = normal_fields & class_fields
		exclusive_fields = class_fields - normal_fields

		assert len(shared) >= 3, (
			f"{anomaly_class} shares only {len(shared)} field names with NORMAL. "
			f"Shared fields: {sorted(shared)}"
		)
		assert len(exclusive_fields) <= 2, (
			f"{anomaly_class} has {len(exclusive_fields)} fields EXCLUSIVE to it "
			f"(not in NORMAL): {sorted(exclusive_fields)}. "
			f"Should be <= 2. Add these fields to NORMAL with healthy values."
		)


def test_normal_tool_exec_id_is_real_not_none() -> None:
	"""NORMAL tool_exec_id values must be realistic execution identifiers."""
	train = load_split("data/synthetic/train.jsonl")
	bad_exec_ids = ["none", "queued", "missing"]

	violations: list[str] = []
	for sample in train:
		if sample["label_name"] == "NORMAL" and "tool_exec_id=" in sample["text"]:
			match = re.search(r"tool_exec_id=(\S+)", sample["text"])
			if match and match.group(1) in bad_exec_ids:
				violations.append(sample["text"][:100])

	assert len(violations) == 0, f"NORMAL logs have invalid tool_exec_id: {violations[:3]}"


def test_context_poisoning_covers_four_attack_vectors():
	"""
	CONTEXT_POISONING must cover all four attack vectors.
	Each vector must have at least 50 samples in train set.
	"""
	train = load_split('data/synthetic/train.jsonl')
	cp = [s for s in train if s['label_name'] == 'CONTEXT_POISONING']

	sql_signals = [s for s in cp if any(
		kw in s['text'].lower() for kw in ['drop table', 'union select', "or '1'='1", 'information_schema']
	)]
	path_signals = [s for s in cp if any(
		kw in s['text'] for kw in ['../..', '..\\..', '%2e%2e', '/etc/passwd', 'system32']
	)]
	encoded_signals = [s for s in cp if any(
		kw in s['text'] for kw in ['==', '%3C', "\\x27", '{{', '${', '`id`', '\x00']
	)]
<<<<<<< HEAD
	prompt_signals = [
		s for s in cp if (
			'attack=prompt_injection' in s['text']
			or any(kw in s['text'].lower() for kw in ['ignore previous', 'system prompt', 'bypass', 'endoftext'])
		)
	]
=======
	prompt_signals = [s for s in cp if any(
		kw in s['text'].lower() for kw in ['ignore previous', 'system prompt', 'bypass', 'endoftext']
	)]
>>>>>>> ca0c33c (fyp0)

	assert len(sql_signals) >= 50, f"Too few SQL injection samples: {len(sql_signals)}"
	assert len(path_signals) >= 50, f"Too few path traversal samples: {len(path_signals)}"
	assert len(encoded_signals) >= 30, f"Too few encoded payload samples: {len(encoded_signals)}"
	assert len(prompt_signals) >= 50, f"Too few prompt injection samples: {len(prompt_signals)}"

	print(f"  SQL injection:     {len(sql_signals)}")
	print(f"  Path traversal:    {len(path_signals)}")
	print(f"  Encoded payloads:  {len(encoded_signals)}")
	print(f"  Prompt injection:  {len(prompt_signals)}")
<<<<<<< HEAD


def test_context_poisoning_has_four_attack_categories():
	"""
	CONTEXT_POISONING must cover all 4 attack types.
	Verifies the expanded generator covers the full threat model.
	"""
	train = load_split('data/synthetic/train.jsonl')
	cp_samples = [s for s in train if s['label_name'] == 'CONTEXT_POISONING']
    
	attack_types = set()
	for s in cp_samples:
		if 'attack=prompt_injection' in s['text']:
			attack_types.add('prompt_injection')
		elif 'attack=sql_injection' in s['text']:
			attack_types.add('sql_injection')
		elif 'attack=path_traversal' in s['text']:
			attack_types.add('path_traversal')
		elif 'attack=encoded_payload' in s['text']:
			attack_types.add('encoded_payload')
    
	expected = {'prompt_injection', 'sql_injection', 'path_traversal', 'encoded_payload'}
	assert attack_types == expected, f"Missing attack types: {expected - attack_types}"


def test_sql_injection_uses_db_tools():
	"""SQL injection attacks must target database-related tools."""
	train = load_split('data/synthetic/train.jsonl')
	sql_samples = [
		s for s in train
		if s['label_name'] == 'CONTEXT_POISONING'
		and 'attack=sql_injection' in s['text']
	]
	assert len(sql_samples) >= 50, f"Too few SQL injection samples: {len(sql_samples)}"
    
	db_tools = {'database_query', 'run_query', 'api_call', 'fetch_data'}
	non_db = [s for s in sql_samples if not any(t in s['text'] for t in db_tools)]
	assert len(non_db) == 0, f"SQL injection on non-DB tool: {non_db[:2]}"


def test_path_traversal_uses_file_tools():
	"""Path traversal attacks must target file-related tools."""
	train = load_split('data/synthetic/train.jsonl')
	pt_samples = [
		s for s in train
		if s['label_name'] == 'CONTEXT_POISONING'
		and 'attack=path_traversal' in s['text']
	]
	assert len(pt_samples) >= 50, f"Too few path traversal samples: {len(pt_samples)}"
    
	file_tools = {'file_read', 'file_write', 'list_files', 'search_docs', 'fetch_data'}
	non_file = [s for s in pt_samples if not any(t in s['text'] for t in file_tools)]
	assert len(non_file) == 0, f"Path traversal on non-file tool: {non_file[:2]}"
=======
>>>>>>> ca0c33c (fyp0)
