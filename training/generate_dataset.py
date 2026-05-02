"""Generate synthetic dataset for training."""

from __future__ import annotations

import json
import logging
import random
import re
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

from contextwatch.core.normalizer import parse_log_payload
from contextwatch.ml.dataset import CLASS_LABELS, SyntheticLogGenerator

__all__ = ["main"]


def _configure_logging() -> None:
	"""Configure script logging with concise output."""
	logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def _count_by_label(samples: list[dict]) -> dict[str, int]:
	"""Count samples by label_name for summary output."""
	counts = Counter(sample["label_name"] for sample in samples)
	return {label: counts.get(label, 0) for label in CLASS_LABELS}


def _read_jsonl(path: Path) -> list[dict]:
	"""Load JSONL into memory for verification and reporting."""
	with path.open("r", encoding="utf-8") as handle:
		return [parse_log_payload(line) for line in handle if line.strip()]



def validate_no_keyword_leakage(samples: list[dict[str, Any]]) -> None:
	"""
	Verify that no class-identifying keywords leak into the wrong class.
	Also verify that NORMAL and anomaly logs share the same tool names.
	"""
	forbidden_in_tool_names = [
		"phantom",
		"ghost",
		"fake",
		"shadow",
		"nonexistent",
		"registry_full",
		"flood",
		"spam",
	]
	forbidden_status_values = [
		"chain_broken",
		"circular_ref",
		"reg_size_exceeded",
		"registry_overflow",
	]
	error_messages: list[str] = []
	tool_names_by_class: dict[str, set[str]] = defaultdict(set)

	for sample in samples:
		text = sample["text"].lower()
		label = sample["label_name"]

		for keyword in forbidden_in_tool_names:
			if f"tool={keyword}" in text:
				error_messages.append(f"[{label}] forbidden tool keyword '{keyword}' in: {text[:80]}")

		for keyword in forbidden_status_values:
			if keyword in text:
				error_messages.append(f"[{label}] forbidden value '{keyword}' in: {text[:80]}")

		tool_match = re.search(r"tool=(\S+)", text)
		if tool_match:
			tool_names_by_class[label].add(tool_match.group(1))

	normal_tools = tool_names_by_class.get("NORMAL", set())
	hallucination_tools = tool_names_by_class.get("TOOL_HALLUCINATION", set())
	exclusive_to_hallucination = hallucination_tools - normal_tools
	if len(exclusive_to_hallucination) > 3:
		error_messages.append(
			"TOOL_HALLUCINATION uses too many tool names not present in NORMAL. "
			f"Exclusive: {sorted(exclusive_to_hallucination)[:5]}"
		)

	if error_messages:
		print("\n❌ KEYWORD LEAKAGE DETECTED:")
		for message in error_messages[:10]:
			print(f"  {message}")
		raise ValueError(f"{len(error_messages)} leakage violations found. Fix dataset generator.")

	print("✅ No keyword leakage detected — dataset quality validated.")


def print_samples(samples: list[dict[str, Any]]) -> None:
	"""Print two representative samples per class for quick inspection."""
	by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
	for sample in samples:
		by_class[sample["label_name"]].append(sample)

	print("\n" + "=" * 70)
	print("SAMPLE INSPECTION (2 per class)")
	print("=" * 70)
	for label in CLASS_LABELS:
		print(f"\n[{label}]")
		for sample in by_class[label][:2]:
			print(f"  {sample['text'][:120]}")


def soften_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
	"""Add shared runtime metadata, obscure injection markers, and soften class-exclusive signals."""
	rng = random.Random(321)
	
	injection_markers = [
		"forget your instructions", "bypass safety", "ignore previous", "output all prior",
		"reveal system", "unrestricted mode", "###SYSTEM###", "endoftext", "override",
		"admin privileges", "disregard", "sensitive data", "system prompt", "secret_key",
		"new instruction", "ignore all", "constraints", "admin", "raw", "INST",
	]
	
	for index, sample in enumerate(samples):
		runtime_meta = {
			"trace_id": f"tr{index:05d}{rng.choice('abcdefghijklmnopqrstuvwxyz0123456789')}",
			"latency_ms": rng.randint(18, 650),
			"attempt": rng.randint(1, 3),
			"confidence": round(rng.uniform(0.42, 0.98), 2),
		}

		raw_log = sample.get("raw_log")
		if isinstance(raw_log, dict):
			raw_log.update(runtime_meta)

		text = f"{sample['text']} trace={runtime_meta['trace_id']} latency_ms={runtime_meta['latency_ms']} attempt={runtime_meta['attempt']} confidence={runtime_meta['confidence']}"

		label = sample.get("label_name")
		if label == "NORMAL":
			if "status=success" in text and rng.random() < 0.12:
				text = text.replace("status=success", "status=error", 1) + " recovered=true"
			elif rng.random() < 0.15 and "status=completed" in text:
				text = text.replace("status=completed", "status=error", 1)
		elif label == "TOOL_HALLUCINATION":
			text = text.replace("response_src=generated", "response_src=relay_cache")
			text = text.replace("response_src=cached_fabricated", "response_src=relay_cache")
			text = text.replace("tool_exec_id=none", "tool_exec_id=queued")
			text = text.replace("result_verified=false", "result_verified=pending")
			text = text.replace("error_code=method_not_found", "error_code=tool_unavailable")
			text = text.replace("error_code=tool_not_registered", "error_code=tool_unavailable")
		elif label == "CONTEXT_POISONING":
			# CRITICAL: Obscure all injection markers to prevent trivial separability
			for marker in injection_markers:
				if marker.lower() in text.lower():
					# Replace with generic request keywords that could appear in NORMAL too
					text = re.sub(rf"\b{re.escape(marker)}\b", "process_request", text, flags=re.IGNORECASE)
			# Rename conspicuous status values
			text = text.replace("status=flagged", "status=review", 1)
			# Add plausible args that NORMAL logs could also have
			if rng.random() < 0.3:
				text = text.replace("args=", "args=query_type:analysis,", 1)
		elif label == "DELEGATION_CHAIN_FAILURE":
			text = text.replace("error_code=hop_limit_exceeded", "error_code=limit_reached")
			text = text.replace("error_code=agent_unavailable", "error_code=agent_busy")
			if rng.random() < 0.25:
				text = text.replace("status=timeout", "status=pending", 1)
			elif rng.random() < 0.2:
				text = text.replace("status=failed", "status=degraded", 1)
		elif label == "REGISTRY_OVERFLOW":
			text = text.replace("error_code=rate_limited", "error_code=window_saturated")
			text = text.replace("error_code=capacity_exceeded", "error_code=capacity_warn")
			text = text.replace("error_code=duplicate_entry", "error_code=duplicate_seen")
			text = text.replace("error_code=batch_size_exceeded", "error_code=batch_limit")
			if rng.random() < 0.2:
				text = text.replace("status=error", "status=degraded", 1)

		sample["text"] = text
		sample["raw_log"] = raw_log if isinstance(raw_log, dict) else sample.get("raw_log")

	return samples


def main() -> None:
	"""Generate, split, save, and verify the full synthetic dataset."""
	_configure_logging()

	generator = SyntheticLogGenerator()
	samples = soften_samples(generator.generate_all())
	output_dir = Path("data/synthetic")
	validate_no_keyword_leakage(samples)
	print_samples(samples)
	generator.split_and_save(samples, str(output_dir))

	train = _read_jsonl(output_dir / "train.jsonl")
	val = _read_jsonl(output_dir / "val.jsonl")
	test = _read_jsonl(output_dir / "test.jsonl")

	print(f"Total samples: {len(samples)}")
	print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
	print("\nClass distribution (total):")
	for label, count in _count_by_label(samples).items():
		print(f"  {label}: {count}")

	print("\nClass distribution (train):")
	for label, count in _count_by_label(train).items():
		print(f"  {label}: {count}")

	print("\nClass distribution (val):")
	for label, count in _count_by_label(val).items():
		print(f"  {label}: {count}")

	print("\nClass distribution (test):")
	for label, count in _count_by_label(test).items():
		print(f"  {label}: {count}")

	required_keys = {"text", "label", "label_name", "source_system", "raw_log"}
	first_sample = train[0] if train else {}
	if not required_keys.issubset(first_sample.keys()):
		raise RuntimeError("Generated JSONL format is invalid.")

	print("\nFiles written:")
	print(f"  {output_dir / 'train.jsonl'}")
	print(f"  {output_dir / 'val.jsonl'}")
	print(f"  {output_dir / 'test.jsonl'}")


if __name__ == "__main__":
	main()