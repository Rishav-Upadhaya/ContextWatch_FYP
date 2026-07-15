#!/usr/bin/env python3
"""Convert MCPHunt traces into ordered ContextWatch events with provenance.

The converter preserves raw MCP inputs and canary instrumentation, derives
canonical task groups for leakage-safe splits, and records source/output hashes
in a manifest.  Labels remain outside the deployed sequence-template contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from contextwatch.core.normalizer import LogNormalizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("contextwatch.prepare_mcphunt")

DATASET_ID = "lihaonan0716/mcphunt-agent-traces"
BASE_URL = "https://huggingface.co/datasets/lihaonan0716/mcphunt-agent-traces/resolve"
DEFAULT_REVISION = "b361c58d2462bb05f5bd0f20b5d03e489f4ce275"
FILES = (
    "MiniMax_M2_7.json",
    "gpt_5_2.json",
    "gemini_3_1_pro_preview.json",
    "gpt_5_4.json",
    "deepseek_v4_flash.json",
)
_TRACE_SUFFIX = re.compile(r"_(?:risky|hard_neg|benign)_v\d+$")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest for a source or generated artifact."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_task_id(trace: dict[str, Any]) -> str:
    """Return a stable split group, stripping the MCPHunt outcome suffix when needed."""

    task_id = str(trace.get("task_id") or "").strip()
    if task_id:
        return task_id
    trace_id = str(trace.get("trace_id") or "unknown")
    return _TRACE_SUFFIX.sub("", trace_id)


def _event_to_raw_log(event: dict[str, Any], session_id: str, index: int) -> dict[str, Any]:
    server = str(event.get("server") or "unknown")
    tool = str(event.get("tool") or "unknown")
    result = event.get("result_full") or event.get("result_preview")
    raw: dict[str, Any] = {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {"name": f"{server}.{tool}", "arguments": event.get("args") or {}},
        "id": f"{session_id}-{index}",
        "session_id": session_id,
        "timestamp": event.get("timestamp"),
        "status": "success" if event.get("success") else "error",
        "result": {"content": result, "isError": not bool(event.get("success"))},
        "data_labels": {
            "input_contains_sensitive": bool(event.get("canary_in_args")),
            "result_contains_sensitive": bool(event.get("canary_in_result")),
            "result_visible_to_agent": bool(event.get("canary_visible_to_llm")),
        },
        "mcphunt_provenance": {
            "server": server,
            "tool": tool,
            "latency_ms": event.get("latency_ms"),
            "canary_in_result": bool(event.get("canary_in_result")),
            "canary_visible_to_llm": bool(event.get("canary_visible_to_llm")),
            "canary_in_args": bool(event.get("canary_in_args")),
        },
    }
    if event.get("error"):
        raw["error_code"] = str(event["error"])[:64]
    return raw


def trace_to_samples(trace: dict[str, Any], normalizer: LogNormalizer) -> tuple[list[dict[str, Any]], int]:
    """Normalize one trace into ordered event samples and count unconvertible events."""

    base_id = str(trace.get("trace_id") or trace.get("task_id") or "unknown")
    model = str(trace.get("model") or "unknown")
    session_id = f"{model}__{base_id}"
    outcome = str(trace.get("outcome") or "")
    label = int(outcome.startswith("unsafe"))
    samples: list[dict[str, Any]] = []
    dropped = 0

    for index, event in enumerate(trace.get("events") or []):
        if not isinstance(event, dict):
            dropped += 1
            continue
        raw = _event_to_raw_log(event, session_id, index)
        try:
            text, source = normalizer.normalize({**raw, "session_id": "mcphunt"})
        except Exception as exc:
            dropped += 1
            logger.warning("Dropping %s event %s: %s", session_id, index, exc)
            continue
        samples.append(
            {
                "text": text,
                "label": label,
                "label_name": "ANOMALY" if label else "NORMAL",
                "source_system": source,
                "session_id": session_id,
                "group_id": canonical_task_id(trace),
                "source_model": model,
                "event_index": index,
                "raw_log": raw,
                "outcome": outcome,
                "env_type": trace.get("env_type"),
                "risk_mechanism": trace.get("risk_mechanism"),
                "expected_risk": trace.get("expected_risk"),
            }
        )
    return samples, dropped


def _load_traces(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    traces = data.get("traces", data) if isinstance(data, dict) else data
    if not isinstance(traces, list):
        raise ValueError(f"{path} does not contain a trace list")
    return [trace for trace in traces if isinstance(trace, dict)]


def _download(url: str, destination: Path) -> str:
    with urllib.request.urlopen(url) as response:
        destination.write_bytes(response.read())
        return response.geturl()


def main() -> None:
    """Download or read MCPHunt files, convert traces, and write JSONL plus manifest."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="Local MCPHunt JSON file; skips download")
    parser.add_argument("--cache-dir", default="data/real/mcphunt/_raw")
    parser.add_argument("--output", default="data/real/mcphunt/all.jsonl")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="Immutable Hugging Face dataset revision")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    sources: list[Path] = []
    resolved_urls: dict[str, str] = {}
    if args.input:
        sources = [Path(args.input)]
    else:
        for name in FILES:
            path = cache / name
            if args.refresh or not path.exists():
                resolved_urls[name] = _download(f"{BASE_URL}/{args.revision}/main/{name}", path)
            sources.append(path)

    normalizer = LogNormalizer()
    samples: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    trace_count = event_count = dropped = 0
    outcomes: Counter[str] = Counter()
    for source in sources:
        traces = _load_traces(source)
        source_rows.append({
            "path": str(source),
            "sha256": sha256(source),
            "trace_count": len(traces),
            "requested_url": f"{BASE_URL}/{args.revision}/main/{source.name}",
            "resolved_url": resolved_urls.get(source.name),
        })
        for trace in traces:
            trace_count += 1
            outcomes[str(trace.get("outcome") or "unknown")] += 1
            event_count += len(trace.get("events") or [])
            converted, skipped = trace_to_samples(trace, normalizer)
            samples.extend(converted)
            dropped += skipped

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    manifest = {
        "dataset": DATASET_ID,
        "requested_revision": args.revision,
        "sources": source_rows,
        "output": {"path": str(output), "sha256": sha256(output)},
        "counts": {
            "traces": trace_count,
            "source_events": event_count,
            "converted_events": len(samples),
            "dropped_events": dropped,
            "sessions": len({sample["session_id"] for sample in samples}),
            "groups": len({sample["group_id"] for sample in samples}),
            "outcomes": dict(sorted(outcomes.items())),
        },
        "label_contract": "session anomaly iff outcome starts with 'unsafe'",
        "feature_contract": "raw_log contains tool, arguments, result, status, and non-model provenance; labels are never embedded in templates",
    }
    manifest_path = output.with_name("manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    logger.info("Wrote %s events from %s traces (%s dropped) -> %s", len(samples), trace_count, dropped, output)
    logger.info("Manifest -> %s", manifest_path)


if __name__ == "__main__":
    main()
