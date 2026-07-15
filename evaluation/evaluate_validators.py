#!/usr/bin/env python3
"""Honest evaluation of the deterministic validator layer.

Phase 1 established that per-line MCP/A2A anomalies are a *rules* problem. Rather
than hide that behind a deep classifier, ContextWatch lets the validators own the
per-line layer and reports their precision/recall **as-is** — including where they
fall short (obfuscated poisoning), which is precisely what motivates the learned
content detector (see evaluation/evaluate_poisoning.py).

The validator is HIGH-precision by design: it fires only on real protocol signals
and defers everything else. So we expect near-perfect precision, high recall on
structural classes, and a visible recall gap on content poisoning.

Usage:
    uv run python evaluation/evaluate_validators.py
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from contextwatch.core.normalizer import LogNormalizer
from contextwatch.core.validators import ProtocolValidators
from contextwatch.ml.logbert import CLASS_LABELS

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("contextwatch.validator_eval")

DATA = "data/synthetic/test.jsonl"
REPORT_OUT = "artifacts/reports/validator_eval_report.json"


def load_ordered(path: str) -> list[dict[str, Any]]:
    """Load a JSONL split in event order so stateful session validation is valid."""

    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    # Process in (session, event order) so the stateful tool registry is correct.
    return sorted(rows, key=lambda r: (r["session_id"], r.get("event_index", 0)))


def evaluate(path: str) -> dict[str, Any]:
    """Score deterministic validators and retain class-level and firing provenance."""

    rows = load_ordered(path)
    normalizer = LogNormalizer()
    validators = ProtocolValidators()

    y_true: list[str] = []
    y_pred: list[str] = []
    fired_by: Counter[str] = Counter()

    for r in rows:
        raw = r["raw_log"]
        text, _ = normalizer.normalize(raw)
        match = validators.validate(raw, text, r["session_id"])
        pred = match.anomaly_class if match else "NORMAL"
        if match:
            fired_by[match.validator] += 1
        y_true.append(r["label_name"])
        y_pred.append(pred)

    report_dict = classification_report(
        y_true, y_pred, labels=CLASS_LABELS, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS).tolist()

    # Binary anomaly-vs-normal view (the "did a validator catch the anomaly" lens).
    yt = np.array([0 if t == "NORMAL" else 1 for t in y_true])
    yp = np.array([0 if p == "NORMAL" else 1 for p in y_pred])
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    binary = {
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
        "false_positive_rate": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }

    return {
        "evaluation_type": "deterministic_validator_layer",
        "design_contract": "high precision, defer low-confidence to learned detectors",
        "total_events": len(rows),
        "per_class": {
            c: {
                "precision": round(report_dict[c]["precision"], 4),
                "recall": round(report_dict[c]["recall"], 4),
                "f1": round(report_dict[c]["f1-score"], 4),
                "support": int(report_dict[c]["support"]),
            }
            for c in CLASS_LABELS
        },
        "macro_f1": round(report_dict["macro avg"]["f1-score"], 4),
        "weighted_f1": round(report_dict["weighted avg"]["f1-score"], 4),
        "anomaly_vs_normal": binary,
        "confusion_matrix": {"labels": CLASS_LABELS, "matrix": cm},
        "validator_provenance": dict(fired_by.most_common()),
    }


def print_report(r: dict[str, Any]) -> None:
    """Print validator precision, recall, and the validator responsible for each match."""

    print("\n" + "=" * 66)
    print("  DETERMINISTIC VALIDATOR LAYER — honest precision/recall")
    print("=" * 66)
    print(f"  Events: {r['total_events']}   macro-F1={r['macro_f1']:.4f}   "
          f"weighted-F1={r['weighted_f1']:.4f}")
    print(f"\n  {'Class':<28}{'Prec':>8}{'Rec':>8}{'F1':>8}{'Support':>9}")
    print("  " + "-" * 60)
    for c, v in r["per_class"].items():
        print(f"  {c:<28}{v['precision']:>8.4f}{v['recall']:>8.4f}{v['f1']:>8.4f}{v['support']:>9}")
    b = r["anomaly_vs_normal"]
    print(f"\n  Anomaly-vs-NORMAL: precision={b['precision']:.4f}  recall={b['recall']:.4f}  "
          f"FPR={b['false_positive_rate']:.4f}")
    print(f"    (tp={b['tp']} fp={b['fp']} fn={b['fn']} tn={b['tn']})")
    print("\n  What fired (provenance):")
    for v, n in r["validator_provenance"].items():
        print(f"    {v:<34} {n}")
    print("\n  Note: any recall gap (esp. CONTEXT_POISONING) is the honest motivation")
    print("  for the learned content detector — see evaluation/evaluate_poisoning.py")
    print("=" * 66)


def main() -> int:
    """Run the validator evaluation from CLI paths and persist its JSON report."""

    ap = argparse.ArgumentParser(description="Validator-layer evaluation")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--output", default=REPORT_OUT)
    args = ap.parse_args()

    report = evaluate(args.data)
    print_report(report)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Report saved: %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
