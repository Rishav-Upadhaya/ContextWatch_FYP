#!/usr/bin/env python3
"""Run every honest evaluation and emit one consolidated report card.

ContextWatch's defensible story is a *division of labour* across three detectors,
each measured on its own honest terms (docs/REBUILD_PLAN.md §8b):

  1. Deterministic validators     — own per-line protocol violations (high P/R)
  2. Session self-supervised LSTM — catch novel, sequence-level anomalies
  3. Learned content detector     — beat rules on obfuscated poisoning

This script runs all three and prints a single summary table, plus writes a
combined JSON. It is the one command to regenerate the numbers cited anywhere.

Usage:
    uv run python evaluation/run_all.py
    uv run python evaluation/run_all.py --seeds 5 --save-models
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from evaluation.evaluate_poisoning import evaluate as eval_poison
from evaluation.evaluate_real_mcphunt import evaluate as eval_mcphunt
from evaluation.evaluate_sequence import evaluate as eval_sequence
from evaluation.evaluate_validators import evaluate as eval_validators

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

COMBINED_OUT = "artifacts/reports/honest_eval_report.json"
VALIDATOR_DATA = "data/synthetic/test.jsonl"


def main() -> int:
    """Run component evaluations, include MCPHunt when available, and write one JSON card."""

    ap = argparse.ArgumentParser(description="Run all honest evaluations")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--save-models", action="store_true")
    ap.add_argument("--output", default=COMBINED_OUT)
    ap.add_argument("--mcphunt-data", default="data/real/mcphunt/all.jsonl")
    args = ap.parse_args()

    print("Running validator-layer evaluation ...")
    validators = eval_validators(VALIDATOR_DATA)
    print("Running session self-supervised evaluation ...")
    sequence = eval_sequence(seeds=args.seeds, save_model=args.save_models)
    print("Running content-poisoning evaluation ...")
    poison = eval_poison(save_model=args.save_models)
    mcphunt_path = Path(args.mcphunt_data)
    if mcphunt_path.exists():
        print("Running group-disjoint MCPHunt evaluation ...")
        mcphunt = eval_mcphunt(str(mcphunt_path), model_output="artifacts/models/mcphunt_sequence_detector.pt" if args.save_models else None)
    else:
        mcphunt = {"available": False, "reason": f"MCPHunt data not found: {mcphunt_path}"}

    combined = {
        "report": "contextwatch_honest_eval",
        "components": {
            "deterministic_validators": validators,
            "session_self_supervised": sequence,
            "content_poisoning": poison,
            "mcphunt_session": mcphunt,
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    # ── consolidated report card ────────────────────────────────────────────────
    seq_h = sequence["headline_metrics_over_seeds"]
    val_b = validators["anomaly_vs_normal"]
    cp_h = poison["exp3_novel_obfuscation_holdout"]["summary"]
    cp1 = poison["exp1_same_distribution"]["obfuscated_positives_vs_benign"]

    print("\n" + "=" * 72)
    print("  CONTEXTWATCH — CONSOLIDATED HONEST REPORT CARD")
    print("=" * 72)
    print("\n  1) Deterministic validators (per-line protocol violations)")
    print(f"       anomaly-vs-NORMAL  precision={val_b['precision']:.3f}  "
          f"recall={val_b['recall']:.3f}  FPR={val_b['false_positive_rate']:.3f}")
    print("       per-class F1: " + ", ".join(
        f"{c}={v['f1']:.2f}" for c, v in validators["per_class"].items()))
    print(f"       honest gap: CONTEXT_POISONING recall="
          f"{validators['per_class']['CONTEXT_POISONING']['recall']:.3f} (obfuscation evades signatures)")

    print("\n  2) Session self-supervised LSTM (trained on NORMAL only — all types novel)")
    print(f"       AUROC={seq_h['auroc_mean_nll']['mean']:.4f}±{seq_h['auroc_mean_nll']['ci95']:.4f}   "
          f"AUPRC={seq_h['auprc_mean_nll']['mean']:.4f}±{seq_h['auprc_mean_nll']['ci95']:.4f}")
    base = sequence["baselines"]
    print(f"       beats baselines: OOV AUROC={base['oov_unseen_template']['auroc']:.4f}, "
          f"IsolationForest AUROC={base['isolation_forest_histogram']['auroc']:.4f}")
    probe = sequence["ordering_sensitivity_probe"]
    print(f"       order-sensitivity AUROC={probe['order_detection_auroc']:.4f} "
          f"(OOV/rules blind to order = 0.50)")

    print("\n  3) Learned content detector vs rules (obfuscated poisoning)")
    print(f"       same-dist OBFUSCATED recall: rules={cp1['rules']['recall']:.3f} -> "
          f"ml={cp1['ml']['recall']:.3f}  (precision {cp1['ml']['precision']:.3f})")
    print(f"       NOVEL-obfuscation holdout recall: rules={cp_h['mean_rules_recall_on_novel']:.3f} -> "
          f"ml={cp_h['mean_ml_recall_on_novel']:.3f}")
    print("\n" + "=" * 72)
    print(f"  Combined JSON written to {out}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
