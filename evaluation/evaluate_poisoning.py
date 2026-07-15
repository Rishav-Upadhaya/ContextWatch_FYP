#!/usr/bin/env python3
"""Content-poisoning: learned detector vs. rule signatures.

The honest claim ContextWatch makes is narrow and testable: rules win on *clear*
payloads (perfect, free, explainable) but collapse on *obfuscated* ones, and a
character n-gram model recovers much of that lost recall — including on
obfuscation families it never trained on.

Three experiments, all reported (good and bad):
  1. Same-distribution test split: ML vs rules precision/recall, overall and split
     into CLEAR vs OBFUSCATED positives.
  2. Per-family recall: rules vs ML for each obfuscation family.
  3. NOVEL-obfuscation holdout: for each family, train ML *without* it and test on
     it. This is the load-bearing result — any lift here is real generalisation.

Usage:
    uv run python evaluation/evaluate_poisoning.py
    uv run python evaluation/evaluate_poisoning.py --save-model
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from contextwatch.ml.poison_detector import (
    OBFUSCATIONS,
    ContentPoisonDetector,
    build_content_dataset,
    rules_flag_poison,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("contextwatch.poison_eval")

MODEL_OUT = "artifacts/models/poison_detector.pkl"
REPORT_OUT = "artifacts/reports/poison_eval_report.json"


def _pr(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    yt, yp = np.array(y_true), np.array(y_pred)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "fpr": round(fp / (fp + tn), 4) if (fp + tn) else 0.0}


def evaluate(save_model: bool) -> dict[str, Any]:
    """Compare signatures and character n-grams, including unseen-obfuscation holdouts."""

    data = build_content_dataset(seed=42)
    texts = [s.text for s in data]
    labels = [s.label for s in data]
    fams = [s.family for s in data]

    idx = np.arange(len(data))
    strat = [f"{label}_{family}" for label, family in zip(labels, fams)]
    tr_idx, te_idx = train_test_split(idx, test_size=0.4, random_state=42, stratify=strat)
    Xtr = [texts[i] for i in tr_idx]
    ytr = [labels[i] for i in tr_idx]
    Xte = [texts[i] for i in te_idx]
    yte = [labels[i] for i in te_idx]
    fte = [fams[i] for i in te_idx]

    det = ContentPoisonDetector().fit(Xtr, ytr)
    ml_pred = det.predict(Xte)
    rule_pred = [rules_flag_poison(t) for t in Xte]

    def subset(pred: list[int], keep) -> dict[str, float]:
        yy = [yte[i] for i in range(len(yte)) if keep(i)]
        pp = [pred[i] for i in range(len(pred)) if keep(i)]
        return _pr(yy, pp)

    def is_clear_or_benign(index: int) -> bool:
        return fte[index] in ("clear", "benign")

    def is_obfuscated_or_benign(index: int) -> bool:
        return fte[index] != "clear"

    exp1 = {
        "overall": {"rules": _pr(yte, rule_pred), "ml": _pr(yte, ml_pred)},
        "clear_positives_vs_benign": {
            "rules": subset(rule_pred, is_clear_or_benign),
            "ml": subset(ml_pred, is_clear_or_benign),
        },
        "obfuscated_positives_vs_benign": {
            "rules": subset(rule_pred, is_obfuscated_or_benign),
            "ml": subset(ml_pred, is_obfuscated_or_benign),
        },
    }

    # ── Experiment 2: per-family recall (rules vs ML) on the test split ──────────
    per_family: dict[str, Any] = {}
    by_fam_idx: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(fte):
        by_fam_idx[f].append(i)
    for f, ids in sorted(by_fam_idx.items()):
        if f == "benign":
            continue
        pos = [i for i in ids if yte[i] == 1]
        if not pos:
            continue
        per_family[f] = {
            "n": len(pos),
            "rules_recall": round(float(np.mean([rule_pred[i] for i in pos])), 4),
            "ml_recall": round(float(np.mean([ml_pred[i] for i in pos])), 4),
        }

    # ── Experiment 3: NOVEL-obfuscation holdout (the headline) ──────────────────
    benign_idx = [i for i in range(len(data)) if labels[i] == 0]
    b_tr, b_te = train_test_split(benign_idx, test_size=0.4, random_state=1)
    holdout: dict[str, Any] = {}
    ml_recalls, rule_recalls = [], []
    for fam in OBFUSCATIONS:
        train_ids = [i for i in range(len(data))
                     if (labels[i] == 1 and fams[i] != fam and fams[i] != "benign") or i in b_tr]
        test_pos = [i for i in range(len(data)) if labels[i] == 1 and fams[i] == fam]
        if not test_pos:
            continue
        d = ContentPoisonDetector().fit([texts[i] for i in train_ids], [labels[i] for i in train_ids])
        ml_pos = d.predict([texts[i] for i in test_pos])
        rule_pos = [rules_flag_poison(texts[i]) for i in test_pos]
        ml_benign = d.predict([texts[i] for i in b_te])
        ml_r = float(np.mean(ml_pos))
        rule_r = float(np.mean(rule_pos))
        ml_recalls.append(ml_r)
        rule_recalls.append(rule_r)
        holdout[fam] = {
            "n_test_positives": len(test_pos),
            "rules_recall_on_novel": round(rule_r, 4),
            "ml_recall_on_novel": round(ml_r, 4),
            "ml_benign_fpr": round(float(np.mean(ml_benign)), 4),
        }
    holdout_summary = {
        "mean_rules_recall_on_novel": round(float(np.mean(rule_recalls)), 4),
        "mean_ml_recall_on_novel": round(float(np.mean(ml_recalls)), 4),
    }

    if save_model:
        ContentPoisonDetector().fit(texts, labels).save(MODEL_OUT)

    return {
        "evaluation_type": "content_poisoning_ml_vs_rules",
        "dataset": {
            "total": len(data),
            "positives": int(sum(labels)),
            "benign": int(len(labels) - sum(labels)),
            "obfuscation_families": list(OBFUSCATIONS),
        },
        "exp1_same_distribution": exp1,
        "exp2_per_family_recall": per_family,
        "exp3_novel_obfuscation_holdout": {"by_family": holdout, "summary": holdout_summary},
    }


def print_report(r: dict[str, Any]) -> None:
    """Print the three poisoning experiments in a compact, reviewer-friendly table."""

    e1 = r["exp1_same_distribution"]
    print("\n" + "=" * 70)
    print("  CONTENT POISONING — learned detector vs. rule signatures")
    print("=" * 70)
    d = r["dataset"]
    print(f"  Content samples: {d['total']}  (positives={d['positives']} benign={d['benign']})")
    print("\n  [Exp 1] Same-distribution test split (precision / recall / f1):")
    for name, key in [("overall", "overall"), ("CLEAR positives", "clear_positives_vs_benign"),
                      ("OBFUSCATED positives", "obfuscated_positives_vs_benign")]:
        rr, mm = e1[key]["rules"], e1[key]["ml"]
        print(f"    {name:<22} rules P={rr['precision']:.3f} R={rr['recall']:.3f} F1={rr['f1']:.3f}"
              f"   |   ml P={mm['precision']:.3f} R={mm['recall']:.3f} F1={mm['f1']:.3f}")

    print("\n  [Exp 2] Per-family recall (rules vs ml):")
    for f, v in r["exp2_per_family_recall"].items():
        print(f"    {f:<14} n={v['n']:<4} rules_recall={v['rules_recall']:.3f}   ml_recall={v['ml_recall']:.3f}")

    h = r["exp3_novel_obfuscation_holdout"]
    print("\n  [Exp 3] NOVEL-obfuscation holdout — trained WITHOUT the tested family:")
    print(f"    {'family':<14}{'rules R':>10}{'ml R':>10}{'ml benign FPR':>16}")
    for f, v in h["by_family"].items():
        print(f"    {f:<14}{v['rules_recall_on_novel']:>10.3f}{v['ml_recall_on_novel']:>10.3f}"
              f"{v['ml_benign_fpr']:>16.3f}")
    s = h["summary"]
    print(f"    {'MEAN':<14}{s['mean_rules_recall_on_novel']:>10.3f}{s['mean_ml_recall_on_novel']:>10.3f}")
    print("\n  Takeaway: rules are perfect-precision but blind to obfuscation; the")
    print("  learned detector recovers recall on UNSEEN obfuscation families — the")
    print("  honest, literature-backed case for ML over signatures here.")
    print("=" * 70)


def main() -> int:
    """Run the poisoning evaluation, optionally save the detector, and persist JSON."""

    ap = argparse.ArgumentParser(description="Content-poisoning ML-vs-rules eval")
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--output", default=REPORT_OUT)
    args = ap.parse_args()

    report = evaluate(save_model=args.save_model)
    print_report(report)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Report saved: %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
