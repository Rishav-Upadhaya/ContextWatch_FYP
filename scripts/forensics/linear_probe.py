#!/usr/bin/env python3
"""
Dataset leakage gate — the honesty guardrail for ContextWatch.

A dataset that a *linear* bag-of-words model can classify near-perfectly is
trivially separable: the label is encoded in surface tokens, not behaviour.
If that happens, any deep-model metric on it is meaningless (it measures
template recognition, not anomaly detection).

This script measures separability and structural leakage, and fails (exit 1)
when the data is too easy — so it can run in CI before training.

Checks
------
1. Linear probe: binary bag-of-words + LogisticRegression F1 on the test split.
   PASS when F1 < --max-linear-f1 (default 0.95).
2. Class-exclusive tokens: tokens that appear in >=90% of one class and <=2%
   of every other class (i.e. near-perfect "tells"). PASS when there are none.
3. Grouped-split integrity: no session_id appears in more than one split.
   PASS when overlap is empty (only checked if samples carry session_id).

Usage
-----
    uv run python scripts/forensics/linear_probe.py --data-dir data/synthetic
    uv run python scripts/forensics/linear_probe.py --data-dir data/synthetic --json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load_split(path: Path) -> list[dict]:
    """Load one required JSONL split, failing clearly when it is absent."""

    if not path.exists():
        raise FileNotFoundError(f"Split not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _session_of(sample: dict) -> str | None:
    if "session_id" in sample and sample["session_id"]:
        return str(sample["session_id"])
    raw = sample.get("raw_log")
    if isinstance(raw, dict):
        sid = raw.get("session_id") or raw.get("sessionId")
        if sid:
            return str(sid)
    return None


def linear_probe(train: list[dict], test: list[dict]) -> dict:
    """Measure whether simple token models can classify the held-out split too easily."""

    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.tree import DecisionTreeClassifier

    Xtr = [r["text"] for r in train]
    ytr = [r["label"] for r in train]
    Xte = [r["text"] for r in test]
    yte = [r["label"] for r in test]

    vec = CountVectorizer(token_pattern=r"[^\s]+", binary=True, min_df=2)
    Atr = vec.fit_transform(Xtr)
    Ate = vec.transform(Xte)

    lr = LogisticRegression(max_iter=2000)
    lr.fit(Atr, ytr)
    pred = lr.predict(Ate)

    dt = DecisionTreeClassifier(max_depth=5, random_state=0)
    dt.fit(Atr, ytr)
    pred_dt = dt.predict(Ate)

    return {
        "vocab_size": len(vec.vocabulary_),
        "lr_f1_weighted": round(float(f1_score(yte, pred, average="weighted")), 4),
        "lr_accuracy": round(float(accuracy_score(yte, pred)), 4),
        "tree_depth5_f1_weighted": round(float(f1_score(yte, pred_dt, average="weighted")), 4),
    }


def class_exclusive_tokens(train: list[dict], within=0.90, elsewhere=0.02) -> dict[str, list[str]]:
    """Find tokens that act as near-exclusive label tells in the training split."""

    sizes: Counter = Counter()
    tok_class: dict[str, Counter] = defaultdict(Counter)
    for r in train:
        lab = r["label_name"]
        sizes[lab] += 1
        for tok in set(r["text"].split()):
            tok_class[tok][lab] += 1

    out: dict[str, list[str]] = {}
    for lab in sizes:
        tells = []
        for tok, by in tok_class.items():
            cnt = by.get(lab, 0)
            if cnt / sizes[lab] < within:
                continue
            other_max = max((by.get(o, 0) / sizes[o] for o in sizes if o != lab), default=0.0)
            if other_max <= elsewhere:
                tells.append(tok)
        if tells:
            out[lab] = sorted(tells)
    return out


def split_overlap(splits: dict[str, list[dict]]) -> dict:
    """Check that a session identifier does not appear in more than one split."""

    sess: dict[str, set] = {}
    have = True
    for name, rows in splits.items():
        s = set()
        for r in rows:
            sid = _session_of(r)
            if sid is None:
                have = False
            else:
                s.add(sid)
        sess[name] = s
    if not have or not any(sess.values()):
        return {"checked": False, "overlap_train_test": 0, "overlap_train_val": 0}
    return {
        "checked": True,
        "overlap_train_test": len(sess["train"] & sess["test"]),
        "overlap_train_val": len(sess["train"] & sess.get("val", set())),
    }


def main() -> int:
    """Run leakage checks, print or emit their report, and return a CI-friendly status."""

    ap = argparse.ArgumentParser(description="ContextWatch dataset leakage gate")
    ap.add_argument("--data-dir", default="data/synthetic")
    ap.add_argument("--max-linear-f1", type=float, default=0.95,
                    help="Fail if a linear bag-of-words model exceeds this weighted F1 on test.")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON only.")
    args = ap.parse_args()

    d = Path(args.data_dir)
    train = load_split(d / "train.jsonl")
    val = load_split(d / "val.jsonl") if (d / "val.jsonl").exists() else []
    test = load_split(d / "test.jsonl")

    probe = linear_probe(train, test)
    tells = class_exclusive_tokens(train)
    overlap = split_overlap({"train": train, "val": val, "test": test})

    failures = []
    if probe["lr_f1_weighted"] > args.max_linear_f1:
        failures.append(
            f"linear-probe F1 {probe['lr_f1_weighted']} > {args.max_linear_f1} "
            "(dataset is trivially separable / leaking labels)"
        )
    if tells:
        failures.append(f"class-exclusive 'tell' tokens present for: {list(tells)}")
    if overlap.get("checked") and (overlap["overlap_train_test"] or overlap["overlap_train_val"]):
        failures.append(
            f"session leakage across splits: train∩test={overlap['overlap_train_test']}, "
            f"train∩val={overlap['overlap_train_val']}"
        )

    report = {
        "data_dir": str(d),
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "linear_probe": probe,
        "class_exclusive_tokens": tells,
        "grouped_split": overlap,
        "passed": not failures,
        "failures": failures,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=" * 64)
        print("ContextWatch — Dataset Leakage Gate")
        print("=" * 64)
        print(f"  data: {d}  sizes={report['sizes']}")
        print(f"  linear-probe F1 (weighted): {probe['lr_f1_weighted']}  "
              f"acc={probe['lr_accuracy']}  vocab={probe['vocab_size']}")
        print(f"  decision-tree(depth5) F1:   {probe['tree_depth5_f1_weighted']}")
        if tells:
            print("  ⚠ class-exclusive tokens:")
            for lab, toks in tells.items():
                print(f"      [{lab}] {toks[:8]}{' …' if len(toks) > 8 else ''}")
        else:
            print("  ✓ no class-exclusive 'tell' tokens")
        if overlap.get("checked"):
            print(f"  grouped split: train∩test={overlap['overlap_train_test']} "
                  f"train∩val={overlap['overlap_train_val']} sessions")
        else:
            print("  grouped split: not checked (no session_id on samples)")
        print("-" * 64)
        if failures:
            print("  RESULT: ❌ FAIL")
            for f in failures:
                print(f"    - {f}")
        else:
            print(f"  RESULT: ✅ PASS (linear F1 {probe['lr_f1_weighted']} < {args.max_linear_f1})")
        print("=" * 64)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
