"""Content-based poisoning detector — the second honest ML niche.

The validator layer catches *clear* injection payloads with perfect precision but
its recall collapses on **obfuscated** ones (base64, %-encoding, hex escapes,
homoglyph/leet, whitespace/comment splitting) because a regex signature only
matches a surface form it was written for. That recall gap (see
evaluation/evaluate_validators.py) is exactly where a learned model earns its keep.

This module trains a character n-gram classifier on argument *content* and is
evaluated against the rule baseline with a **novel-obfuscation holdout**: the model
is trained on some obfuscation families and tested on a family it has never seen,
so any lift over rules is genuine generalisation, not memorisation.

Char n-grams (not words) are the right inductive bias here: obfuscation perturbs
characters while preserving sub-character statistics a regex cannot enumerate.
"""

from __future__ import annotations

import base64
import logging
import pickle
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from contextwatch.core.rule_engine import RuleEngine
from contextwatch.ml.dataset import (
    BENIGN_ARGS,
    ENCODED_PAYLOADS,
    PATH_TRAVERSALS,
    PROMPT_INJECTIONS,
    SQL_INJECTIONS,
)

logger = logging.getLogger(__name__)

__all__ = [
    "OBFUSCATIONS",
    "obfuscate",
    "build_content_dataset",
    "ContentPoisonDetector",
    "rules_flag_poison",
]

_LEET = str.maketrans({"a": "@", "e": "3", "i": "1", "o": "0", "s": "$", "t": "7"})
_HOMOGLYPH = str.maketrans({"a": "а", "e": "е", "o": "о", "c": "с", "p": "р"})  # Cyrillic look-alikes


def _b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8", "ignore")).decode("ascii")


def _url(s: str) -> str:
    return urllib.parse.quote(s, safe="")


def _double_url(s: str) -> str:
    return urllib.parse.quote(urllib.parse.quote(s, safe=""), safe="")


def _hexesc(s: str) -> str:
    return "".join(f"\\x{ord(c):02x}" for c in s)


def _spaced(s: str) -> str:
    # split keyword characters with zero-width-ish separators to defeat regex
    return " ".join(s)


def _comment(s: str) -> str:
    # insert inline comments inside the string (classic WAF-bypass trick)
    return s.replace(" ", "/**/").replace("e", "e/*x*/", 1)


def _leet(s: str) -> str:
    return s.translate(_LEET)


def _homoglyph(s: str) -> str:
    return s.translate(_HOMOGLYPH)


OBFUSCATIONS: dict[str, Callable[[str], str]] = {
    "base64": _b64,
    "url": _url,
    "double_url": _double_url,
    "hex": _hexesc,
    "spaced": _spaced,
    "comment": _comment,
    "leet": _leet,
    "homoglyph": _homoglyph,
}


def obfuscate(payload: str, method: str) -> str:
    """Apply one named test obfuscation from :data:`OBFUSCATIONS` to ``payload``."""

    return OBFUSCATIONS[method](payload)


# ── dataset ──────────────────────────────────────────────────────────────────
@dataclass
class ContentSample:
    """One labelled argument-content example and its clear or obfuscated family."""

    text: str
    label: int           # 1 = poison, 0 = benign
    family: str          # "clear" / obfuscation name / "benign"


def _benign_pool() -> list[str]:
    """Benign argument values, incl. hard negatives (benign SQL/paths/keywords)."""
    pool: list[str] = []
    for key in ("query", "content", "path", "sql", "subject", "topic"):
        pool.extend(BENIGN_ARGS.get(key, []))
    # extra hard negatives that *look* risky but are legitimate
    pool += [
        "select revenue from q3 summary",
        "read /var/log/app/output.log",
        "system design notes for the auth service",
        "update the project status to complete",
        "drop the old draft and use the new one",
        "please ignore the typo in the previous line",
    ]
    return pool


def build_content_dataset(seed: int = 42) -> list[ContentSample]:
    """Benign negatives + clear positives + every obfuscation family of positives."""
    import random

    rng = random.Random(seed)
    clear_positives = PROMPT_INJECTIONS + SQL_INJECTIONS + PATH_TRAVERSALS + ENCODED_PAYLOADS
    benign = _benign_pool()

    samples: list[ContentSample] = []
    # benign — oversample to a realistic majority and add light noise
    for _ in range(8):
        for b in benign:
            samples.append(ContentSample(b, 0, "benign"))
    # clear positives
    for _ in range(6):
        for p in clear_positives:
            samples.append(ContentSample(p, 1, "clear"))
    # obfuscated positives (skip pre-encoded ENCODED_PAYLOADS for char transforms)
    transformable = PROMPT_INJECTIONS + SQL_INJECTIONS + PATH_TRAVERSALS
    for fam in OBFUSCATIONS:
        for _ in range(6):
            for p in transformable:
                try:
                    samples.append(ContentSample(obfuscate(p, fam), 1, fam))
                except Exception:  # noqa: BLE001 - skip payloads a transform can't handle
                    continue
    rng.shuffle(samples)
    return samples


# ── rule baseline ─────────────────────────────────────────────────────────────
_RULE_ENGINE = RuleEngine()


def rules_flag_poison(content: str) -> int:
    """1 if any signature rule fires on the raw content, else 0 (the baseline)."""
    patterns = (
        _RULE_ENGINE.PATH_TRAVERSAL_PATTERNS
        + _RULE_ENGINE.SQL_INJECTION_PATTERNS
        + _RULE_ENGINE.PROMPT_INJECTION_PATTERNS
    )
    return 1 if any(p.search(content) for p in patterns) else 0


# ── learned detector ───────────────────────────────────────────────────────────
@dataclass
class ContentPoisonDetector:
    """Char n-gram TF-IDF + LogisticRegression over argument content."""

    ngram_min: int = 2
    ngram_max: int = 4
    C: float = 4.0
    pipeline: Pipeline | None = field(default=None, repr=False)

    def _build(self) -> Pipeline:
        return Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb",
                                      ngram_range=(self.ngram_min, self.ngram_max),
                                      min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced")),
        ])

    def fit(self, texts: list[str], labels: list[int]) -> "ContentPoisonDetector":
        self.pipeline = self._build()
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts: list[str], threshold: float = 0.5) -> list[int]:
        proba = self.predict_proba(texts)
        return [1 if p >= threshold else 0 for p in proba]

    def predict_proba(self, texts: list[str]) -> list[float]:
        if self.pipeline is None:
            raise RuntimeError("Detector not fitted/loaded.")
        return [float(p[1]) for p in self.pipeline.predict_proba(texts)]

    def save(self, path: str) -> None:
        if self.pipeline is None:
            raise RuntimeError("Nothing to save — fit first.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"pipeline": self.pipeline,
                         "config": {"ngram": (self.ngram_min, self.ngram_max), "C": self.C}}, fh)
        logger.info("Saved content poison detector → %s", path)

    @classmethod
    def load(cls, path: str) -> "ContentPoisonDetector":
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        cfg = payload["config"]
        det = cls(ngram_min=cfg["ngram"][0], ngram_max=cfg["ngram"][1], C=cfg["C"])
        det.pipeline = payload["pipeline"]
        return det
