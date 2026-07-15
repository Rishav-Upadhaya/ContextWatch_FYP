"""Session-level self-supervised anomaly detector (DeepLog-style).

This is the *honest ML headline* of ContextWatch (see docs/REBUILD_PLAN.md §8b).

Phase 1 proved that per-line 5-way classification of these MCP/A2A anomalies is
intrinsically a *rules* problem — every class is defined by a real, deterministic
protocol signal a linear model trivially separates. So the deep-learning
contribution moves to where rules genuinely cannot reach: **modelling what a
*normal session* looks like and flagging sessions that deviate**, including
anomaly types the model has *never seen*.

Method (Du et al., 2017, "DeepLog"):
  1. Reduce each event to a low-cardinality **template** (its structural skeleton
     — method/event + status + error-code class — never values, ids, or payloads).
  2. Build the template vocabulary from **NORMAL sessions only**.
  3. Train an LSTM to predict the next template from a sliding window of previous
     templates, on **NORMAL sessions only** (no anomaly labels are ever used).
  4. Score a session by how *surprised* the model is by its events
     (mean negative log-likelihood) and by the DeepLog top-k miss rate.

Because training never sees a single anomaly, **every** anomaly type is novel at
evaluation time — leakage cannot fake this. Structural anomalies (hallucination
error codes, broken delegation chains, registry overflow) produce templates that
never occur in NORMAL traffic and are flagged with high recall; content poisoning
hides inside a *normal-looking* template (the payload is in a stripped value) and
is deliberately left to the content detector — an honest division of labour.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
from sklearn.isotonic import IsotonicRegression

from contextwatch.core.normalizer import MCP_ERROR_CODES

__all__ = [
    "event_template",
    "EventVocab",
    "sessions_from_samples",
    "DeepLogLSTM",
    "SequenceAnomalyDetector",
    "PAD",
    "BOS",
    "UNK",
]

logger = logging.getLogger(__name__)

PAD = "<pad>"
BOS = "<bos>"
UNK = "<unk>"

# Statuses that mean "the call/delegation succeeded" — canonicalised so NORMAL
# events from different generators collapse to the same template.
_HEALTHY_STATUS = {"success", "completed", "ok", "working", "submitted", "done"}
_MCP_CALL_METHODS = {"tools/call", "tools/list", "resources/read", "resources/list",
                     "resources/subscribe", "prompts/get", "prompts/list"}


def _canon_status(status: Any) -> str:
    s = str(status or "unknown").lower()
    return "ok" if s in _HEALTHY_STATUS else s


def _tool_name(raw_log: dict[str, Any]) -> str:
    params = raw_log.get("params")
    name = params.get("name") if isinstance(params, dict) else None
    return re.sub(r"[^a-z0-9_.-]+", "_", str(name or "unknown").lower()).strip("_") or "unknown"


def event_template(raw_log: dict[str, Any], mode: str = "protocol") -> str:
    """Reduce a raw MCP/A2A log to a categorical event template.

    ``protocol`` learns protocol grammar. ``tool`` additionally retains the
    declared tool name; it is appropriate only when the deployed artifact was
    trained with the same mode. Neither mode includes arguments, results, IDs, or
    session identifiers.
    """
    # ── A2A ───────────────────────────────────────────────────────────────────
    if "from_agent" in raw_log or raw_log.get("type") in {
        "task_delegation", "chain_delegate", "task_complete", "subtask_result"
    }:
        err = raw_log.get("error_code")
        if err:
            return f"a2a.deleg.{err}"
        return f"a2a.deleg.{_canon_status(raw_log.get('status'))}"
    if "skills" in raw_log or "capabilities" in raw_log:
        return "a2a.agentcard"
    if isinstance(raw_log.get("task"), dict):
        state = (raw_log["task"].get("status", {}) or {}).get("state", "unknown")
        return f"a2a.task.{state}"
    if isinstance(raw_log.get("event"), dict):
        return f"a2a.event.{raw_log['event'].get('type', 'unknown')}"

    # ── MCP ───────────────────────────────────────────────────────────────────
    error = raw_log.get("error")
    if isinstance(error, dict):
        code = error.get("code")
        label = MCP_ERROR_CODES.get(code, str(code)) if isinstance(code, int) else str(code)
        return f"mcp.err.{label}"

    method = raw_log.get("method", "")
    if "result" in raw_log and not method:
        result = raw_log.get("result") or {}
        if isinstance(result, dict) and "tools" in result:
            return "mcp.resp.tools_list"
        return "mcp.resp.result"
    if method in {"initialize", "initialized"}:
        return "mcp.lifecycle.init"
    if method == "tools/register":
        err = raw_log.get("error_code")
        if err:
            return f"mcp.register.{err}"
        status = str(raw_log.get("status", "")).lower()
        if status and status not in _HEALTHY_STATUS:
            return f"mcp.register.{status}"
        return "mcp.register.ok"
    if method in _MCP_CALL_METHODS:
        if mode == "tool":
            return f"mcp.call.{_tool_name(raw_log)}.{_canon_status(raw_log.get('status'))}"
        return f"mcp.call.{_canon_status(raw_log.get('status'))}"
    if method in {"ping", "shutdown", "exit"}:
        return f"mcp.lifecycle.{method}"
    if method:  # notifications / other methods
        return f"mcp.method.{method}"
    return "mcp.other"


def sessions_from_samples(
    samples: Iterable[dict[str, Any]], template_mode: str = "protocol",
) -> list[dict[str, Any]]:
    """Group flat per-event samples into ordered session sequences.

    Returns a list of ``{session_id, templates, is_anomaly, classes}`` dicts,
    where ``templates`` is the ordered list of event templates and ``is_anomaly``
    is True iff any event in the session is non-NORMAL.
    """
    by_session: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        by_session.setdefault(s["session_id"], []).append(s)

    sessions: list[dict[str, Any]] = []
    for sid, rows in by_session.items():
        # Restore true within-session order (samples are globally shuffled on disk).
        rows = sorted(rows, key=lambda r: r.get("event_index", 0))
        templates = [event_template(r["raw_log"], mode=template_mode) for r in rows]
        classes = [r["label_name"] for r in rows]
        is_anomaly = any(c != "NORMAL" for c in classes)
        sessions.append({
            "session_id": sid,
            "templates": templates,
            "is_anomaly": is_anomaly,
            "classes": classes,
            "template_mode": template_mode,
        })
    return sessions


class EventVocab:
    """Maps event templates to integer ids. Built from NORMAL traffic only."""

    def __init__(self, templates: Iterable[str]) -> None:
        specials = [PAD, BOS, UNK]
        seen = {t for t in templates}
        ordered = specials + sorted(seen - set(specials))
        self.itos: list[str] = ordered
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(ordered)}

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK]

    def encode(self, template: str) -> int:
        return self.stoi.get(template, self.unk_id)

    def to_dict(self) -> dict[str, Any]:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EventVocab":
        vocab = cls.__new__(cls)
        vocab.itos = list(payload["itos"])
        vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
        return vocab


class DeepLogLSTM(nn.Module):
    """Small LSTM that predicts the next event template from a window of previous ones."""

    def __init__(self, vocab_size: int, embed_dim: int = 32, hidden_dim: int = 64,
                 num_layers: int = 1) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """windows: (B, T) int ids → logits (B, vocab) for the next template."""
        emb = self.embed(windows)
        out, _ = self.lstm(emb)
        last = out[:, -1, :]
        return self.head(last)


class SequenceAnomalyDetector:
    """Self-supervised session anomaly detector.

    Train on NORMAL sessions, score any session by its mean next-event surprise.
    """

    def __init__(self, window: int = 5, embed_dim: int = 32, hidden_dim: int = 64,
                 top_k: int = 3, seed: int = 42, template_mode: str = "protocol") -> None:
        if template_mode not in {"protocol", "tool"}:
            raise ValueError("template_mode must be 'protocol' or 'tool'")
        self.window = window
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.top_k = top_k
        self.seed = seed
        self.template_mode = template_mode
        self.vocab: EventVocab | None = None
        self.model: DeepLogLSTM | None = None
        self.threshold: float | None = None  # mean-NLL threshold for binary flag
        self.calibration_x: list[float] | None = None
        self.calibration_y: list[float] | None = None

    # ── window construction ────────────────────────────────────────────────────
    def _session_windows(self, template_ids: list[int]) -> tuple[list[list[int]], list[int]]:
        """Sliding left-padded windows → next-template targets for one session."""
        bos = self.vocab.bos_id
        windows: list[list[int]] = []
        targets: list[int] = []
        for i, tgt in enumerate(template_ids):
            prev = template_ids[max(0, i - self.window):i]
            pad = [bos] * (self.window - len(prev))
            windows.append(pad + prev)
            targets.append(tgt)
        return windows, targets

    # ── training (NORMAL only) ──────────────────────────────────────────────────
    def fit(
        self,
        normal_sessions: list[dict[str, Any]],
        epochs: int = 8,
        batch_size: int = 256,
        lr: float = 1e-2,
        validation_sessions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Train the next-event model on NORMAL session sequences only."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        all_templates = [t for s in normal_sessions for t in s["templates"]]
        self.vocab = EventVocab(all_templates)
        logger.info("Vocab built from NORMAL traffic: %s templates", len(self.vocab))

        windows: list[list[int]] = []
        targets: list[int] = []
        for s in normal_sessions:
            ids = [self.vocab.encode(t) for t in s["templates"]]
            w, y = self._session_windows(ids)
            windows.extend(w)
            targets.extend(y)

        X = torch.tensor(windows, dtype=torch.long)
        Y = torch.tensor(targets, dtype=torch.long)

        self.model = DeepLogLSTM(len(self.vocab), self.embed_dim, self.hidden_dim)
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        n = X.size(0)
        self.model.train()
        history: list[float] = []
        validation_history: list[float] = []
        for epoch in range(epochs):
            self.model.train()
            perm = torch.randperm(n)
            total = 0.0
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                opt.zero_grad()
                logits = self.model(X[idx])
                loss = loss_fn(logits, Y[idx])
                loss.backward()
                opt.step()
                total += float(loss.item()) * idx.size(0)
            mean_loss = total / n
            history.append(mean_loss)
            if validation_sessions:
                validation_loss = float(np.mean([
                    self.score_session(session["templates"])["mean_nll"]
                    for session in validation_sessions
                ]))
                validation_history.append(validation_loss)
                logger.info(
                    "epoch %s/%s  train_nll=%.4f  validation_nll=%.4f",
                    epoch + 1, epochs, mean_loss, validation_loss,
                )
            else:
                logger.info("epoch %s/%s  train_nll=%.4f", epoch + 1, epochs, mean_loss)

        return {
            "windows": n,
            "vocab_size": len(self.vocab),
            "loss_history": history,
            "validation_loss_history": validation_history,
        }

    # ── scoring ─────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def score_session(self, templates: list[str]) -> dict[str, float]:
        """Return surprise metrics for one session (higher = more anomalous)."""
        if self.model is None or self.vocab is None:
            raise RuntimeError("Detector is not trained/loaded.")
        if not templates:
            return {"mean_nll": 0.0, "max_nll": 0.0, "topk_miss_rate": 0.0, "oov_rate": 0.0}

        self.model.eval()
        ids = [self.vocab.encode(t) for t in templates]
        windows, targets = self._session_windows(ids)
        X = torch.tensor(windows, dtype=torch.long)
        logits = self.model(X)
        logprobs = torch.log_softmax(logits, dim=-1)
        tgt = torch.tensor(targets, dtype=torch.long)

        nll = -logprobs[torch.arange(len(targets)), tgt]
        topk = torch.topk(logits, k=min(self.top_k, logits.size(-1)), dim=-1).indices
        miss = (topk != tgt.unsqueeze(1)).all(dim=1).float()
        oov = np.mean([1.0 if self.vocab.encode(t) == self.vocab.unk_id else 0.0 for t in templates])

        return {
            "mean_nll": float(nll.mean().item()),
            "max_nll": float(nll.max().item()),
            "topk_miss_rate": float(miss.mean().item()),
            "oov_rate": float(oov),
        }

    @torch.no_grad()
    def explain(self, templates: list[str]) -> dict[str, Any]:
        """Per-event surprise breakdown for one session (for the API / UI).

        Returns the aggregate scores plus a per-event list of
        ``{index, template, nll, oov, in_topk}`` so a caller can point at *which*
        events drove the anomaly score.
        """
        if self.model is None or self.vocab is None:
            raise RuntimeError("Detector is not trained/loaded.")
        agg = self.score_session(templates)
        per_event: list[dict[str, Any]] = []
        if templates:
            ids = [self.vocab.encode(t) for t in templates]
            windows, targets = self._session_windows(ids)
            logits = self.model(torch.tensor(windows, dtype=torch.long))
            logprobs = torch.log_softmax(logits, dim=-1)
            topk = torch.topk(logits, k=min(self.top_k, logits.size(-1)), dim=-1).indices
            for i, (t, tgt) in enumerate(zip(templates, targets)):
                in_topk = bool((topk[i] == tgt).any().item())
                per_event.append({
                    "index": i,
                    "template": t,
                    "nll": round(float(-logprobs[i, tgt].item()), 4),
                    "oov": self.vocab.encode(t) == self.vocab.unk_id,
                    "in_topk": in_topk,
                })
        is_anomaly = None
        if self.threshold is not None:
            is_anomaly = agg["mean_nll"] > self.threshold
        return {
            **agg,
            "threshold": self.threshold,
            "is_anomaly": is_anomaly,
            "n_events": len(templates),
            "per_event": per_event,
        }

    def score_sessions(self, sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for s in sessions:
            scores = self.score_session(s["templates"])
            out.append({**s, **scores})
        return out

    def calibrate(self, normal_val_sessions: list[dict[str, Any]], percentile: float = 95.0) -> float:
        """Set the binary-flag threshold at a percentile of NORMAL val scores."""
        scores = [self.score_session(s["templates"])["mean_nll"] for s in normal_val_sessions]
        self.threshold = float(np.percentile(scores, percentile)) if scores else 0.0
        return self.threshold

    def fit_probability_calibration(self, scores: list[float] | np.ndarray, labels: list[int] | np.ndarray) -> None:
        """Fit and retain a validation-only isotonic calibration mapping."""
        values = np.asarray(scores, dtype=float)
        targets = np.asarray(labels, dtype=int)
        if len(values) < 2 or len(np.unique(targets)) < 2:
            raise ValueError("Calibration requires both classes and at least two validation scores.")
        calibrator = IsotonicRegression(out_of_bounds="clip").fit(values, targets)
        self.calibration_x = [float(value) for value in calibrator.X_thresholds_]
        self.calibration_y = [float(value) for value in calibrator.y_thresholds_]

    def calibrated_probability(self, score: float) -> float | None:
        """Return a calibrated anomaly probability, if validation calibration exists."""
        if not self.calibration_x or not self.calibration_y:
            return None
        return float(np.interp(score, self.calibration_x, self.calibration_y))

    # ── persistence ─────────────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        if self.model is None or self.vocab is None:
            raise RuntimeError("Nothing to save — train first.")
        payload = {
            "state_dict": self.model.state_dict(),
            "vocab": self.vocab.to_dict(),
            "config": {
                "window": self.window, "embed_dim": self.embed_dim,
                "hidden_dim": self.hidden_dim, "top_k": self.top_k, "seed": self.seed,
                "template_mode": self.template_mode,
            },
            "threshold": self.threshold,
            "calibration": {"x": self.calibration_x, "y": self.calibration_y},
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
        logger.info("Saved sequence detector → %s", path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "SequenceAnomalyDetector":
        payload = torch.load(path, map_location=device, weights_only=True)
        cfg = payload["config"]
        det = cls(window=cfg["window"], embed_dim=cfg["embed_dim"],
                  hidden_dim=cfg["hidden_dim"], top_k=cfg["top_k"], seed=cfg["seed"],
                  template_mode=cfg.get("template_mode", "protocol"))
        det.vocab = EventVocab.from_dict(payload["vocab"])
        det.model = DeepLogLSTM(len(det.vocab), det.embed_dim, det.hidden_dim)
        det.model.load_state_dict(payload["state_dict"])
        det.model.eval()
        det.threshold = payload.get("threshold")
        calibration = payload.get("calibration") or {}
        det.calibration_x = calibration.get("x")
        det.calibration_y = calibration.get("y")
        return det


def load_jsonl(path: str) -> list[dict[str, Any]]:
    """Load a synthetic split as a list of sample dicts."""
    p = Path(path)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
