"""
ClassifierService: Singleton service that holds the loaded model in memory
and orchestrates the full inference pipeline for a single log.

Pipeline:
    raw_log (dict) → normalizer → canonical text → logbert.predict()
                  → {class, confidence, class_probs, embedding}
                  → ready to persist to DB

Design: Singleton pattern — model loads once at startup, reused for all requests.
        This avoids reloading 400MB+ weights on every request.
"""

from __future__ import annotations

import logging
from datetime import datetime
from functools import lru_cache
from typing import Any

from contextwatch.core.knowledge_graph import KnowledgeGraphBuilder
from contextwatch.core.config import settings
from contextwatch.core.validators import ProtocolValidators
from contextwatch.core.normalizer import LogNormalizer, extract_session_id
from contextwatch.ml.logbert import LogBERTAdapter
from contextwatch.ml.poison_detector import ContentPoisonDetector
from contextwatch.ml.data_flow_detector import score_data_flow
from contextwatch.ml.sequence_detector import SequenceAnomalyDetector, event_template

__all__ = ["ClassifierService", "ClassifierNotReadyError", "get_classifier"]

logger = logging.getLogger(__name__)

CLASS_LABELS = [
	"NORMAL",
	"TOOL_HALLUCINATION",
	"CONTEXT_POISONING",
	"DELEGATION_CHAIN_FAILURE",
	"REGISTRY_OVERFLOW",
]



class ClassifierNotReadyError(Exception):
	"""Raised when inference is attempted before model is loaded."""
	pass


class ClassifierService:
	"""
	Manages model lifecycle and exposes a single classify() method.

	Attributes:
		adapter: LogBERTAdapter (None until load() is called)
		normalizer: LogNormalizer instance
		is_loaded: bool
	"""

	def __init__(self) -> None:
		"""Initialize the classifier service."""
		self.adapter: LogBERTAdapter | None = None
		self.normalizer = LogNormalizer()
		self.is_loaded = False
		self.kg_builder = KnowledgeGraphBuilder()
		self.validators = ProtocolValidators(max_sessions=settings.SESSION_TRACKER_MAX_SESSIONS)
		self.poison_detector: ContentPoisonDetector | None = None
		self.sequence_detector: SequenceAnomalyDetector | None = None
		self.total_classified = 0
		self.rule_engine_hits = 0

	def load(self) -> None:
		"""
		Load the LogBERT adapter from disk.
		Called once at FastAPI startup via lifespan event.
		Logs the parameter summary after loading.
		"""
		logger.info(f"Loading base model: {settings.MODEL_BASE_NAME}")
		self.adapter = LogBERTAdapter.from_pretrained(
			settings.MODEL_BASE_NAME,
			device="cpu"  # API inference always on CPU for portability
		)
		self.adapter.apply_lora(
			r=settings.LORA_RANK,
			alpha=settings.LORA_ALPHA,
		)
		self.adapter.load_adapter(settings.LORA_ADAPTER_PATH)
		self.adapter.model.eval()

		# Optional learned content-poisoning detector. Missing artifact = disabled.
		if settings.POISON_DETECTOR_ENABLED:
			try:
				self.poison_detector = ContentPoisonDetector.load(settings.POISON_DETECTOR_PATH)
				logger.info("Loaded content-poisoning detector from %s", settings.POISON_DETECTOR_PATH)
			except (FileNotFoundError, OSError) as exc:
				logger.warning("Content-poisoning detector unavailable (%s) — skipping.", exc)
				self.poison_detector = None

		# Optional session-level sequence detector. Missing artifact = disabled.
		if settings.SEQUENCE_DETECTOR_ENABLED:
			try:
				self.sequence_detector = SequenceAnomalyDetector.load(settings.SEQUENCE_DETECTOR_PATH)
				logger.info("Loaded session sequence detector from %s", settings.SEQUENCE_DETECTOR_PATH)
			except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
				logger.warning("Session sequence detector unavailable (%s) — skipping.", exc)
				self.sequence_detector = None

		self.is_loaded = True
		self.adapter.print_parameter_summary()
		logger.info("✅ ClassifierService ready")

	@staticmethod
	def _extract_content(raw_log: dict) -> str:
		"""Extract bounded scalar content from nested tool arguments."""
		params = raw_log.get("params", {}) if isinstance(raw_log.get("params"), dict) else {}
		args = params.get("arguments", params.get("input", {}))
		parts: list[str] = []

		def visit(value: Any, depth: int = 0) -> None:
			if depth > 4 or len(parts) >= 128:
				return
			if isinstance(value, dict):
				for child in value.values():
					visit(child, depth + 1)
			elif isinstance(value, list):
				for child in value:
					visit(child, depth + 1)
			elif isinstance(value, (str, int, float)):
				parts.append(str(value)[:512])

		visit(args)
		return " ".join(parts)[:8_192]

	def score_session(self, events: list[dict]) -> dict:
		"""Score a buffered sequence of a session's raw events for anomaly.

		Self-supervised: the detector was trained on NORMAL sessions only, so it
		flags sequences that deviate from learned normal behaviour — including
		anomaly types it never saw. Request-scoped (the caller supplies the whole
		buffer), so it is stateless and safe across workers/restarts.

		Returns aggregate surprise scores + a per-event breakdown, or a disabled
		marker if the detector artifact was not available at startup.
		"""
		data_flow = score_data_flow(events)
		if self.sequence_detector is None:
			if data_flow["available"]:
				return {
					"available": True,
					"n_events": len(events),
					"is_anomaly": data_flow["is_anomaly"],
					"score": data_flow["score"],
					"score_kind": data_flow["score_kind"],
					"decision_sources": ["instrumented_data_flow_rule"],
					"data_flow": data_flow,
				}
			return {"available": False, "reason": "sequence detector not loaded", "data_flow": data_flow}
		templates = [event_template(e, mode=self.sequence_detector.template_mode) for e in events if isinstance(e, dict)]
		result = self.sequence_detector.explain(templates)
		decision_sources = ["sequence_model"]
		probability = self.sequence_detector.calibrated_probability(result["mean_nll"])
		if probability is not None:
			result["anomaly_probability"] = probability
		if data_flow["available"] and data_flow["is_anomaly"]:
			result["is_anomaly"] = True
			decision_sources.append("instrumented_data_flow_rule")
		result.update({"available": True, "template_mode": self.sequence_detector.template_mode,
					   "score_kind": "calibrated_anomaly_probability" if probability is not None else "mean_nll_anomaly_score", "decision_sources": decision_sources,
					   "data_flow": data_flow})
		return result

	def classify(self, raw_log: dict) -> dict:
		"""
		Full pipeline: raw dict → normalized text → classification result.

		Args:
			raw_log: Raw MCP or A2A log as dict

		Returns:
			Dict with keys:
				- normalized_text (str)
				- source_system (str): 'MCP' or 'A2A'
				- anomaly_class (str): one of 5 class names
				- confidence (float): max probability
				- class_probs (dict): {class_name: prob, ...}
				- embedding (list[float]): 128-dim vector

		Raises:
			ClassifierNotReadyError: if load() hasn't been called
			NormalizationError: if the log cannot be parsed
		"""
		if not self.is_loaded:
			raise ClassifierNotReadyError("Model not loaded. Call load() first.")

		normalized_text, source_system = self.normalizer.normalize(raw_log)
		session_id = extract_session_id(raw_log)

		method = raw_log.get("method", "") if isinstance(raw_log, dict) else ""

		match = self.validators.validate(raw_log, normalized_text, session_id)
		if match:
			self.rule_engine_hits += 1
			n_classes = len(CLASS_LABELS)
			remainder = (1.0 - match.confidence) / (n_classes - 1)
			class_probs = {cls: remainder for cls in CLASS_LABELS}
			class_probs[match.anomaly_class] = match.confidence
			return {
				"normalized_text": normalized_text,
				"source_system": source_system,
				"anomaly_class": match.anomaly_class,
				"confidence": match.confidence,
				"class_probs": class_probs,
				"embedding": self.adapter.get_embedding(normalized_text),
				"classified_by": match.to_dict()["classified_by"],
				"rule_name": match.validator,
				"score_kind": "rule_confidence",
			}

		if self.poison_detector is not None and method in ("tools/call", "resources/read", "prompts/get"):
			content = self._extract_content(raw_log)
			if content.strip():
				proba = self.poison_detector.predict_proba([content])[0]
				if proba >= settings.POISON_THRESHOLD:
					n_classes = len(CLASS_LABELS)
					remainder = (1.0 - proba) / (n_classes - 1)
					class_probs = {cls: remainder for cls in CLASS_LABELS}
					class_probs["CONTEXT_POISONING"] = proba
					return {
						"normalized_text": normalized_text,
						"source_system": source_system,
						"anomaly_class": "CONTEXT_POISONING",
						"confidence": float(proba),
						"class_probs": class_probs,
						"embedding": self.adapter.get_embedding(normalized_text),
						"classified_by": "ml_content",
						"rule_name": "ml:content_poison",
						"score_kind": "content_model_probability",
					}

		results = self.adapter.predict([normalized_text])
		result = results[0]
		return {
			"normalized_text": normalized_text,
			"source_system": source_system,
			"anomaly_class": result["class"],
			"confidence": result["confidence"],
			"class_probs": result["class_probs"],
			"embedding": result["embedding"],
			"classified_by": "logbert",
			"rule_name": None,
			"score_kind": "uncalibrated_softmax_max",
		}

	def health(self) -> dict:
		"""Return health status for the /health endpoint."""
		return {
			"model_loaded": self.is_loaded,
			"base_model": settings.MODEL_BASE_NAME if self.is_loaded else None,
			"adapter_path": settings.LORA_ADAPTER_PATH if self.is_loaded else None,
		}

	async def classify_and_persist(
		self,
		pg_log_id: str,
		session_id: str,
		result: dict[str, Any],
		timestamp: datetime | None = None,
	) -> None:
		"""Write an already-computed classification result to Neo4j."""
		try:
			previous_log_id = await self.kg_builder.get_session_previous_log(session_id)
			await self.kg_builder.add_log(
				pg_log_id=pg_log_id,
				session_id=session_id,
				anomaly_class=result["anomaly_class"],
				confidence=result["confidence"],
				normalized_text=result["normalized_text"],
				source_system=result["source_system"],
				timestamp=timestamp,
				previous_log_id=previous_log_id,
			)
		except Exception as exc:
			logger.warning("KG persist failed: %s", exc)

# Module-level singleton — imported by routes
@lru_cache(maxsize=1)
def get_classifier() -> ClassifierService:
	"""FastAPI dependency: returns the singleton ClassifierService."""
	return ClassifierService()
