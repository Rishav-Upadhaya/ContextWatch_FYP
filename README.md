# ContextWatch

ContextWatch evaluates MCP/A2A activity with protocol validators, a content-poisoning detector, and an ordered-session anomaly detector. MCPHunt is the primary real-data benchmark; generated data is retained only for component and regression tests.

## Quick start

1. Copy `.env.example` to `.env` and set non-empty `POSTGRES_PASSWORD`, `NEO4J_PASSWORD`, and a long random `API_KEY`.
2. Start the development profile and run the migrations.

```bash
cp .env.example .env
docker compose --profile dev up --build
```

The Streamlit UI is available at `http://localhost:8501`. The API is on `http://localhost:8000`; every endpoint except `/api/v1/health` requires `X-API-Key: <API_KEY>`. For local Neo4j inspection, open `http://localhost:7474/browser/` (the required HTTP and Bolt ports are localhost-only). Adminer is available only with the development profile at `http://localhost:8080` and is also localhost-only.

For a service-only deployment, use `docker compose --profile prod up --build`. Set explicit `CORS_ALLOW_ORIGINS`; wildcard CORS is rejected at startup.

## MCPHunt workflow

The converter preserves raw arguments, results, source provenance, canary instrumentation, event order, and canonical task IDs. It records hashes in `data/real/mcphunt/manifest.json`, while excluding labels and payload content from the deployed `server.tool.status` sequence templates.

```bash
uv run python training/prepare_mcphunt.py \
  --cache-dir data/real/mcphunt/_raw \
  --output data/real/mcphunt/all.jsonl

uv run python -m evaluation.generate_comprehensive_report \
  --data data/real/mcphunt/all.jsonl \
  --output-dir artifacts/reports/comprehensive_evaluation \
  --seed 42 --epochs 16
```

The evaluation uses canonical-task-disjoint train/validation/test groups; threshold selection and calibration use only validation labels. The generated [evaluation report](artifacts/reports/comprehensive_evaluation/EVALUATION_REPORT.md) includes metrics, confidence intervals, tables, and interactive training/validation, confusion-matrix, ROC, and precision–recall plots.

The current group-disjoint MCPHunt sequence-template model is not production-grade (ROC-AUC 0.5268, F1 0.3747). It is an investigation signal only. The separate instrumented data-flow rule is strong on MCPHunt but requires production collectors to emit equivalent `data_labels` telemetry; it is not a learned probability.

## Tests and quality checks

```bash
uv run ruff check src training evaluation tests streamlit_app
uv run pytest -m "not integration" -q
uv run pytest -m integration -q  # requires the live PostgreSQL stack
```

## Project layout

```text
src/contextwatch/       API, classifier, models, validation, persistence
training/               synthetic generator, MCPHunt converter, training
evaluation/             leakage-safe evaluators and report generator
artifacts/reports/      generated metrics, tables, and plots
data/real/mcphunt/      local MCPHunt output and hash manifest (ignored)
tests/                  unit, API, and marked integration tests
```

## Operational limitations

1. FastAPI background tasks improve reporting of failures but are not a durable worker queue; use an external queue before relying on large or restart-sensitive batch workloads.
2. The in-memory tool registry is bounded but worker-local. Cross-worker state needs a shared, TTL-backed store.
3. The project has no independent production holdout. Do not promote model thresholds without a representative, provenance-preserving validation set.
