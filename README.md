# ContextWatch

AI-powered anomaly detection and classification system for MCP and A2A logs.

## Prerequisites
- Docker 24+ (or Docker Desktop)
- Docker Compose 2.18+ (bundled with Docker Desktop)
- Python 3.11
- `uv` (Python dependency manager)

```bash
curl -Ls https://astral.sh/uv/install.sh | sh
```

## Installation & Setup
1. Clone the repository.
2. Copy the environment template and edit as needed.
3. Start the stack.
4. Run migrations.

```bash
git clone https://github.com/<your-username>/contextwatch_fyp.git
cd contextwatch_fyp
# ContextWatch

AI-powered anomaly detection for MCP and A2A protocol logs.

## System Architecture

```text
Raw MCP/A2A JSONL
   |
   v
Normalizer -> LogBERT + LoRA -> Classifier Head
   |                          |
   |                          v
   |                    5 anomaly classes
   v                          |
PostgreSQL + pgvector <------------+
   |
   v
FastAPI / Streamlit demo UI
```

## Quick Start

```bash
cp .env.example .env
docker compose up -d
```

Open:

- Streamlit UI: http://localhost:8501
- API docs: http://localhost:8000/docs

## Training the Model

```bash
uv run python training/generate_dataset.py
uv run python training/train.py
uv run python training/evaluate.py
```

## Evaluation Results

| Metric | Baseline | Achieved |
| --- | ---: | ---: |
| F1 (weighted) | 0.9455 | 1.0000 |
| Accuracy | 0.8810 | 1.0000 |
| Precision | 0.9300 | 1.0000 |
| Recall | 0.9300 | 1.0000 |
| ROC-AUC (weighted) | - | 1.0000 |

Per-class metrics, confusion matrix, and the saved evaluation report are in [artifacts/reports/evaluation_report.json](artifacts/reports/evaluation_report.json).

## API Documentation

The FastAPI Swagger UI is available at http://localhost:8000/docs.

## Project Structure

```text
contextwatch_fyp/
├── alembic/
├── artifacts/
├── data/synthetic/
├── docker-compose.yml
├── src/contextwatch/
├── streamlit_app/
├── tests/
└── training/
```

## Academic Notes

- LoRA is implemented from scratch in [src/contextwatch/ml/lora.py](src/contextwatch/ml/lora.py).
- The base model is `google/bert_uncased_L-2_H-128_A-2`.
- Reference: Hu et al., 2021, LoRA: Low-Rank Adaptation of Large Language Models.

## Demo Walkthrough

1. Open the Streamlit app at http://localhost:8501.
2. Use the Classify page to load an example and run a single-log classification.
3. Use the Batch page to upload a JSONL file and watch the job progress.
4. Use the Dashboard to inspect class distributions, recent logs, and similarity search.

## Tests

```bash
uv run pytest tests/ -v --tb=short -m "not integration"
uv run pytest tests/test_integration.py -v -m integration
```