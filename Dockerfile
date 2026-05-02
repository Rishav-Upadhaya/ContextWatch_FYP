FROM python:3.11-slim AS runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PATH="/root/.local/bin:$PATH"
ENV PYTHONPATH=/app/src:/app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --python 3.11

COPY . .

ENV PATH="/app/.venv/bin:/root/.local/bin:$PATH"

CMD ["python", "-m", "uvicorn", "contextwatch.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
