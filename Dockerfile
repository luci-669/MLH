FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY data/processed/chunks.json ./data/processed/chunks.json
RUN uv sync --frozen --no-dev

# Single worker fits comfortably inside Render's 512 MB free tier.
CMD ["sh", "-c", "uv run --no-sync uvicorn mlh.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
