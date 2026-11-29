# One image for the API, the demo UI and the setup job (migrations, seed, index).
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf

WORKDIR /app

# dependencies first (cached layer): CPU-only torch on Linux, see pyproject.toml
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group ui --no-install-project

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group ui
ENV PATH="/app/.venv/bin:$PATH"

# local models baked into the image: the containers start without downloads
RUN python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; \
SentenceTransformer('Snowflake/snowflake-arctic-embed-m-v1.5', truncate_dim=512); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1

COPY alembic.ini ./
COPY migrations ./migrations
COPY scripts ./scripts
COPY config ./config
COPY data/seed ./data/seed
COPY data/derived ./data/derived
COPY ui ./ui

EXPOSE 8000 8501
CMD ["python", "-m", "support_agent.api", "--host", "0.0.0.0", "--port", "8000"]
