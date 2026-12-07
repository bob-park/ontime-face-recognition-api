# ---- deps: install the locked runtime dependencies into /app/.venv ----
FROM python:3.14-slim AS deps
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/uv
# Use this image's Python (the runtime stage has the same one); compile .pyc for faster startup.
ENV UV_PYTHON_DOWNLOADS=0 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

# ---- models: download the detection and embedding models (about 260MB) ----
FROM python:3.14-slim AS models
WORKDIR /app
COPY scripts/download_models.py scripts/download_models.py
RUN python scripts/download_models.py

# ---- runtime: only the virtualenv, the models and the app code ----
FROM python:3.14-slim AS runtime
RUN useradd --system --uid 10001 --no-create-home app
WORKDIR /app
COPY --from=deps /app/.venv /app/.venv
COPY --from=models /app/models /app/models
COPY app/ app/
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 MODEL_DIR=/app/models
USER app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
