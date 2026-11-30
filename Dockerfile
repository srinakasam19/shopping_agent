FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

WORKDIR /app

ENV UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

# Install dependencies (cached layer)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

COPY . .

# Render sets $PORT dynamically; fall back to 8501 for local dev
EXPOSE ${PORT:-8501}

CMD sh -c "python src/setup_db.py && streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true"
