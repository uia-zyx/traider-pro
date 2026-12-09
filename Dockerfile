FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_DEFAULT_INDEX=https://pypi.org/simple \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data \
    CHECKPOINT_DIR=/app/checkpoints \
    LOG_DIR=/app/logs/traider

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml README.md ./
COPY traider ./traider
COPY scripts ./scripts
COPY configs ./configs

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv python install 3.11 && \
    uv venv --python 3.11 /app/.venv && \
    uv pip install --python /app/.venv/bin/python -e ".[alpha,api,dev]" && \
    uv pip install --python /app/.venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu && \
    uv pip install --python /app/.venv/bin/python "gymnasium>=0.29.1" "stable-baselines3>=2.3.0" "sb3-contrib>=2.3.0" && \
    /app/.venv/bin/python -c "import traider, gymnasium, stable_baselines3, sb3_contrib, torch; print(traider.__version__, torch.__version__)"

CMD ["traider", "status"]
