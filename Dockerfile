FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/app/.venv/bin:$PATH" \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data \
    CHECKPOINT_DIR=/app/checkpoints \
    LOG_DIR=/app/logs/traider

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY traider ./traider
COPY scripts ./scripts
COPY configs ./configs
COPY experiments ./experiments

RUN python -m venv /app/.venv && \
    /app/.venv/bin/python -m pip install --no-cache-dir --no-compile \
      torch --index-url https://download.pytorch.org/whl/cpu && \
    /app/.venv/bin/python -m pip install --no-cache-dir --no-compile -e ".[alpha,api,rl,dev]" && \
    /app/.venv/bin/python -c "import traider, stable_baselines3, sb3_contrib, torch; print(traider.__version__, torch.__version__)"

CMD ["traider", "status"]
