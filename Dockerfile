# Multi-stage: wheels are built once, the runtime layer stays small and has no
# compiler in it.
FROM python:3.12-slim AS builder

WORKDIR /build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1

# The compose stack sets QDRANT_URL, so the image must carry the Qdrant client.
# Without the extra the API starts, reads the variable, and dies on
# ModuleNotFoundError — the base install alone cannot serve the documented
# deployment. The dense extra is deliberately excluded: it pulls torch and would
# multiply the image size, so semantic retrieval is opt-in at build time.
ARG EXTRAS="[qdrant]"

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip build && pip wheel --wheel-dir /wheels ".${EXTRAS}"


FROM python:3.12-slim AS runtime

# Never run as root; the container only needs to read its own corpus.
RUN useradd --create-home --uid 10001 appuser

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CORPUS_DIR=/app/data/corpus \
    DB_PATH=/app/state/chunks.db \
    PORT=8000

ARG EXTRAS="[qdrant]"

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels \
      "rag-compliance-assistant${EXTRAS}" \
    && rm -rf /wheels

COPY data ./data
COPY eval ./eval

# Durable state lives on its own volume, separate from the read-only corpus, so
# documents added over /ingest survive a container replacement.
RUN mkdir -p /app/state && chown -R appuser:appuser /app/state
VOLUME ["/app/state"]

USER appuser

# Documentation only; the port actually bound comes from $PORT at runtime.
EXPOSE 8000

# Reads $PORT for the same reason the CMD does — a healthcheck pinned to 8000
# reports unhealthy forever on any platform that assigns a different port.
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen(f\"http://localhost:{os.environ.get('PORT','8000')}/health\", timeout=2).status==200 else 1)"

# Shell form so $PORT is expanded at runtime: Render, Railway, Koyeb and Cloud
# Run all assign a port through the environment, and a hardcoded --port makes the
# container bind the wrong one and fail every health check. `exec` keeps uvicorn
# as PID 1 so it still receives SIGTERM and shuts down cleanly instead of being
# killed after the grace period.
CMD ["sh", "-c", "exec python -m uvicorn rag_compliance.serve:app --host 0.0.0.0 --port ${PORT:-8000}"]
