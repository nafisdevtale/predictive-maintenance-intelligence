# ==============================================================================
# Production Dockerfile for Predictive Maintenance Intelligence Backend
# ==============================================================================
# Multi-stage build using official Python 3.12 slim Debian bookworm base.
# Runs as unprivileged system user (UID 10001) with persistent SQLite volume at /app/data.
# Execution Model: Single container replica with strictly ONE Uvicorn worker process.
# ==============================================================================

# ------------------------------------------------------------------------------
# Stage 1: Dependency Builder
# ------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS builder

ARG PIP_INDEX_URL=https://pypi.org/simple/

WORKDIR /build

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=120 --retries=5 \
    --index-url "${PIP_INDEX_URL}" \
    --prefix=/install -r requirements.txt

# ------------------------------------------------------------------------------
# Stage 2: Production Runtime
# ------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime

LABEL maintainer="Nafis Devtale <nafisdevtale7@gmail.com>"
LABEL description="Predictive Maintenance Intelligence System - Production FastAPI Container"

WORKDIR /app

# Install curl for health checking
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged system user and group with fixed UID/GID 10001
RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /bin/bash -m appuser && \
    mkdir -p /app/data && \
    chown -R appuser:appgroup /app/data

# Copy installed Python packages from builder stage
COPY --from=builder /install /usr/local

# Copy application source code, models, and metadata
COPY app.py .
COPY src/ ./src/
COPY models/ ./models/
COPY outputs/ ./outputs/

# Ensure application files are owned by appuser
RUN chown -R appuser:appgroup /app

# Environment defaults (overrideable at container launch)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    DATABASE_PATH=/app/data/production_maintenance.db \
    ENABLE_CWRU_RESEARCH_INFERENCE=false \
    ALLOW_INITIAL_DB_BOOTSTRAP=false

# Persistent volume mount point for SQLite database and WAL journals
# NOTE: Host volume mounts must grant write access to UID 10001
VOLUME ["/app/data"]

# Switch to unprivileged runtime user
USER 10001:10001

# Expose default HTTP port (runtime binds to ${PORT:-8000})
EXPOSE 8000

# Container healthcheck against unauthenticated /api/v2/health/ready on configured runtime PORT
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD sh -c 'curl -fsS "http://127.0.0.1:${PORT:-8000}/api/v2/health/ready" >/dev/null || exit 1'

# Production Entrypoint: Verify mount + DB readiness (or explicit one-time bootstrap),
# then exec strictly ONE Uvicorn worker bound to 0.0.0.0:${PORT:-8000}
CMD ["python", "-m", "src.storage.bootstrap"]
