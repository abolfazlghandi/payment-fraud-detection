# syntax=docker/dockerfile:1

# =============================================================================
# Stage 1: Builder — resolve & install locked dependencies using uv
# Base matches runtime (Debian 13 Trixie, GLIBC 2.41) so /app/.venv symlinks match.
# For strict CI reproducibility, pin a uv tag (e.g. 0.13.6-python3.12-trixie-slim).
# =============================================================================
FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# 1. Install third-party dependencies first for optimal layer caching
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

# 2. Copy package metadata and source, then install the project non-editably
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable


# =============================================================================
# Stage 2: Runtime — minimal non-root image (GLIBC >= 2.38 & GLIBCXX >= 3.4.32)
# =============================================================================
FROM python:3.12-slim-trixie AS runtime

LABEL org.opencontainers.image.title="snapp-fraud-detector" \
      org.opencontainers.image.description="Low-latency, bounded-memory online & offline payment fraud detection engine"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PATH="/app/.venv/bin:$PATH"

# Ensure libstdc++6 (GCC 14.2 on Trixie, provides GLIBCXX_3.4.32+) is installed
# so the mounted Linux binary bin/fraud_generator.out can run inside the container.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

# Create a dedicated non-root system user/group
RUN groupadd --system --gid 10001 appgroup \
    && useradd --system --uid 10001 --gid appgroup --no-create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

# Copy compiled virtualenv and runtime assets (root-owned, read-only for appuser)
COPY --from=builder /app/.venv /app/.venv
COPY configs/ ./configs/
COPY scripts/ ./scripts/

# Create writable mount points for input data and generated artifacts
RUN mkdir -p /app/data /app/artifacts \
    && chown appuser:appgroup /app/data /app/artifacts

USER appuser

# Default: run the streaming detector (reads CSV from stdin, writes pure CSV to stdout).
# Using CMD (instead of ENTRYPOINT) lets callers directly override the command for offline scripts.
CMD ["fraud-detector", "--config", "configs/config.yaml"]
