# ml-api image: FastAPI with ONNX Runtime serving and the catalog routes.
#
# Build from the repo root (the root Dockerfile builds the same image):
#   docker build -f docker/ml-api/Dockerfile -t ml-api .
#
# Runtime packages are the locked ``serve`` group in pyproject.toml; there is no
# torch, MLflow or training code. Serving bundles are not baked in: mount them
# read-only at SERVING_MODELS_DIR. Connection strings and keys come from the
# environment (see `.env.example`).
#
# Settings read by the entrypoint:
#   UVICORN_WORKERS          Uvicorn worker processes (default 1). Above 1 the
#                            entrypoint points PROMETHEUS_MULTIPROC_DIR at an
#                            empty directory under /tmp unless it is set.
#   PORT                     Listen port (default 8000).
#
# The root filesystem can run read-only (`read_only: true` in Compose) as long
# as /tmp is writable, e.g. a tmpfs.

# Override either for a registry mirror; keep uv on the version the repo uses.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.9.7

FROM ${UV_IMAGE} AS uv

# ---- builder: resolve the serve group from uv.lock into /opt/venv ----------
FROM ${PYTHON_IMAGE} AS builder

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.12 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /build

# Only the lock inputs, so source edits don't invalidate the dependency layer.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --only-group serve --no-install-project

# ---- runtime: slim Python, the venv and the files the API imports ----------
FROM ${PYTHON_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app \
    DATABASE_ENABLED=true \
    DATABASE_LOAD_DOTENV=false \
    SERVING_MODELS_DIR=/app/serving/models \
    UVICORN_WORKERS=1 \
    PORT=8000

# Code stays owned by root, so the app user can read but not change it. The
# group gets gid 10001 too, so USER 10001:10001 names a real group (Celery in
# the worker image warns about superuser privileges for an unknown gid).
RUN groupadd --system --gid 10001 appuser \
    && useradd --system --uid 10001 --gid 10001 --no-create-home --home-dir /app \
        --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/serving/models

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

# Least to most often changed. models/ has no build system, so uv does not
# install it; copy only the catalog, serving-metadata and similarity-index
# modules the API uses (the index module needs only NumPy and scikit-learn).
COPY docker/ml-api/entrypoint.sh /usr/local/bin/ml-api-entrypoint
COPY alembic.ini /app/alembic.ini
COPY alembic/ /app/alembic/
COPY configs/database.yml /app/configs/database.yml
COPY models/__init__.py /app/models/__init__.py
COPY models/serving_metadata.py /app/models/serving_metadata.py
COPY models/similarity/__init__.py /app/models/similarity/__init__.py
COPY models/similarity/index.py /app/models/similarity/index.py
COPY models/db/ /app/models/db/
COPY api/ /app/api/

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8000'), timeout=2)"]

ENTRYPOINT ["ml-api-entrypoint"]
