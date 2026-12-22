# worker image: the Celery batch worker (G11) behind /api/v1/batch.
#
# Same base as ml-api: this image starts from the ml-api image (I1), so it
# reuses that build's builder stage and uv cache mount, the venv synced from the
# locked ``serve`` group (which includes celery), the non-root user and the
# copied api/ and models/ files. Nothing is installed or copied here; only the
# command and the health check change.
#
# Build ml-api first, then this, from the repo root (both need BuildKit):
#   docker build -f docker/ml-api/Dockerfile -t ml-api .
#   docker build -f docker/worker/Dockerfile -t worker .
# `make worker-image` runs both. Rebuild ml-api first after code changes, or the
# worker keeps the code of the ml-api image it was built from. To start from
# another tag, pass --build-arg ML_API_IMAGE=<image>; Compose can pass the
# ml-api service's image with `additional_contexts: {ml-api: "service:ml-api"}`.
#
# Settings come from the environment, as for the API (see `.env.example`):
# REDIS_URL or CELERY_BROKER_URL / CELERY_RESULT_BACKEND, DATABASE_URL, and the
# serving bundles mounted read-only at SERVING_MODELS_DIR. Arguments after the
# image name are appended to the worker command and override its defaults,
# e.g. `docker run worker --concurrency=2`.
#
# The health check pings this container's node (celery@$HOSTNAME, Celery's
# default node name) through the broker, so don't set a custom --hostname.
#
# The root filesystem can run read-only (`read_only: true` in Compose) as long
# as /tmp is writable, e.g. a tmpfs.

ARG ML_API_IMAGE=ml-api

FROM ${ML_API_IMAGE}

USER 10001:10001

# One pool process by default, like UVICORN_WORKERS=1 in ml-api: each process
# loads every serving bundle on its first job.
ENTRYPOINT ["celery", "-A", "api.worker", "worker", "--loglevel=INFO", "--concurrency=1"]
CMD []

HEALTHCHECK --interval=30s --timeout=20s --start-period=30s --retries=3 \
    CMD celery -A api.worker inspect ping --destination "celery@${HOSTNAME}" --timeout 5 || exit 1
