#!/bin/sh
# Start Uvicorn for the ml-api image. Extra arguments go to uvicorn.
set -eu

workers="${UVICORN_WORKERS:-1}"
case "$workers" in
  '' | *[!0-9]* | 0)
    echo "UVICORN_WORKERS must be a positive integer, got '$workers'" >&2
    exit 64
    ;;
esac

# prometheus-client multiprocess mode: each worker writes its samples to this
# directory, and it must start empty.
if [ "$workers" -gt 1 ] && [ -z "${PROMETHEUS_MULTIPROC_DIR:-}" ]; then
  PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus-multiproc
  export PROMETHEUS_MULTIPROC_DIR
fi
if [ -n "${PROMETHEUS_MULTIPROC_DIR:-}" ]; then
  mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
  find "$PROMETHEUS_MULTIPROC_DIR" -mindepth 1 -delete
fi

exec uvicorn api.main:app \
  --host 0.0.0.0 \
  --port "${PORT:-8000}" \
  --workers "$workers" \
  "$@"
