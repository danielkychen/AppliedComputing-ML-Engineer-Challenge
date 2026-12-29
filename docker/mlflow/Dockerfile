# MLflow tracking server for compose/mlflow.yml.
#
# The official image lacks the Postgres and S3 drivers. requirements.txt pins
# every package by hash, and its MLflow version matches the client in uv.lock.

# Override for a registry mirror.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir --disable-pip-version-check \
        --require-hashes --only-binary :all: -r /requirements.txt \
    && groupadd --system --gid 10001 mlflow \
    && useradd --system --uid 10001 --gid 10001 --no-create-home \
        --shell /usr/sbin/nologin mlflow

USER 10001:10001

EXPOSE 5000

# 0.0.0.0 is the container's own interface; Compose decides who can reach it.
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
