# Testing guide

After `uv sync`, from the repository root:

```bash
make tests
```

This runs `coverage run -m pytest` under `tests/`, then prints a terminal coverage report for `models` and `api`. Prefer this over `pytest --cov` with the current Torch stack (pytest-cov can abort during tracer startup). `make test-unit` is the same suite.

The default pytest run (and `make tests`) skips the `integration`, `e2e`, and `performance` markers. Existing tests stay in `tests/models`, `tests/api`, and `tests/scripts`. Later layers live in their own folders and run with:

```bash
make test-integration
make test-e2e
make test-performance
```

| Layer | Folder | Marker | Command |
|-------|--------|--------|---------|
| Unit | `tests/models`, `tests/api`, `tests/scripts`, and other tests outside the folders below | *(none)* | `make test-unit` / `make tests` / default `pytest` |
| Integration | `tests/integration` | `integration` | `make test-integration` |
| End-to-end | `tests/e2e` | `e2e` | `make test-e2e` |
| Performance | `tests/performance` | `performance` | `make test-performance` |

The performance layer holds the load-test tooling: `tests/performance/locustfile.py` (run by `make load-test`) and a smoke run of it against tiny ONNX bundles: one user sends a fixed classify, detect and batch sequence over every model twice (`LOAD_SEQUENTIAL=1`), so its coverage and cache-hit checks are exact. The report, with the exact commands for a full run, is [`benchmarks/api_load_test.md`](../benchmarks/api_load_test.md).

Shared fixtures in `tests/conftest.py` provide a SQLite catalog (`catalog_db`), a fakeredis client (`fake_redis`), and a Postgres fixture (`postgres_db`) that creates a throwaway database, runs Alembic migrations, and drops it afterwards. `postgres_db` skips when no Postgres server is configured (`DATABASE_ENABLED=false`, a non-Postgres URL, or an unreachable server), so the default CI job stays green without Postgres. If a server is reachable but rejects the session (bad credentials or a missing catalog database), the fixture fails instead of skipping. The `redis_url` fixture does the same for Redis: it reads `REDIS_URL` (default `redis://localhost:6379/0`, as in the API), skips when the server is unreachable, and fails on bad credentials. Redis is not throwaway, so integration tests never flush it; they use their own API key, images and Celery queue, and delete the keys they create.

The integration tests in `tests/integration` start the app against a migrated throwaway Postgres database, a real Redis and the tiny ONNX bundles from `tests/api/bundle_fixtures.py`. They check that each request writes a prediction row, that Alembic migrations run down to base and back up, that rate-limit windows and cache entries land in Redis, that bundles load from disk, and that a queued batch job runs in a real `celery -A api.worker worker` process. `make test-integration` loads `.env` (variables already set in the shell win), so with the Compose Postgres and a local Redis running:

```bash
make db-up
docker run -d --rm --name test-redis -p 127.0.0.1:6379:6379 redis:7.4.10-alpine   # or any Redis at REDIS_URL
make test-integration
docker stop test-redis
```

The end-to-end tests in `tests/e2e` build and start the whole Compose stack (`docker-compose.yml` with the `monitoring` profile) with the tiny bundles, then call it through the gateway as a client would: classify, detect, a queued batch job finished by the worker container, 401 without a key, 403 on the catalog without the `admin` role, 429 once the `free` tier's limit (set low for the run) is passed, `/api/v1/metrics` blocked with 403, and Prometheus showing the `ml-api` target as up (read through Grafana's datasource proxy). The run is isolated from a stack you already have, such as the Postgres that Part 1 training uses: it has its own Compose project name (`ml-e2e`, or `E2E_COMPOSE_PROJECT`), free host ports, and its own env file instead of `.env`, and it removes its containers and volumes (`down --volumes`) at the end, even when a test fails. It needs Docker with the Compose plugin and skips when Docker is not available:

```bash
make test-e2e
```

GitHub Actions runs `make tests` as its own job ("Full test suite + coverage") on every PR, with the 90% gate enforced, and uploads `coverage.xml` and `htmlcov/` as the `coverage-report` artifact. To write those files locally after `make tests`, run `make coverage-files`. CI has no `datasets/`, so tests that need downloaded data are skipped there.

For a faster check of the [job rules](lineage.md#rules-every-job-follows) (what GitHub Actions runs after `make lint`):

```bash
make ci
```

That suite loads every shipped job YAML under `configs/`, asserts unknown keys fail, checks transform golden hashes, and runs the CPU train smoke. A deliberately unknown YAML key or a silent transform-recipe edit fails CI.

## Image scan

CI builds the `ml-api`, `worker` and `gateway` images on every PR and scans them with [Trivy](https://trivy.dev). The job fails if an image contains a secret, or a HIGH or CRITICAL vulnerability that already has a fix. The images are only built and scanned, never published, so every host builds its own.

A new vulnerability can turn CI red without a change in this repository. The job log lists each finding and the version that fixes it:

| Where | Fix |
| --- | --- |
| Alpine packages in `gateway` | Re-run the job: CI installs the current updates each time. If that isn't enough, raise the Nginx version in `docker/gateway/Dockerfile` |
| Debian packages in `ml-api` and `worker` | Re-run the job once `python:3.12-slim-bookworm` has been rebuilt |
| Python packages | `uv lock --upgrade-package <name>`, then `make requirements` |

If a finding can't be fixed yet and doesn't affect this project, add it to a [`.trivyignore.yaml`](https://trivy.dev/latest/docs/configuration/filtering/#trivyignoreyaml) with a reason (`statement`) and an expiry date (`expired_at`), and pass that file to the scan steps with `trivyignores`. There are no exceptions today.

Docker reuses its layers on your own machine, so run `docker compose build --pull --no-cache gateway` to get the latest Alpine updates there.
