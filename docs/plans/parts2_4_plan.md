# Parts 2–4 plan — ML Engineer Challenge

## Context and scope

Part 1 (models, optimisation, validation) has its own plan in `docs/plans/part1_remediation.md`. This plan covers the rest of the challenge:

- **Part 2, production API:** a FastAPI service with versioned endpoints, tiered rate limits, batch jobs, model versions, fallbacks, structured logs and metrics.
- **Part 3, testing:** a test pyramid with unit, integration, end-to-end and performance tests, and CI that runs them.
- **Part 4, containers:** one image per service, a Compose stack with a gateway, worker, Redis, Postgres, Prometheus and Grafana, a production Compose file, and deployment docs.

- **Repo:** planned against `main` at `60a7d48`.
- **Constraint:** CPU only, on a 2-core, 7.5 GB laptop that is also training Part 1 models. Serving runs on ONNX Runtime, not PyTorch, so images stay small and the API uses the Part 1 exports.
- **Goal:** a reviewer can run `docker compose up`, call every endpoint through the gateway with an API key, watch requests in Grafana, and read the test and load-test reports.

### What exists today

| Area | State | Evidence |
| --- | --- | --- |
| API | FastAPI app with `/health`, catalog routes, `POST /classify` and `POST /detect` behind an `X-API-Key`, prediction logging | `api/main.py`, `api/routes/`, `api/auth.py` |
| API image | **Cannot start.** The inference routes import `torch` and `models.loading`, and the image ships neither | `Dockerfile` copies only `api/`, `models/db/` and configs; an import check with only those files fails on `import torch` |
| Inference | PyTorch checkpoints from the catalog, loaded per request path | `api/inference_service.py`, `models/loading.py` |
| Upload checks | Content type, 5 MB size cap, PIL decode | `api/image_upload.py` |
| Inference logs | `predictions` table with request id, job id and idempotency key | `models/db/tables/predictions.py` |
| Tests | Large unit suite, coverage gate of at least 90% in CI, SQLite catalog fixture, 1 API test file | `tests/`, `.github/workflows/ci.yml`, `tests/models/conftest.py` |
| Compose | `postgres` and `api` only, with health checks | `docker-compose.yml` |

### Missing, by part

- **Part 2:** `/api/v1` paths, `/batch` and background jobs, `/metrics`, rate limits per tier, Redis cache, structured logs with correlation IDs, fallback when a model fails, model versions in the API, OpenAPI file and Postman collection.
- **Part 3:** integration tests against real Postgres and Redis, end-to-end tests through the gateway, stress tests and memory profiling with a report, CI jobs for these.
- **Part 4:** gateway, Celery worker, Redis, Prometheus, Grafana, `docker-compose.prod.yml`, multi-stage images per service, resource limits, deployment and scaling docs, `requirements.txt`.

### Decisions

- **Serve ONNX with ONNX Runtime.** The API and worker images carry `onnxruntime`, `numpy` and `Pillow`, not `torch`. Each model ships as a serving bundle (G2).
- **Default format per model, from Part 1 results.** The classifiers serve FP32 ONNX, because INT8 loses 9–21 points of top-1 on this CPU (Part 1 B4 decision). YOLOv8n serves INT8 if the B4 sweep confirms it stays within its limit. Both formats ship in the bundle, so the choice is a config value and a fallback path.
- **Celery with Redis as broker,** because the brief names it.
- **Nginx as the gateway.** Static config is simpler to review than Traefik labels.
- **API keys with tiers, not JWT.** Keys are stored hashed in config, each with a tier. JWT and user accounts are out of scope.
- **Keep `api/routes` content, move to the brief's layout once (G1),** before parallel work starts, so later PRs don't conflict over moves.

## PR sequence

30 PRs in four phases. The critical path is G1 → G3 → I1 → I4 → H4 → I8 → J1.

Sizes as in the Part 1 plan: **S** is fewer than ~150 changed lines in one area; **M** touches two or three modules or needs a long run.

| PR | Title | Size | Depends on |
| --- | --- | --- | --- |
| G1 | Versioned router layout under `/api/v1` | M | — |
| G2 | Serving bundle export | S | — |
| G3 | ONNX inference service | M | G1, G2 |
| G4 | Model registry, versions and `GET /api/v1/models` | S | G3 |
| G5 | Graceful degradation and fallbacks | S | G3 |
| G6 | Structured logging with correlation IDs | S | G1 |
| G7 | Custom exceptions and one error format | S | G1 |
| G8 | Prometheus metrics at `/api/v1/metrics` | S | G1 |
| G9 | Tiered API keys and rate limiting | M | G1 |
| G10 | Redis result and metadata cache | S | G3 |
| G11 | Batch jobs with Celery | M | G3 |
| G12 | Input validation hardening | S | G1 |
| G13 | API documentation, OpenAPI and Postman | S | G4–G12 |
| G14 | Similarity search endpoint | M | G3, Part 1 F5 |
| H1 | Test layout, markers and shared fixtures | S | — |
| H2 | Integration tests against Postgres and Redis | M | G3, G9, G10 |
| H3 | Load tests and memory profiling with a report | M | G3 |
| H4 | End-to-end tests through the Compose stack | M | I4 |
| H5 | API coverage top-up | S | G3–G12 |
| H6 | CI jobs for integration, end-to-end and images | S | H2, H4, I1–I3 |
| I1 | Multi-stage `ml-api` image | M | G3 |
| I2 | Worker image | S | G11, I1 |
| I3 | Nginx gateway image | S | G1 |
| I4 | Full local Compose stack | M | I1–I3, I5 |
| I5 | Prometheus, alert rules and Grafana dashboard | S | G8 |
| I6 | `docker-compose.prod.yml` | S | I4 |
| I7 | `requirements.txt` export with a sync check | S | — |
| I8 | Deployment and scaling guide | S | I6, H3 |
| J1 | README for the whole submission | S | Part 1 E6, G13, I8 |
| J2 | Technical report: architecture and scalability | S | Part 1 E5, H3, I8 |

### Lanes for parallel agents

PRs in the same wave touch different files and can run at the same time. Many of them add one line to `api/main.py` to register a router or middleware; rebase before opening the PR and keep that line's conflict trivial.

| Wave | PRs | Notes |
| --- | --- | --- |
| 0 | G1, G2, H1, I7 | G1 moves files, so merge it before wave 1 starts. G2, H1 and I7 touch other areas. |
| 1 | G3, G6, G7, G8, G9, G12, I3 | G3 is the critical path; start it first. |
| 2 | G4, G5, G10, G11, H3, I1, I5 | |
| 3 | I2, H2, I4, G14 | G14 starts once Part 1 F5 has merged. |
| 4 | I6, H4, H5, G13 | |
| 5 | H6, I8, then J1 and J2 | J1 and J2 wait for Part 1 E5 and E6. |

### Working alongside Part 1 training

- **Leave the Compose Postgres alone while `make part1` runs.** Training writes to that catalog. Keep the `postgres` service definition and its `pgdata` volume unchanged in I4, and test new stacks under another project name (`docker compose -p ml-dev …`) or between training runs.
- **Run heavy jobs between training runs:** image builds (I1–I4), the load test (H3) and the end-to-end stack (H4). Code and unit tests are fine during training.
- **Pull `main` into the training checkout only between models,** because each `make part1` step starts a new Python process.

## Phase G — Production API (Part 2)

### G1 · Versioned router layout under `/api/v1`

**Why:** the brief asks for `/api/v1/classify`, `/detect`, `/batch`, `/models`, `/health` and `/metrics`, and suggests a layout of `routers/`, `models/`, `services/`, `middleware/` and `utils/`. Moving files once, before parallel work, avoids conflicts later.

**Change:**

- Move code into the brief's layout: `api/routers/{classification,detection,catalog,predictions}.py`, `api/models/{schemas,responses}.py`, `api/services/inference_service.py`, `api/utils/image_processing.py`, `api/middleware/auth.py`. Keep behaviour the same.
- Mount the inference routes and `/health` under `/api/v1`. Keep the catalog routes (`/datasets`, `/models` catalog rows, `/predictions`) under `/api/v1/catalog/…`.
- Keep `/health` at the root as an alias for container health checks.

**Tests:** existing API tests pass on the new paths; a test lists the app's routes and checks every public route starts with `/api/v1` except `/health`, `/docs`, `/redoc` and `/openapi.json`.

**Done when:** the moved code has no behaviour change and `make lint` and the API tests pass.

### G2 · Serving bundle export

**Why:** the API should not need MLflow, PyTorch or the training catalog at request time. A bundle holds everything one model version needs to serve.

**Change:**

- Add `make serving-bundle MODEL=<name> [VERSION=<n>]`, run as `python -m models.serving_bundle`.
- It resolves the model's `production_ready` alias (or a given version), copies its optimize exports, and writes `serving/models/<name>/<version>/`:
  - `model_fp32.onnx` and `model_int8.onnx` (and external data files);
  - `metadata.json`: task, class labels, input size, resize and normalisation values, default format, source `model_id`, training and optimize run ids, and validate metrics.
- `serving/` is gitignored except a small README describing the format.

**Tests:** a bundle from a tiny classifier and a tiny YOLO export has both ONNX files and a `metadata.json` that matches a JSON schema; the preprocessing values match the model's eval transform recipe.

**Done when:** bundles build for all three Part 1 models from the current catalog.

### G3 · ONNX inference service

**Why:** inference must run in an image without PyTorch, and should use the optimised exports.

**Change:**

- `api/services/model_service.py`: loads bundles from `SERVING_MODELS_DIR` at startup, one ONNX Runtime session per model version and format, with `intra_op_num_threads` from config.
- `api/services/inference_service.py`: preprocessing in NumPy and Pillow from `metadata.json`; classifier softmax and top-k; YOLO decode and NMS in NumPy, with confidence and IoU thresholds as request options.
- `/api/v1/classify` and `/api/v1/detect` use this service. Prediction logging to Postgres stays.
- The PyTorch path moves behind an optional extra and is not imported by the API.

**Tests:** for a tiny classifier, ONNX and PyTorch top-1 match on a fixed image; YOLO NMS returns the expected boxes for a synthetic output tensor; `api.main` imports with `torch` blocked and only the files the image copies (I1) on the path.

**Done when:** single-image p50 latency through the API on the laptop is under one second for every model (the brief's limit), measured with the H3 script or a short loop.

### G4 · Model registry, versions and `GET /api/v1/models`

**Why:** the brief asks for model metadata and health, and support for several model versions.

**Change:**

- `GET /api/v1/models` lists each model with versions, default version, formats, input size, load state and the validate metrics from `metadata.json`.
- `/classify` and `/detect` accept optional `model` and `version` fields; the default is the newest version, or one pinned in config.
- Unknown model or version returns 404 with the available choices.

**Tests:** two versions of a tiny model load side by side; requests route to the chosen version; the default follows config.

**Done when:** a reviewer can call two versions of one model and see which answered in the response.

### G5 · Graceful degradation and fallbacks

**Why:** the brief asks for fallbacks when models fail.

**Change:**

- If the default format fails to load or raises at run time, fall back INT8 → FP32 for that model version, and mark the response with `"degraded": true` and the format used.
- A simple circuit breaker per model version: after N failures in a window, skip it for a cool-down and return 503 with `Retry-After` if no fallback is left.
- `/api/v1/health` reports `ok`, `degraded` or `unavailable` per model, plus Postgres and Redis reachability. Redis down disables caching and Redis-backed rate limits but keeps serving.

**Tests:** a corrupt INT8 file falls back to FP32; repeated failures open the breaker; Redis down still serves with a warning in health.

**Done when:** each failure mode above has a test and appears in the error guide (G13).

### G6 · Structured logging with correlation IDs

**Why:** the brief asks for structured logs, correlation IDs, and request and response logging.

**Change:**

- JSON log lines from one logging config (`api/utils/logging.py`).
- Middleware reads `X-Request-ID` or generates one, puts it in a context variable, adds it to every log line and to the response header, and passes it to Celery tasks (G11) and prediction rows.
- One access log line per request: method, path, status, latency, model, version, format, cache hit, user tier. No image bytes and no API keys.

**Tests:** a request with an `X-Request-ID` gets it back and in the captured log; a request without one gets a generated id; API keys never appear in logs.

**Done when:** one request can be traced from the gateway log to the API log to its prediction row by id.

### G7 · Custom exceptions and one error format

**Why:** the brief asks for custom exception handling with user-friendly messages.

**Change:**

- Exception classes in `api/exceptions.py` (for example `ModelNotFound`, `InvalidImage`, `RateLimited`, `ModelUnavailable`).
- Handlers return one body shape: `{"error": {"code": "...", "message": "...", "request_id": "..."}}`, including for validation errors and unexpected errors (500, no stack trace in the body, full trace in the log).

**Tests:** each exception maps to its status and code; an unexpected error returns 500 with the request id and logs the trace.

**Done when:** every error response in the API uses this shape.

### G8 · Prometheus metrics at `/api/v1/metrics`

**Why:** the brief asks for a metrics endpoint and performance monitoring.

**Change:** add `prometheus-client`. Export request count and latency histograms by route and status, inference latency by model, version and format, fallback count, cache hits and misses, rate-limit rejections, and batch queue depth. With several Uvicorn workers, use the client's multiprocess mode.

**Tests:** after a classify call, the metrics text contains the request and inference series with the right labels.

**Done when:** Prometheus (I5) scrapes the endpoint and the Grafana dashboard shows the series.

### G9 · Tiered API keys and rate limiting

**Why:** the brief asks for authentication at the gateway and rate limits that differ by user tier.

**Change:**

- Keys come from `API_KEYS_FILE` or an env var as SHA-256 hashes, each with a tier (for example `free`, `pro`, `internal`). Tier limits live in config.
- `api/middleware/rate_limit.py`: a sliding-window limit per key in Redis, with an in-memory fallback when Redis is down. Returns 429 with `Retry-After` and `X-RateLimit-Limit`, `-Remaining` and `-Reset` headers.
- `/health` and `/metrics` stay open; `/metrics` is only reachable inside the Compose network (I3).

**Tests:** each tier hits its limit at the configured count; a bad key returns 401; limits are shared across two app instances on one fakeredis; Redis down falls back to memory.

**Done when:** tiers, limits and the key file format are documented in the auth guide (G13).

### G10 · Redis result and metadata cache

**Why:** the brief names a Redis cache for results and model metadata.

**Change:** `api/services/cache_service.py`. The result key is the image's SHA-256 plus model, version, format and request options; values expire after a configured time. `GET /api/v1/models` output is cached too. Responses say whether they came from cache.

**Tests:** a repeated request is a cache hit and skips inference; changing the version or options misses; Redis down means no caching and no errors.

**Done when:** cache hit rate shows in metrics (G8).

### G11 · Batch jobs with Celery

**Why:** the brief asks for `POST /api/v1/batch` and background processing for large batches.

**Change:**

- `POST /api/v1/batch` takes several images (or a zip) for one task and model. Small batches (up to a configured size) run inline and return results; larger ones return 202 with a job id.
- `GET /api/v1/batch/{job_id}` returns status, progress and results. Results are stored in Redis with an expiry and logged to `predictions` with the job id.
- `api/worker.py`: the Celery app, with Redis as broker and result backend, reusing the inference service.

**Tests:** with Celery's eager mode, a large batch returns a job id and its results; a failed image is reported per item without failing the job; batch size limits apply.

**Done when:** a 100-image batch completes through the worker in the Compose stack (H4).

### G12 · Input validation hardening

**Why:** the brief asks for validation of image size, format and content.

**Change:** `api/utils/validators.py`: check the real format from file bytes (not only the content type), minimum and maximum pixel dimensions, a decompression-bomb limit (`Image.MAX_IMAGE_PIXELS`), and batch count and total size limits. Limits come from config.

**Tests:** a PNG labelled as JPEG, a tiny image, an oversized image, a decompression bomb and a truncated file each return their documented error.

**Done when:** every limit is listed in the API docs (G13).

### G13 · API documentation, OpenAPI and Postman

**Why:** the brief asks for full endpoint docs with examples, an error guide, an auth guide, and an OpenAPI spec or Postman collection.

**Change:**

- Request and response examples on every route, so `/docs` shows them.
- `make openapi` writes `docs/api/openapi.json`; CI fails if it is out of date.
- `docs/api/postman_collection.json` with an environment for the gateway URL and API key.
- `docs/api/README.md`: endpoints with `curl` examples, the error codes from G7, the auth and tier guide from G9, the batch flow, and fallbacks from G5.

**Tests:** the committed OpenAPI file matches the app; the Postman collection parses and every request path exists in the spec.

**Done when:** a reviewer can run every request in the collection against the Compose stack.

### G14 · Similarity search endpoint

**Why:** the brief's overview lists image similarity search as one of the API's services. Part 1 F5 builds the embedding model and index; this PR serves them.

**Change:** a bundle type for an embedding model and an index (for example the F5 embeddings with a NumPy or FAISS index); `POST /api/v1/similar` returns the k nearest catalog images with scores.

**Tests:** a tiny index returns the known neighbour first.

**Done when:** the endpoint is in the API docs (G13), the end-to-end test (H4) and the load test (H3).

## Phase H — Testing (Part 3)

### H1 · Test layout, markers and shared fixtures

**Why:** the brief asks for a test pyramid with clear layers, fixtures and test-database setup.

**Change:**

- New folders `tests/integration`, `tests/e2e` and `tests/performance`, with pytest markers `integration`, `e2e` and `performance` registered in `pyproject.toml`. The default run skips the last three.
- Make targets `test-unit`, `test-integration`, `test-e2e` and `test-performance`.
- Shared fixtures in `tests/conftest.py`: a fakeredis client, the SQLite catalog, and a Postgres fixture that creates a throwaway database, runs Alembic migrations and drops it afterwards.
- Existing tests stay where they are.

**Tests:** the marker filters select the right tests; the Postgres fixture skips cleanly when no server is configured.

**Done when:** `make test-unit` matches today's `make tests` and the README explains the layers.

### H2 · Integration tests against Postgres and Redis

**Why:** the brief asks for database, model loading and endpoint integration tests.

**Change:** tests under `tests/integration` that run the app against real Postgres and Redis: prediction rows written per request, migrations up and down, rate limits and cache in Redis, bundle loading from disk, batch jobs through a real worker process.

**Tests:** these are the tests. In CI they use GitHub Actions service containers (H6).

**Done when:** `make test-integration` passes locally against the Compose services and in CI.

### H3 · Load tests and memory profiling with a report

**Why:** the brief asks for stress tests of inference and memory profiling, with a report.

**Change:**

- A Locust file in `tests/performance/` for `/classify`, `/detect` and `/batch`, run headless by `make load-test` for a fixed user count and duration.
- Memory profiling of the API process while loading all bundles and under load (`tracemalloc` snapshots, or `memray` if it installs cleanly), plus the container's peak memory from `docker stats`.
- `benchmarks/api_load_test.md`: requests per second, p50, p95 and p99 latency, error rate, memory per model and in total, the machine used, and the effect of cache hits.

**Tests:** a short smoke run (a few seconds, one user) runs in the performance marker.

**Done when:** the report is committed with numbers from the laptop and the README links it. Run it between Part 1 training runs.

### H4 · End-to-end tests through the Compose stack

**Why:** the brief asks for end-to-end tests.

**Change:** tests under `tests/e2e` that bring up the stack from I4 with tiny bundles, then call the gateway: classify, detect, a similarity query, a batch job through the worker, 401 and 429 responses, `/metrics` blocked at the gateway, and Prometheus showing the target as up.

**Tests:** these are the tests.

**Done when:** `make test-e2e` passes locally and in CI.

### H5 · API coverage top-up

**Why:** the brief targets more than 90% unit coverage of route handlers, services and utilities, with external dependencies mocked.

**Change:** fill gaps in `api/` unit tests after phase G, with ONNX Runtime sessions, Redis and Postgres mocked.

**Tests:** these are the tests.

**Done when:** `api/` line coverage is at least 90% in `make tests`, and CI enforces it.

### H6 · CI jobs for integration, end-to-end and images

**Why:** the brief asks for continuous testing in GitHub Actions.

**Change:** add jobs to `.github/workflows/ci.yml`: integration tests with Postgres and Redis service containers; image builds for `ml-api`, `worker` and `gateway` with layer caching; the end-to-end Compose test; `docker compose config` for both Compose files; the OpenAPI and `requirements.txt` sync checks. Keep the existing lint and unit jobs.

**Tests:** the workflow passes on a PR.

**Done when:** a PR shows each job, and a failing integration test fails the PR.

## Phase I — Containers and orchestration (Part 4)

### I1 · Multi-stage `ml-api` image

**Why:** the brief asks for multi-stage builds, a non-root user, small base images, layer order tuned for caching, and separate images per service. Today's image cannot start (see "What exists today").

**Change:**

- `docker/ml-api/Dockerfile`: a builder stage that installs locked dependencies with uv into a virtual environment, and a slim runtime stage that copies that environment, `api/`, and the catalog code the API imports: `models/__init__.py`, `models/db/`, `configs/database.yml`, `alembic.ini` and `alembic/`, as today's Dockerfile does. The project has no build system, so `uv sync` does not install `models/` into the environment.
- Runtime dependencies are FastAPI, Uvicorn, python-multipart (uploads), ONNX Runtime, NumPy, Pillow, SQLModel, psycopg, PyYAML and Alembic (both imported by `models.db`), Redis and prometheus-client; no torch.
- Keep that list as a locked `serve` dependency group in `pyproject.toml`, installed with `uv sync --frozen --only-group serve`, so the image and the lockfile can't drift. The CI smoke test below catches a missing package.
- Non-root user, read-only root filesystem where possible, a health check on `/health`, and Uvicorn workers from an env var.
- Bundles are mounted read-only at `SERVING_MODELS_DIR`, not baked in.
- Keep a root `Dockerfile`, because the brief's layout lists one: make it build this image, and update `make api-up`.

**Tests:** CI builds the image; a smoke test starts it with tiny bundles and calls `/health` and `/api/v1/classify`.

**Done when:** the image starts, its size is recorded in the PR, and it is well under the size of an image with torch.

### I2 · Worker image

**Why:** the brief asks for a Celery worker service with its own image.

**Change:** `docker/worker/Dockerfile` sharing the builder stage of I1, running `celery -A api.worker worker` as a non-root user, with a health check using `celery inspect ping`.

**Tests:** CI builds the image; the end-to-end test (H4) runs a batch through it.

**Done when:** the worker processes a batch in the Compose stack.

### I3 · Nginx gateway image

**Why:** the brief asks for an API gateway in front of the service.

**Change:** `docker/gateway/Dockerfile` and `nginx.conf`: reverse proxy to `ml-api` with upstream keep-alive, request body size limit, timeouts, a coarse per-IP limit as a first line of defence (tier limits stay in the app), passing and generating `X-Request-ID`, JSON access logs, and blocking `/api/v1/metrics` from outside. TLS is documented as a production step.

**Tests:** `nginx -t` in CI; the end-to-end test checks the proxy, the request id and the blocked metrics path.

**Done when:** all public traffic in the Compose stack goes through the gateway.

### I4 · Full local Compose stack

**Why:** the brief lists api-gateway, ml-api, worker, redis, postgres, prometheus and grafana, with health checks, resource limits, volumes, networks and env-based config.

**Change:**

- `docker-compose.yml` services: `gateway`, `ml-api`, `worker`, `redis`, `postgres`, `prometheus`, `grafana`.
- Every service has a health check, CPU and memory limits sized for the laptop, and `depends_on` conditions on health.
- Two networks: `frontend` (gateway only exposed) and `backend`. Named volumes for Postgres, Redis, Prometheus and Grafana data; bundles mounted read-only.
- All settings from `.env` with defaults in `.env.example`; no secrets in the file.
- Redis, Postgres, Prometheus and Grafana use official images pinned to a version. The brief's "Dockerfile for each service" applies to the three services built here.
- Update `make api-up` and `make api-down`, which target the `api` service today, to the new service names; H4 runs them.
- Keep the `postgres` service name, image, credentials and `pgdata` volume unchanged, so `make db-up` and Part 1 training keep working. Monitoring services use a Compose profile if they don't fit in memory next to training.

**Tests:** `docker compose config` passes; H4 runs against this stack.

**Done when:** `docker compose up -d` brings every service to healthy on the laptop, with memory use recorded in the PR.

### I5 · Prometheus, alert rules and Grafana dashboard

**Why:** the brief prefers Prometheus and Grafana and asks for monitoring and alerting.

**Change:** `monitoring/prometheus/prometheus.yml` scraping `ml-api` and Redis and Postgres exporters if used; `monitoring/prometheus/alerts.yml` with rules for error rate, p95 latency, fallbacks, breaker open and queue depth; Grafana provisioning with a datasource and one dashboard JSON (traffic, latency by model, errors, cache hit rate, rate-limit rejections, queue depth).

**Tests:** `promtool check config` and `promtool check rules` in CI; the dashboard JSON parses.

**Done when:** the dashboard shows live data during the load test, with a screenshot in the PR.

### I6 · `docker-compose.prod.yml`

**Why:** the brief asks for a production Compose file.

**Change:** an override file with no bind mounts or source mounts, replicas for `ml-api` and `worker`, restart policies, secrets from env files or Docker secrets, no published Postgres or Redis ports, log rotation, read-only filesystems, and stricter resource limits.

**Tests:** `docker compose -f docker-compose.yml -f docker-compose.prod.yml config` passes in CI.

**Done when:** the production stack starts with two `ml-api` replicas behind the gateway and shared rate limits.

### I7 · `requirements.txt` export with a sync check

**Why:** the brief's layout and getting-started steps use `pip install -r requirements.txt`, while the project uses uv.

**Change:** `make requirements` runs `uv export` to write `requirements.txt` (CPU torch index noted at the top); CI fails if it is out of date. The README keeps uv as the main path.

**Tests:** the CI check.

**Done when:** `pip install -r requirements.txt` works in a fresh virtual environment.

### I8 · Deployment and scaling guide

**Why:** the brief asks for deployment and scaling documentation and a design for horizontal scaling.

**Change:** `docs/deployment.md`: how to deploy with the production Compose file, configuration and secrets, scaling the stateless API behind the gateway, scaling workers by queue depth, shared state in Redis and Postgres, capacity numbers from H3, backup of Postgres, and how the setup maps to Kubernetes (Deployments, HPA, Ingress) without building it.

**Tests:** none.

**Done when:** every scaling claim cites H3 numbers or a config value.

## Phase J — Submission documents

### J1 · README for the whole submission

**Why:** the brief asks the README to cover architecture and design decisions, setup, API usage, benchmarks, and limitations and future work.

**Change:** build on Part 1 E6: add an architecture diagram of the Compose stack, a quickstart (`docker compose up`, then one `curl`), API usage linking to G13, benchmark links (Part 1 and H3), and a limitations section. List the assumptions made, as the brief asks.

**Tests:** links resolve (a small link check in CI is enough).

**Done when:** a reviewer can go from clone to a classify call by following the README alone.

### J2 · Technical report: architecture and scalability

**Why:** the brief's technical document covers model selection, benchmarks, system architecture and scalability. Part 1 E5 covers the first two.

**Change:** extend E5's report with system architecture decisions (ONNX serving, bundles, Celery, Nginx, Redis), the resilience design (fallbacks, breaker, rate limits), the testing strategy, and scalability with H3 numbers.

**Tests:** none.

**Done when:** every number links to a committed report.

## Running each PR in Cursor

Same as the Part 1 plan's "Running each PR in Cursor", with branches named `parts2-4/<id>-<slug>` and prompts that reference `@docs/plans/parts2_4_plan.md`.

Prefer Cursor cloud agents while the laptop trains. `.cursor/environment.json` installs uv and the locked dependencies on the cloud machine. Cloud agents read the repo from GitHub, so this plan and the setup file must be on `main` first. They have no datasets, trained models or catalog, so G2's real-model check, the F5 index build, the H3 numbers and the human checklist stay on the laptop. Docker PRs (I1–I4, H4) rely on CI for image builds if the cloud machine has no Docker.

### Definition of done for every PR

The Part 1 list applies, plus:

- [ ] No PR imports `torch` from `api/` (G3 adds a test for this).
- [ ] New settings come from environment variables with defaults in `.env.example`; no secrets in code, images or Compose files.
- [ ] Docker changes pass `docker compose config`, and image changes build locally or in CI.
- [ ] Endpoint changes update the examples and the committed OpenAPI file once G13 has merged.

## Open questions

- [x] **Similarity search:** decided Dec 21: required. Part 1 F5 builds the model and G14 serves it.
- [ ] **INT8 for classifiers in serving:** serve FP32 by default (proposed), or offer INT8 as a faster, less accurate option per request?
- [ ] **Monitoring next to training:** if the full stack doesn't fit in 7.5 GB next to a training run, is a Compose profile for Prometheus and Grafana acceptable?
- [ ] **Kubernetes:** is a written mapping in I8 enough, or should there be manifests?

## Human checklist

Steps that need you, in order. Tick each when done.

- [ ] **1. Build bundles:** after Part 1 E3, run `make serving-bundle MODEL=…` for the three Part 1 models, so the API serves the E3 checkpoints.
- [ ] **1b. Build the similarity bundle:** once G14 has merged (it adds the embedding and index bundle type) and Part 1 checklist step 7b is done, build the F5 similarity bundle the way G14 documents.
- [ ] **2. Load test:** between training runs, start the stack and run `make load-test`; commit `benchmarks/api_load_test.md`.
- [ ] **3. Dashboard screenshot:** during the load test, save a Grafana screenshot for the README and J2.
- [ ] **4. Full stack check:** run `docker compose up -d` and `make test-e2e`, then the production file with two API replicas.
- [ ] **5. Postman pass:** import the collection and run it against the gateway.
