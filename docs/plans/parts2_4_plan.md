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

35 PRs in five phases. The critical path is G1 → G3 → R1 → R2 → R3 → I1 → I4 → H4 → I8 → J1. Phase R was added on Dec 21 after a review of waves 0 and 1.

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
| R1 | Fix the API image, 500 responses and shared upload state | S | wave 1 |
| R2 | Typed errors, metrics wiring and one inference flow | M | R1 |
| R3 | One settings module for the API | M | R2 |
| R4 | Async rate limiter on the `limits` library | S | R3 |
| R5 | Preprocessing parity with the training pipeline | S | R2 |
| H1 | Test layout, markers and shared fixtures | S | — |
| H2 | Integration tests against Postgres and Redis | M | G3, G9, G10 |
| H3 | Load tests and memory profiling with a report | M | G3 |
| H4 | End-to-end tests through the Compose stack | M | I4 |
| H5 | API coverage top-up | S | G3–G12 |
| H6 | CI jobs for integration, end-to-end and images | S | H2, H4, I1–I3 |
| I1 | Multi-stage `ml-api` image | M | G3, R1, R3 |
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
| 1R | R1, then R2, then R3 and R5 together | Review fixes. They edit the files wave 2 builds on, so wave 2 starts once R3 has merged. R3 and R5 both change `uv.lock`: rebase the second one and re-run `uv lock`. |
| 2 | G4, G5, G10, G11, H3, I1, I5, R4 | R4 rewrites only `api/middleware/rate_limit.py`, so it can run alongside the rest. |
| 3 | I2, H2, I4, G14 | G14 starts once Part 1 F5 has merged. |
| 4 | I6, H4, H5, G13 | |
| 5 | H6, I8, then J1 and J2 | J1 and J2 wait for Part 1 E5 and E6. |

### Working alongside Part 1 training

- **Leave the Compose Postgres alone while `make part1` runs.** Training writes to that catalog. Keep the `postgres` service definition and its `pgdata` volume unchanged in I4, and test new stacks under another project name (`docker compose -p ml-dev …`) or between training runs.
- **Run heavy jobs between training runs:** image builds (I1–I4), the load test (H3) and the end-to-end stack (H4). Code and unit tests are fine during training.
- **Pull `main` into the training checkout only between models,** because each `make part1` step starts a new Python process.

## Phase R — Fixes from the wave 0–1 review

A review of waves 0 and 1 on `main` at `2cccfbb` (Dec 21) found that each PR is sound on its own: lint passes, docstrings are complete, 123 API tests pass and `api/` coverage is 86%. The problems sit where parallel PRs meet. Hooks built for later PRs were never called, each PR read its own settings, some code rebuilt what a library already does, and the import test passed while the image could not start. Each R PR fixes one group of findings.

### R1 · Fix the API image, 500 responses and shared upload state

**Why:** defects that break the image or the error contract, plus small cleanups in the same files. All small.

**Change:**

- **The image can't start.** `api/middleware/rate_limit.py` imports `redis` at module level, and the root `Dockerfile` does not install it. Add `redis` to the Dockerfile's install list. I1 replaces this list with the locked `serve` group.
- **Make the import test catch this.** `test_api_main_imports_without_torch` in `tests/api/test_onnx_inference.py` blocks only torch and runs in the full venv. Make it block every top-level package that the Dockerfile does not install, so a missing runtime package fails the test.
- **Unhandled errors return plain text.** `RequestLoggingMiddleware` (`api/middleware/request_logging.py`) catches the exception before G7's catch-all handler runs and sends `text/plain` "Internal Server Error". Send the canonical body instead, using `error_body(code="internal_error", …)` from `api/exceptions.py`, with the request id. Remove the now-unreachable `Exception` handler, or keep it with a comment that says when it runs.
- **Per-request global state.** `decode_and_validate_image` (`api/utils/validators.py`) sets and restores Pillow's process-wide `Image.MAX_IMAGE_PIXELS` on every upload, and uploads run in parallel threads. Set it once at startup from the upload limits and remove the per-request set and restore.
- **Remove G6 workarounds.** `resolve_request_id` in `api/exceptions.py` probes for `api.utils.logging` "until G6 merges". G6 has merged, so call `get_request_id()` and fall back to the header.
- **Gateway duplicate header.** `docker/gateway/nginx.conf` adds `X-Request-ID` on top of the API's own. Add `proxy_hide_header X-Request-ID;` in the proxied location.
- **Wrong auth message.** The 503 in `require_api_key` (`api/middleware/auth.py`) says "mutating catalog routes are disabled", but the same check also guards classify and detect. Reword it.

**Tests:** the import test fails with `redis` removed from the allowed set; a route that raises returns the JSON error body with the `X-Request-ID` value; concurrent uploads leave `Image.MAX_IMAGE_PIXELS` unchanged.

**Done when:** `docker build .` succeeds and the container answers `/health`, or CI builds the image if the agent has no Docker.

### R2 · Typed errors, metrics wiring and one inference flow

**Why:** the inference code doesn't use the shared pieces that G6, G7 and G8 added, and the two inference routers are copies.

**Change:**

- **Typed errors.** `api/services/` raises FastAPI `HTTPException` today, and `resolve_serving_bundle` picks 404 or 422 by checking whether the message starts with `"No "`. Give `ModelService` specific exceptions (bundle not found, ambiguous request, bad metadata). The services then raise G7's `ModelNotFound`, `ModelUnavailable` or a validation error, and nothing under `api/services/` imports `fastapi`.
- **One inference flow.** Move the duplicated `_model_service` helper into `api/deps.py` as a `get_model_service` dependency. Move the shared steps of `classify_image` and `detect_image` into one function in `inference_service.py`: resolve the bundle, check the catalog, replay idempotent requests, run, log, build the response. Each router keeps only its own form fields.
- **Metrics.** Call `observe_inference_duration` from G8's helpers around every ONNX Runtime run, labelled with model, version and format.
- **Access-log fields.** Set `model`, `version` and `format` on `request.state`, so G6's access line carries them. R4 sets `user_tier`.
- **Type ignores.** Remove the five `# type: ignore` comments in `api/services/model_service.py` by narrowing types after validation. Drop the task check that `models.serving_metadata` already does.

**Tests:** an unknown model returns 404 with `code: model_not_found`, and an ambiguous request returns 422, both without string matching. A classify request adds an `inference_duration_seconds` sample, and its access log line includes model, version and format. Existing classify and detect tests pass unchanged.

**Done when:** `grep -rn "fastapi" api/services` finds nothing, and the two routers hold no duplicated logic.

### R3 · One settings module for the API

**Why:** the API reads environment variables in five places, each in its own way: `serving_settings.py`, `auth.py` and `rate_limit.py` (each with its own fingerprint cache), `validators.py` (re-read on every upload) and `api/deps.py` (database settings reloaded on every request).

**Change:**

- Add `api/settings.py` with a `pydantic-settings` `BaseSettings` that holds serving, upload limit, API key, rate limit and Redis settings. Use the same environment variable names, so `.env.example` and Compose keep working.
- Load it once in the lifespan, store it on `app.state`, and expose it through a `get_settings` dependency. Tests override that dependency rather than patch `os.environ`.
- Load database settings once at startup too; `get_db_session` reuses them.
- Delete the per-module env parsing and fingerprint caches. Changing a key file then needs a restart, so say so in `.env.example`.
- `models/db/settings.py` stays as it is, because the training scripts use it without FastAPI.

**Tests:** the settings tests cover defaults, invalid values (a clear error at startup, not on the first request) and the overrides that tests use. The existing auth, rate limit, upload and serving tests pass through the new dependency.

**Done when:** `grep -rn "os.environ" api/` finds only `api/settings.py` and the multiprocess Prometheus setup.

### R4 · Async rate limiter on the `limits` library

**Why:** `api/middleware/rate_limit.py` is 540 lines of hand-written sliding-window code. It makes blocking Redis calls inside async middleware, which stalls every request while Redis is slow. It is also the only middleware built on `BaseHTTPMiddleware`; G6 and G8 chose plain ASGI middleware so context variables reach the routes.

**Change:**

- Replace the window code with the `limits` library (the one slowapi is built on): its async Redis moving window, with in-memory storage as the fallback.
- Keep the tiers, the key hashing from G9, the headers and the canonical 429 body.
- Rewrite the middleware as plain ASGI middleware, like `RequestLoggingMiddleware`.
- Call `inc_rate_limit_rejection(tier=…)` on every 429. Set `user_tier` on `request.state` for the access log.
- When Redis is unreachable, log one warning per outage and report it to G5's health check. With several Uvicorn workers the in-memory fallback multiplies each limit by the worker count; say so in the docstring and in `.env.example`.

**Tests:** keep G9's behaviour tests (limits per tier, headers, 429 body, fallback with Redis down); a 429 increments `rate_limit_rejections_total`; a slow Redis does not block a request on another route.

**Done when:** the module is well under half its current length and no sync Redis client remains in `api/`.

### R5 · Preprocessing parity with the training pipeline

**Why:** serving resizes images with Pillow's bilinear filter (`preprocess_image` in `api/services/inference_service.py`). Training's validation pipeline uses Albumentations `Resize`, which uses OpenCV linear interpolation. The two match when enlarging small images, but differ when shrinking large uploads, because Pillow smooths and OpenCV does not. G3's parity test gives both models the same already-resized tensor, so it never checks resizing.

**Change:**

- Resize with `cv2.resize(..., interpolation=cv2.INTER_LINEAR)` for classifiers, and match Ultralytics' `LetterBox` for YOLO (OpenCV resize, its padding rounding, fill 114).
- Add `opencv-python-headless` as a direct dependency; it is already in the lock through Albumentations. Add it to I1's runtime list.
- Replace the Python greedy NMS loop with `cv2.dnn.NMSBoxesBatched`, keeping the class-aware results.

**Tests:** for a large and a small fixed image, `preprocess_image` output matches the recipe's validation pipeline from `models.data.transforms.load_transform_recipe` to within 1e-3. YOLO letterbox geometry matches Ultralytics' on a non-square image (skip if `ultralytics` is missing). The NMS test from G3 passes unchanged.

**Done when:** the parity tests pass, and the real-model top-1 through the API matches `models/validate` on a few validation images. This last check runs on the laptop, so put it in the PR description as a human step.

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
- **Inference keeps serving when Postgres is down**. Today every classify or detect request reads the catalog and writes a prediction before it returns, so a database outage fails inference with 503. Resolve each bundle's catalog row once at startup, and make the prediction write best-effort: log a warning and count `prediction_log_failures_total` without failing the request. G11 may move the write to a Celery task.
- Raise R2's typed errors (`ModelUnavailable` and so on); don't add a new error path.

**Tests:** a corrupt INT8 file falls back to FP32; repeated failures open the breaker; Redis down still serves with a warning in health; Postgres down still serves a prediction, with health showing the database as unreachable.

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

- `docker/ml-api/Dockerfile`: a builder stage that installs locked dependencies with uv into a virtual environment, and a slim runtime stage that copies that environment, `api/`, and the catalog code the API imports: `models/__init__.py`, `models/serving_metadata.py`, `models/db/`, `configs/database.yml`, `alembic.ini` and `alembic/`, as today's Dockerfile does. The project has no build system, so `uv sync` does not install `models/` into the environment.
- Runtime dependencies are FastAPI, Uvicorn, python-multipart (uploads), ONNX Runtime, NumPy, Pillow, SQLModel, psycopg, PyYAML and Alembic (both imported by `models.db`), Redis, prometheus-client, pydantic-settings (R3), `limits` (R4) and opencv-python-headless (R5); no torch.
- Keep that list as a locked `serve` dependency group in `pyproject.toml`, installed with `uv sync --frozen --only-group serve`, so the image and the lockfile can't drift. Make R1's import test read its allowed packages from the `serve` group, so the test, the image and the lock share one list. The CI smoke test below catches a missing package.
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

### Automated pipeline (from Dec 22)

From wave 2 on, PRs run as Claude Code cloud sessions (to save Cursor tokens for Bugbot), and one local Claude Code session on the laptop runs the pipeline end to end:

1. **Build.** A cloud session implements one PR on `parts2-4/<id>-<slug>` from the latest `main`, runs lint, `make check-requirements` and the API tests, and pushes the branch.
2. **Open.** The local session opens the PR with `gh`, using the session's title and description.
3. **Review.** CI and Bugbot run. The local session sends any Bugbot findings or CI failures back to the cloud session, which fixes them and pushes. Bugbot resolves its threads when it re-reviews.
4. **Verify.** On the laptop: lint, requirements in sync, tests, image build and boot for image changes, `promtool` for monitoring changes, and the merge order against other open branches.
5. **Merge.** Once CI is green, every Bugbot thread is resolved and the laptop checks pass, the local session squash-merges the PR. It never uses GitHub auto-merge and never pushes to `main` directly.
6. **Next.** It asks waiting sessions to rebase and starts the next PRs once their dependencies have merged, following the waves above.

The pipeline stops for the user on:

- PRs that touch auth or API keys, CI workflows (`.github/`) or decisions recorded in this plan;
- work that needs the laptop's compute (Part 1 training and sweeps, `make part1`, serving bundles);
- the final write-ups J1 and J2;
- a PR still failing after two fix rounds, or a conflict where both sides change behaviour.

### Definition of done for every PR

The Part 1 list applies, plus:

- [ ] No PR imports `torch` from `api/` (G3 adds a test for this).
- [ ] New settings come from environment variables with defaults in `.env.example`; no secrets in code, images or Compose files.
- [ ] Docker changes pass `docker compose config`, and image changes build locally or in CI.
- [ ] Endpoint changes update the examples and the committed OpenAPI file once G13 has merged.
- [ ] Use the shared pieces, don't add parallel ones: typed errors from `api/exceptions.py`, settings from `api/settings.py` (after R3), metric helpers from `api/middleware/monitoring.py`, the request id from `api.utils.logging.get_request_id`. Nothing under `api/services/` imports `fastapi`.
- [ ] A hook added for a later PR names that PR, and the later PR uses it. Remove compatibility code for a PR once that PR has merged.
- [ ] Prefer a maintained library to hand-written infrastructure (rate limiting, NMS, settings), unless the PR says why not.

## Open questions

- [x] **Similarity search:** decided Dec 21: required. Part 1 F5 builds the model and G14 serves it.
- [ ] **INT8 for classifiers in serving:** serve FP32 by default (proposed), or offer INT8 as a faster, less accurate option per request?
- [ ] **Monitoring next to training:** if the full stack doesn't fit in 7.5 GB next to a training run, is a Compose profile for Prometheus and Grafana acceptable?
- [ ] **Kubernetes:** is a written mapping in I8 enough, or should there be manifests?
- [x] **Catalog reads without a key**: decided Dec 21: key required for prediction reads. `GET` catalog and prediction routes needed no API key, so anyone who could reach the API could read the prediction history. G4 requires a key for `/api/v1/predictions` and leaves dataset and model listings open.
- [ ] **Dev tools in `requirements.txt`**: `uv export` includes the dev group, so pytest, ruff and fakeredis are in it. Proposed: export with `--no-dev`, and add `requirements-dev.txt` if the brief's reviewers want to run the tests with pip. Folds into I7's check.

## Human checklist

Steps that need you, in order. Tick each when done.

- [ ] **1. Build bundles:** after Part 1 E3, run `make serving-bundle MODEL=…` for the three Part 1 models, so the API serves the E3 checkpoints.
- [ ] **1b. Build the similarity bundle:** once G14 has merged (it adds the embedding and index bundle type) and Part 1 checklist step 7b is done, build the F5 similarity bundle the way G14 documents.
- [ ] **2. Load test:** between training runs, start the stack and run `make load-test`; commit `benchmarks/api_load_test.md`.
- [ ] **3. Dashboard screenshot:** during the load test, save a Grafana screenshot for the README and J2.
- [ ] **4. Full stack check:** run `docker compose up -d` and `make test-e2e`, then the production file with two API replicas.
- [ ] **5. Postman pass:** import the collection and run it against the gateway.
