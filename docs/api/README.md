# API guide

The ML API serves image classification, object detection and image similarity
search on ONNX Runtime, with batch jobs, model versions, a result cache, fallbacks, a model catalog and
a prediction log. This guide covers how to call it. Each section links to the
code for the details.

| What | Where |
| --- | --- |
| Interactive docs (examples on every route) | `http://localhost:8000/docs`, or `/redoc` |
| OpenAPI 3.1 spec | [`openapi.json`](openapi.json) (also served at `/openapi.json`) |
| Postman v2.1 collection | [`postman_collection.json`](postman_collection.json) |
| Example payloads | [`api/models/examples.py`](../../api/models/examples.py) |
| Error examples | [`api/openapi.py`](../../api/openapi.py) |

All examples below go through the gateway, which `make api-up` publishes
on port 8000:

```bash
make api-up
```

```bash
export BASE=http://localhost:8000 API_KEY='<a key from .env>'
```

## Authentication, roles and tiers

Clients send a plaintext key in the `X-API-Key` header. The API stores only
SHA-256 hashes, each with a role and a tier. The role sets which routes the key
may call, and the tier sets its rate limit. Code:
[`api/middleware/auth.py`](../../api/middleware/auth.py) and
[`api/middleware/rate_limit.py`](../../api/middleware/rate_limit.py).

**Routes that need no key:**

- `GET /health` and `GET /api/v1/health`
- `GET /api/v1/models`
- `GET /api/v1/metrics`, which the gateway blocks (see [Metrics](#metrics))

Every other route needs a key, and the key's role decides which ones it may call:

| Role | Classify, detect, similar, batch | `/api/v1/catalog/...` (datasets, models, prediction log) |
| --- | --- | --- |
| `inference` | yes | no: 403 `forbidden`, for reads as well as writes |
| `admin` | yes | yes |

In `/docs` these routes show a lock; click **Authorize** to set the key.

**Configuring keys.** Set these in `.env`; the API reads them once at startup,
so restart it after a change.

| Variable | Format |
| --- | --- |
| `API_KEYS` | `<sha256>:<tier>[:<role>]` entries, comma- or newline-separated. Without a role, the key is an `inference` key |
| `API_KEYS_FILE` | One `<sha256>:<tier>[:<role>]` per line, `#` comments allowed. Not passed into Compose, because a host path does not exist in the container; use `API_KEYS` there |
| `API_KEY` | One plaintext key for local use, given the tier in `API_KEY_DEFAULT_TIER` (default `free`) and the role in `API_KEY_DEFAULT_ROLE` (default `admin`). If the same key is also listed as a hash, the hash entry's tier and role apply |

Hash a key with `printf %s "$KEY" | sha256sum`. Tiers are `free`, `pro` and
`internal`. An unknown tier or role stops the API at startup.

**Rate limits.** Each key gets its tier's limit per moving window. Counts live
in Redis, so all API workers share them.

| Tier | Default requests per `RATE_LIMIT_WINDOW_SECONDS` (60) |
| --- | --- |
| `free` | 60 |
| `pro` | 600 |
| `internal` | 6000 |

- Override the limits with `RATE_LIMIT_TIERS=free:30,pro:300`.
- Responses to keyed requests carry `X-RateLimit-Limit`, `X-RateLimit-Remaining`
  and `X-RateLimit-Reset`.
- Over the limit, the API answers 429 `rate_limited` with `Retry-After`.
- Any request with a valid key counts, including requests to open routes.
  Health and metrics never count.
- When Redis is down, each API worker counts in its own memory, so a key can
  make up to N times its limit with N workers.

Without a valid key: 401 `unauthorized`. With a valid key that lacks the
`admin` role, catalog routes answer 403 `forbidden`. With no keys configured at
all, keyed routes answer 503 `service_unavailable`. The upload routes
(classify, detect, similar and `POST /api/v1/batch`) check the key before they
read the request body, so a malformed upload without a valid key also gets 401.

The gateway also limits each client IP to 20 requests per second (burst 40) as
a first line of defence. Its 429 comes from nginx, not in the API's error
format.

## Endpoints

| Method and path | Key | Purpose |
| --- | --- | --- |
| `GET /api/v1/health` | no | Model, database and Redis health |
| `GET /api/v1/models` | no | Serving models, versions, formats and metrics |
| `POST /api/v1/classify` | yes | Classify one image |
| `POST /api/v1/detect` | yes | Detect objects in one image |
| `POST /api/v1/similar` | yes | The catalog images most similar to one image |
| `POST /api/v1/batch` | yes | Many images through one model |
| `GET /api/v1/batch/{job_id}` | yes | Status and results of a queued batch |
| `GET, POST /api/v1/catalog/datasets` | admin | List or register datasets |
| `GET /api/v1/catalog/datasets/{dataset_id}`, `.../by-slug/{slug}` | admin | One dataset |
| `GET /api/v1/catalog/models`, `.../{model_id}` | admin | Catalog model records |
| `POST /api/v1/catalog/models/{model_id}/alias`, `.../retire` | admin | Change a catalog record |
| `GET, POST /api/v1/catalog/predictions`, `.../batch`, `.../{prediction_id}` | admin | Prediction log |
| `GET /api/v1/metrics` | no | Prometheus metrics (internal only) |

`openapi.json` has every parameter, response and example.

**Health:**

```bash
curl -s "$BASE/api/v1/health"
```

**Models and versions:**

```bash
curl -s "$BASE/api/v1/models"
```

**Classify.** `model` picks the serving model (required when several
classifiers are loaded), `version` picks a version, and `top_k` sets how many
classes come back:

```bash
curl -s "$BASE/api/v1/classify" -H "X-API-Key: $API_KEY" \
  -F file=@docs/api/sample.jpg \
  -F model=efficientnet_b0_tiny_imagenet -F top_k=3
```

**Detect.** `conf` and `iou` set the YOLO thresholds:

```bash
curl -s "$BASE/api/v1/detect" -H "X-API-Key: $API_KEY" \
  -F file=@docs/api/sample.jpg -F model=yolov8n_detection -F conf=0.3
```

Both return the model, `version` and `variant` (format) that answered, the
latency, the prediction, and the flags `cached` and `degraded`. Send
`idempotency_key` (or `request_id`) to make a retry replay the stored
prediction instead of running inference again (see [Retries](#retries)).

**Similar images**. `k` (1 to 100, default 10) sets how many catalog
images come back, most similar first; `model` picks the similarity index when
several are loaded:

```bash
curl -s "$BASE/api/v1/similar" -H "X-API-Key: $API_KEY" \
  -F file=@docs/api/sample.jpg \
  -F model=efficientnet_b0_tiny_imagenet_similarity -F k=5
```

Each neighbour has its `rank`, `image_id` (the path under the dataset root),
cosine `score` (1 is identical), and class `label` and `label_name`. The
response also names the index `version`, the embedder `variant`, the
`index_size`, and the flags `cached` and `degraded`. Similarity queries are not
written to the prediction log. With no index loaded the route answers 404
`model_not_found`. See [Similarity indexes](#similarity-indexes) for how an
index is served.

**Batch** (see [Batch jobs](#batch-jobs)):

```bash
curl -s "$BASE/api/v1/batch" -H "X-API-Key: $API_KEY" \
  -F task=classify -F model=efficientnet_b0_tiny_imagenet \
  -F files=@docs/api/sample.jpg -F files=@docs/api/sample.jpg
```

**Catalog and prediction log** (these need a key with the `admin` role):

```bash
curl -s "$BASE/api/v1/catalog/models?status=active" -H "X-API-Key: $API_KEY"
```

```bash
curl -s "$BASE/api/v1/catalog/predictions?limit=5" -H "X-API-Key: $API_KEY"
```

```bash
curl -s "$BASE/api/v1/catalog/datasets" -H "X-API-Key: $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"slug": "tiny-imagenet", "display_name": "Tiny ImageNet 200",
       "format": "tiny_imagenet", "root_uri": "datasets/tiny-imagenet-200"}'
```

Registering a dataset needs `root_uri` to exist on the API host; the API
container has no datasets, so through the gateway it answers 422.

## Errors

Every error from the API has one body
([`api/exceptions.py`](../../api/exceptions.py)):

```json
{"error": {"code": "model_not_found", "message": "No loaded classification bundle named 'resnet18'; available=[...]", "request_id": "3f2b6c1e-..."}}
```

`request_id` matches the `X-Request-ID` response header; send your own
`X-Request-ID` to set it. The same id is in the gateway log, the API log and
the prediction row, and an unexpected error's stack trace is logged under it.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `invalid_image` | Not a decodable image, too small or too large in pixels, empty, or a bad zip |
| 400 | `bad_request` | A batch with no images or more than `API_MAX_BATCH_IMAGES` |
| 401 | `unauthorized` | `X-API-Key` missing or unknown |
| 403 | `forbidden` | The key is valid but lacks the `admin` role the catalog needs |
| 404 | `model_not_found` | No loaded model or version matches; the message lists what is loaded |
| 404 | `job_not_found` | Unknown batch job, one submitted with another API key, or its results expired |
| 404 | `not_found` | No catalog dataset, model or prediction with that id |
| 409 | `conflict` | The dataset slug and version are already registered |
| 413 | `payload_too_large` | The image or the batch is over its byte limit |
| 415 | `unsupported_media_type` | Content type not allowed, or it does not match the real format |
| 422 | `validation_error` | A missing or out-of-range field; also an ambiguous model choice |
| 429 | `rate_limited` | The key's tier limit is used up; see `Retry-After` |
| 500 | `internal_error` | Unexpected error; no trace in the body |
| 503 | `model_unavailable` | Every format of the version is failing; see `Retry-After` |
| 503 | `batch_unavailable` | Redis or the Celery broker is unreachable |
| 503 | `service_unavailable` | No API keys configured, or the catalog database is turned off |

`/docs` shows an example of each error on the routes that return it. The
gateway's own errors (403 on metrics, 413 over 32 MB, its per-IP 429, and
502/504 when ml-api is down) come from nginx in its own format.

**Upload limits** ([`api/utils/validators.py`](../../api/utils/validators.py)):

| Variable | Default | Error |
| --- | --- | --- |
| `API_MAX_IMAGE_BYTES` | 5 MiB | 413 |
| `API_MIN_IMAGE_SIDE` | 16 px | 400 |
| `API_MAX_IMAGE_SIDE` | 4096 px | 400 |
| `API_MAX_IMAGE_PIXELS` | 89,478,485 (decompression-bomb limit) | 400 |
| `API_MAX_BATCH_IMAGES` | 100 | 400 |
| `API_MAX_BATCH_BYTES` | 50 MiB | 413 |

Allowed formats are JPEG, PNG, WebP and BMP, checked from the file bytes, not
only the content type. Through the gateway, a request body is also capped at
32 MB (`client_max_body_size`), below the default batch limit, so a larger
batch gets nginx's 413 before it reaches the API.

## Retries

Classify and detect take an optional `idempotency_key` and `request_id`. If a
prediction by the same model is already stored under either value, the API
returns it with the same `prediction_id` and doesn't run inference again. Code:
`run_inference` in
[`api/services/inference_service.py`](../../api/services/inference_service.py).

- **Both values are private to your API key.** Another client can use the same
  value and gets its own prediction. A replacement key counts as a new client.
- **The response returns the `request_id` you sent** with that request.
- **The prediction log stores a hash** of the API key's hash and the value, not
  the value itself. `GET /api/v1/catalog/predictions?request_id=` therefore
  doesn't find a classify or detect request by the id it was sent. Send an
  `X-Request-ID` header and filter on `correlation_id` instead:

  ```bash
  curl -s "$BASE/api/v1/catalog/predictions?correlation_id=<X-Request-ID>" -H "X-API-Key: $API_KEY"
  ```

  Rows logged directly with `POST /api/v1/catalog/predictions` keep their
  `request_id` and `idempotency_key` as sent, and the `request_id` filter finds
  them.

**Upgrading from a version that shared these values between clients:** a retry
of a request made before the upgrade runs inference again and logs a second
row. Batch jobs queued before the upgrade return 404 `job_not_found`, because
they have no recorded owner; submit them again.

## Batch jobs

`POST /api/v1/batch` takes several `files` (images, or zip archives of images)
for one `task` (`classify` or `detect`) and one model
([`api/routers/batch.py`](../../api/routers/batch.py)).

1. **Small batches run inline.** Up to `BATCH_INLINE_MAX_IMAGES` images
   (default 8) are processed in the request; the response is 200 with
   `mode: "inline"`, `status: "completed"` and every result in `items`.
2. **Larger batches are queued.** The response is 202 with `mode: "queued"`,
   `status: "queued"`, a `job_id`, and a `Location` header pointing at the job.
   The Celery worker ([`api/worker.py`](../../api/worker.py)) runs the images.
3. **Poll the job.** `GET /api/v1/batch/{job_id}` returns `status` (`queued`,
   `running`, `completed` or `failed`), progress (`processed`, `succeeded`,
   `failed` out of `total`) and the results so far.
4. **Only the API key that submitted a job can read it.** With any other key the
   job returns 404 `job_not_found`, the same as an unknown id.
5. **Results expire** after `BATCH_RESULT_TTL_SECONDS` (default 24 hours); the
   job then returns 404 `job_not_found`.
6. **Interrupted jobs continue.** If a worker dies during a job, the job stays
   `running` until another worker takes it over. That happens within two
   minutes after `BATCH_VISIBILITY_TIMEOUT_SECONDS` (default 10 minutes) has
   passed. Images that already have a result are not processed again.

```bash
curl -si "$BASE/api/v1/batch" -H "X-API-Key: $API_KEY" \
  -F task=detect -F model=yolov8n_detection -F files=@images.zip | grep -i '^location'
```

```bash
curl -s "$BASE/api/v1/batch/<job_id>" -H "X-API-Key: $API_KEY"
```

One bad image fails only its own item, with an `error` code and message in the
[error format](#errors) above; the job still completes. Each prediction is logged with the job id.
If Redis or the broker is down, a queued batch answers 503 `batch_unavailable`.

## Model versions

`GET /api/v1/models` lists each serving model with its versions, formats, input
size, load state and the validate metrics from its bundle
([`api/services/model_service.py`](../../api/services/model_service.py)).

- Send `model` and optionally `version` on classify, detect, similar and batch.
- Without `version`, the model's `default_version` answers: the version pinned
  in `SERVING_VERSION_PINS` (for example `resnet50_cifar100=2`), else the
  newest loaded version.
- The response's `version` and `variant` say which version and format
  answered.
- An unknown model or version returns 404 `model_not_found` listing what is
  loaded. Leaving out `model` when several models of the task are loaded
  returns 422 `validation_error`.
- `SERVING_FORMAT_OVERRIDES` (for example `yolov8n_detection=int8`) changes a model's
  default format.

### Similarity indexes

A similarity index is served like any other model
([`api/services/model_service.py`](../../api/services/model_service.py)).
`make similarity` writes the index directory; copy it whole into
the bundles directory as `<name>/<version>/`, for example:

```bash
cp -r models/artifacts/efficientnet_b0_tiny_imagenet/similarity/index \
  serving/models/efficientnet_b0_tiny_imagenet_similarity/1
```

The API finds it by its `index.json` (classifier and detector bundles have a
`metadata.json` instead), loads the index with
`models.similarity.index.load_similarity_index`, and loads the embedder graphs
`model_fp32.onnx` and `model_int8.onnx` next to it. Queries go through the
index's `preprocessing` block and the FP32 embedder by default, because the
index holds FP32 embeddings. `SERVING_FORMAT_OVERRIDES=<name>=int8` switches
queries to the INT8 embedder; if that graph fails, FP32 answers with
`degraded: true`. `GET /api/v1/models` lists the index with task
`similarity`; its `model_id` is the catalog id of the checkpoint the embedder
came from. Restart the API after adding an index.

## Caching

With Redis up, results are cached
([`api/services/cache_service.py`](../../api/services/cache_service.py)).
The key is the SHA-256 of the image bytes plus the model, version, format and
request options (`top_k`, `conf`, `iou`, `k`), so changing any of them misses.

- A cached response has `cached: true`; its `latency_ms` is the original
  inference time.
- `GET /api/v1/models` is cached too, and says so in `cached`.
- Entries expire after `CACHE_TTL_SECONDS` (default 3600).
  `CACHE_ENABLED=false` turns caching off.
- When Redis is down, the API skips the cache without errors.

## Fallbacks and degraded health

The API keeps serving through partial failures
([`api/services/fallback.py`](../../api/services/fallback.py),
[`api/services/health_service.py`](../../api/services/health_service.py)).

| Failure | What the API does | What the client sees |
| --- | --- | --- |
| The INT8 graph fails to load or raises | Retries the request on FP32 | 200 with `degraded: true`, `variant: "fp32"` |
| A format keeps failing | After `SERVING_BREAKER_FAILURES` (5) failures in `SERVING_BREAKER_WINDOW_SECONDS` (60), its circuit breaker skips it for `SERVING_BREAKER_COOLDOWN_SECONDS` (30) | Fallback as above |
| No format of a version can serve | Answers at once instead of trying | 503 `model_unavailable` with `Retry-After` |
| Postgres is unreachable | Serves from catalog rows read at startup; the prediction write is skipped and counted in `prediction_log_failures_total` | 200 with `prediction_id: null`; idempotent replay is off |
| Redis is unreachable | No cache, per-worker rate limits, no queued batches | Normal responses; queued batches get 503 `batch_unavailable` |

FP32 never falls back to INT8.

`GET /api/v1/health` reports each model version as `ok`, `degraded` (a fallback
format serves) or `unavailable`, plus `database` and `redis` status and a
warning per problem. It answers 200 for `ok` and `degraded`, so a degraded
instance stays in rotation, and 503 only when no model can serve.

## Metrics

`GET /api/v1/metrics` serves Prometheus metrics: requests, inference latency by
model, version and format, fallbacks, cache hits, rate-limit rejections, batch
queue depth and whether Redis and Postgres are reachable ([`api/middleware/monitoring.py`](../../api/middleware/monitoring.py)).

The gateway answers **403** on this path
([`docker/gateway/nginx.conf`](../../docker/gateway/nginx.conf)), so it is not
public. Prometheus scrapes `ml-api:8000` directly inside the Compose network
([`monitoring/prometheus/prometheus.yml`](../../monitoring/prometheus/prometheus.yml)).
For that reason the Postman collection leaves the route out.

## Postman

Import [`postman_collection.json`](postman_collection.json) into Postman, or
run it with Newman against `make api-up`:

```bash
npx newman run docs/api/postman_collection.json --env-var apiKey="$API_KEY" --working-dir .
```

- `baseUrl` defaults to the gateway, `http://localhost:8000`. Set `apiKey`
  in the collection variables or pass it as above.
- The collection sends the key only to routes that need it.
- Uploads use [`sample.jpg`](sample.jpg); `--working-dir .` from the repo root
  finds it. In the Postman app, set the working directory to the repo root or
  pick a file.
- `sample.jpg` is `coffee.png` from
  [scikit-image](https://scikit-image.org), saved as a JPEG. Rachel Michetti
  took the photo, courtesy of Pikolo Espresso Bar, and released it under CC0.
- Every request has a test that its status is one the spec documents.
- The batch request sends two images, so it runs inline. Add files past
  `BATCH_INLINE_MAX_IMAGES` to get a 202; the collection then saves `job_id`
  for **Get Batch**.
- Path variables (`dataset_id`, `model_id`, `prediction_id`, `slug`) default
  to the example ids, which do not exist in a fresh catalog, so those requests
  answer 404. Set them to real ids to fetch real rows. The alias and retire
  requests change the catalog record they point at.
- **Register Dataset** answers 422 against the Compose stack, because no
  dataset folder is mounted in the API container.

## Keeping the docs current

The spec and the collection are generated, and tests fail when either is
stale (`tests/api/test_api_docs.py`). After an endpoint change:

1. Add or update the route's examples in `api/models/examples.py`, and its
   errors through `error_responses(...)` from `api/openapi.py`.
2. Run `make postman`, which writes `openapi.json` from the app and then the
   collection from `openapi.json`.
3. Commit both files.
