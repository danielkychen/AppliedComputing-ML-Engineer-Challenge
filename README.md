# Applied Computing — ML Engineer Challenge

This project trains three computer vision models and serves them behind a production-style API: image classification, object detection and image similarity search. Everything was trained, tested and measured on a two-core laptop CPU, with no GPU.

- **Models:** ResNet-50, EfficientNet-B0 and YOLOv8n, exported to ONNX and INT8, then checked for accuracy, drift and regressions.
- **API:** FastAPI on ONNX Runtime, with API keys, rate limits, a result cache, batch jobs, model versions and fallbacks.
- **Operations:** a Docker Compose stack with a gateway, a worker, Prometheus and Grafana, and a second Compose file for production.

## Quickstart

Train small smoke versions of all three models, then serve one. You need [uv](https://docs.astral.sh/uv/) and Docker with Compose and Buildx.

```bash
cp -n .env.example .env   # then set API_KEY in .env to any value
make demo
```

```bash
make serving-bundle MODEL=efficientnet_b0_tiny_imagenet
make api-up
```

```bash
curl -s http://localhost:8000/api/v1/classify -H "X-API-Key: <your API_KEY>" \
  -F file=@docs/api/sample.jpg
```

`make demo` downloads about 1.5 GB of datasets and runs the whole training pipeline with small settings. After the downloads, that took about 40 minutes on a two-core laptop. The smoke models are barely trained, so expect poor predictions.

> **If you already have fully trained models in the catalog,** `make demo` gives its smoke models the `production_ready` alias instead. `make benchmarks` then stops and says how to restore the full versions.

## Architecture

```mermaid
flowchart LR
    client[Client] -->|port 8000| gateway[gateway<br/>Nginx]
    subgraph backend [Internal network]
        api[ml-api<br/>FastAPI + ONNX Runtime]
        worker[worker<br/>Celery + ONNX Runtime]
        redis[(redis<br/>cache, rate limits, job queue)]
        pg[(postgres<br/>model catalog, prediction log)]
        prom[prometheus]
        grafana[grafana]
    end
    gateway --> api
    api --> redis
    api --> pg
    worker --> redis
    worker --> pg
    prom -.->|scrapes| api
    grafana -.-> prom
    training[Training pipeline<br/>on the host] --> pg
    training -->|serving bundles| api
    training -->|serving bundles| worker
```

A request passes the gateway's per-address limit, then the API checks the key and its rate limit, validates the image, and looks for a cached result. If there is none, it runs the model and logs the prediction. Batches of more than 8 images go to the worker through Redis.

### Design decisions

| Decision | Why |
| --- | --- |
| Serve ONNX Runtime, not PyTorch | 1.5 to 2.6 times faster on this CPU with the same accuracy, and the API image needs no PyTorch |
| FP32 for the classifiers, INT8 for YOLOv8n | INT8 costs the classifiers too much accuracy on this CPU ([why](docs/technical_report.md#why-int8-hurts-the-classifiers)) |
| Models ship as [serving bundles](serving/README.md), mounted read-only | A new model needs no image rebuild, and every replica serves the same files |
| Postgres is the source of truth for model versions | Every prediction traces back to a training run, dataset and commit ([lineage](docs/lineage.md)) |
| Shared state lives in Redis and Postgres | API replicas hold no user data, so they can be added or restarted freely |
| Keep answering when something fails | INT8 falls back to FP32, and single images are still served without Redis or Postgres ([fallbacks](docs/api/README.md#fallbacks-and-degraded-health)) |
| API keys with tiers, not user accounts | Enough for service-to-service calls; only hashes are stored when `API_KEYS` is used |

The [technical report](docs/technical_report.md) has separate, more detailed diagrams of the [training pipeline](docs/technical_report.md#part-1-pipeline) and the [deployed system](docs/technical_report.md#serving-architecture). It covers model choice, optimisation, architecture and scalability, and the [deployment guide](docs/deployment.md) covers scaling.

## Using the API

Set `API_KEY` to the key in your `.env`, then:

```bash
curl -s http://localhost:8000/api/v1/models
```

```bash
curl -s http://localhost:8000/api/v1/classify -H "X-API-Key: $API_KEY" \
  -F file=@docs/api/sample.jpg -F model=efficientnet_b0_tiny_imagenet -F top_k=3
```

```bash
curl -s http://localhost:8000/api/v1/detect -H "X-API-Key: $API_KEY" \
  -F file=@docs/api/sample.jpg -F model=yolov8n_detection
```

| Endpoint | Purpose |
| --- | --- |
| `POST /api/v1/classify` | Classify one image |
| `POST /api/v1/detect` | Find objects in one image |
| `POST /api/v1/similar` | Find the most similar training images |
| `POST /api/v1/batch`, `GET /api/v1/batch/{job_id}` | Send many images, and poll a queued job |
| `GET /api/v1/models`, `GET /api/v1/health` | Loaded models, and service health |

Similarity search also needs an index, which `make similarity` builds ([how](docs/training_guide.md#similarity-search)). Interactive docs are at `http://localhost:8000/docs`. The [API guide](docs/api/README.md) covers every endpoint, authentication, rate limits, errors and the Postman collection.

## Benchmarks

### Models

| Model | Data | Score | Recommended format | p50 latency | Speed-up over PyTorch |
| --- | --- | ---: | --- | ---: | ---: |
| [ResNet-50](docs/model_cards/resnet50_cifar100_head_only.md) | CIFAR-100 | 0.784 top-1 | FP32 ONNX | 52.8 ms | 1.7× |
| [EfficientNet-B0](docs/model_cards/efficientnet_b0_tiny_imagenet.md) | Tiny ImageNet | 0.526 top-1 | FP32 ONNX | 11.3 ms | 2.6× |
| [YOLOv8n](docs/model_cards/yolov8n_detection.md) | COCO sample | 0.413 mAP50-95 | INT8 ONNX | 74.3 ms | 1.6× |
| [Similarity search](docs/model_cards/efficientnet_b0_tiny_imagenet_similarity.md) | Tiny ImageNet | 0.707 recall@5 | FP32 ONNX | 11.1 ms | 2.6× |

Latency is for one image on an Intel i7-7500U. For similarity search it covers the embedding only, not the index lookup.

- **INT8 suits only YOLOv8n here.** On this CPU it costs ResNet-50 4.3 points of top-1 and EfficientNet-B0 22.1. The [report](docs/technical_report.md#why-int8-hurts-the-classifiers) shows what was tried and what is known about the cause.
- **All results are committed:** [benchmarks](benchmarks/comparison.md), and the validation, A/B, drift and regression reports for [ResNet-50](reports/part1/resnet50_cifar100/index.md), [EfficientNet-B0](reports/part1/efficientnet_b0_tiny_imagenet/index.md) and [YOLOv8n](reports/part1/yolov8n/index.md). Each names the MLflow run, model and commit behind it.

### API under load

Four users sent requests without pausing to one API container on one CPU core, with a mix of classify, detect, similarity and batch requests:

| Traffic | Requests per second | p50 | p95 | Errors |
| --- | ---: | ---: | ---: | ---: |
| Every image new | 9.65 | 410 ms | 850 ms | 0 |
| Repeated images, answered from the cache | 34.45 | 35 ms | 450 ms | 0 |

At that load, single images stayed under one second at p95 for every model. The container's memory peaked at 1,200 MiB. The [load test](benchmarks/api_load_test.md) has the full tables, and explains why this laptop needs the API pinned to one core.

### Monitoring

[![Grafana dashboard with request rate, latency and cache hit rate during five minutes of traffic](docs/images/grafana_dashboard.png)](docs/images/grafana_dashboard.png)

This is the Grafana dashboard during a separate five-minute run of the local stack with the trained models. Four users sent new images until about 17:44, then repeated ones. The cache then took over, so latency fell while the request rate rose. "No data" under 5xx error ratio means there were no server errors.

## Setup

You need:

- [uv](https://docs.astral.sh/uv/), which manages Python and the dependencies. Run `uv sync` to install them. `requirements.txt` is an export for pip users.
- Docker with Compose and the Buildx plugin.

If `docker` fails with permission denied on `/var/run/docker.sock`, add your user to the `docker` group and open a new login shell.

Settings come from `.env`, and [`.env.example`](.env.example) describes each one. These start the stack:

| Command | What it starts |
| --- | --- |
| `make api-up` | Gateway, API, worker, Redis and Postgres |
| `COMPOSE_PROFILES=monitoring make api-up` | The same, plus Prometheus and Grafana (`http://127.0.0.1:3000`) |
| `make prod-up` | The production stack with replicas; follow the [deployment guide](docs/deployment.md) first |
| `make api-down` | Stops the local stack and keeps Postgres running |

Only the gateway, Postgres and Grafana publish ports locally, and Grafana listens on this machine only. To try the stack without touching a Postgres that training uses, run it as another project:

```bash
GATEWAY_PORT=8001 POSTGRES_PORT=5433 docker compose -p ml-dev up -d --build --wait
```

To train the models yourself, see the [training guide](docs/training_guide.md).

## Tests

| Layer | Command | Needs |
| --- | --- | --- |
| Unit | `make tests` | Nothing else |
| Integration | `make test-integration` | Postgres and Redis |
| End-to-end | `make test-e2e` | Docker |
| Performance | `make test-performance` | Nothing else |

GitHub Actions runs the first three on every pull request, with lint, image builds and a check of the Prometheus rules. It requires at least 90% line coverage of `models` and `api`; the last run on `main` had 93%. The [testing guide](docs/testing.md) has the details.

## Repository map

```text
.
├── api/                # FastAPI service: routers, services, middleware, Celery worker
├── models/             # Training, optimisation, validation, similarity, catalog; one CLI module per job
│   ├── architectures/  # ResNet, EfficientNet and YOLO wrappers
│   ├── data/           # Datasets, transforms, MixUp / CutMix
│   ├── training/       # Trainers and train configs
│   ├── optimization/   # ONNX / TensorRT export, INT8 quantization, benchmarks
│   ├── validation/     # Release gates, A/B, drift, regression
│   ├── similarity/     # Embedder, cosine index, retrieval metrics
│   ├── db/             # Postgres catalog: tables, repositories, seeding
│   └── mlflow_tracking/ # MLflow settings, runs and registry helpers
├── configs/            # One folder of YAML files per job, plus transform recipes
├── scripts/            # Dataset download, sweeps, calibration, load test, API docs export
├── tests/              # Unit, integration, end-to-end and performance tests
├── docs/               # Reports, guides, model cards and plans
├── benchmarks/         # Committed benchmark, sweep and drift calibration results
├── reports/part1/      # Committed validation, A/B, drift and regression results
├── docker/             # Images for the gateway, API and worker
├── monitoring/         # Prometheus and Grafana configuration
├── serving/            # ONNX serving bundles (gitignored) and their format
├── alembic/            # Catalog schema migrations
└── docker-compose.yml  # Local stack; docker-compose.prod.yml runs replicas
```

`datasets/`, `outputs/`, `models/artifacts/` and `models/mlflow/` are created locally and gitignored.

| Read more | |
| --- | --- |
| [Technical report](docs/technical_report.md) | Model choice, training, INT8 findings, validation, architecture, scalability |
| [Model cards](docs/model_cards/) | Data, metrics, intended use and limits of each model |
| [Training guide](docs/training_guide.md) | Datasets, configs and every training, export and validation job |
| [Lineage and catalog](docs/lineage.md) | Rules every job follows, the Postgres catalog, reproducing a run, MLflow |
| [API guide](docs/api/README.md) | Endpoints, keys, rate limits, errors, batch jobs, versions, Postman |
| [Serving bundles](serving/README.md) | Files the API loads |
| [Deployment and scaling](docs/deployment.md) | Production stack, secrets, replicas, backups, Kubernetes mapping |
| [API load test](benchmarks/api_load_test.md) | Throughput, latency and memory, and how to reproduce them |
| [Testing guide](docs/testing.md) | Test layers, fixtures and what each one covers |

## Make targets

| Command | Description |
|---------|-------------|
| `make download_all_datasets` | Create `datasets/` if needed and download all datasets |
| `make db-up` | Start local Postgres via Docker Compose |
| `make db-down` | Stop local Postgres |
| `make db-init` | Apply Alembic migrations to head (`python -m models.db` / `alembic upgrade head`) |
| `make dataset-seed` | Register CIFAR-100, Tiny-ImageNet, and COCO sample catalog defaults |
| `make dataset-list` | List registered datasets |
| `make model-list` | List registered model records |
| `make model-card ID=...` | Write `outputs/model_cards/<name>.md` (`OUT=docs/model_cards` publishes it; `SHIPPED=1` writes starters without metrics) |
| `make run-list` | List catalog training runs |
| `make job-list` | List catalog optimize/validate/A-B/drift/regression/similarity runs |
| `make api-up` | Build/start the Compose stack: `gateway` on port 8000, `ml-api`, `worker`, `redis`, `postgres` (waits until healthy; `COMPOSE_PROFILES=monitoring` adds Prometheus + Grafana) |
| `make api-down` | Stop the Compose stack except Postgres |
| `make openapi` | Write `docs/api/openapi.json` from the FastAPI app |
| `make postman` | Refresh `openapi.json`, then write `docs/api/postman_collection.json` from it |
| `make prod-up` / `make prod-down` | Start or stop the production stack with replicas |
| `make api-dev` | Run catalog API on the host (`uvicorn` on port 8000) |
| `make tests` | Run the unit pytest suite with coverage for `models` and `api` |
| `make test-unit` | Same unit suite as `make tests` |
| `make test-integration` | Run `pytest -m integration` against real Postgres and Redis, with the env from `.env` |
| `make test-e2e` | Run `tests/e2e` (`-m e2e`) |
| `make test-performance` | Run `tests/performance` (`-m performance`) |
| `make load-test` | Locust load test, headless, per cache phase (`LOAD_USERS`, `LOAD_DURATION`, `LOAD_CONTAINER`); results in `benchmarks/load/` |
| `make profile-memory` | Memory per serving model while bundles load (RSS and `tracemalloc`) |
| `make profile-memory-serve` | API memory under load with `tracemalloc` (`make profile-memory-native` runs it under memray) |
| `make ci` | Targeted CI suite (strict YAML contracts, shipped configs, transform golden, train smoke) |
| `make train CONFIG=...` | Train from a YAML config (see Training) |
| `make reproduce RUN_ID=...` | Retrain from a catalog `training_run`; compare metrics (CPU atol/rtol) |
| `make optimize CONFIG=...` | Export/quantize + per-artifact latency metrics |
| `make benchmarks` | Aggregate MLflow optimize metrics (and similarity retrieval metrics) into `benchmarks/` |
| `make validate CONFIG=...` | Release-gate validate; set `production_ready` on pass |
| `make ab_test CONFIG=...` | Offline A/B (`production_ready` vs `challenger`); optional promote |
| `make drift CONFIG=...` | Drift vs passing validate reference (PSI / KS / chi-square) |
| `make regression CONFIG=...` | Quality + latency/size budgets vs `production_ready` |
| `make quant-sweep CONFIG=...` | Measure 30 INT8 variants of one model and write `benchmarks/quant_sweep_<config>.md` |
| `make serving-bundle MODEL=...` | Export the ONNX files and metadata that the API loads (`VERSION=` optional) |
| `make similarity CONFIG=...` | Build the image similarity index and report recall@k / mAP@10 for FP32 and INT8 embeddings (`MODEL_URI=`, `CARD_DIR=` optional; see the [training guide](docs/training_guide.md#similarity-search)) |
| `make part1 MODEL=...` | End-to-end Part 1: db-up → seed → train → optimize → validate → drift → challenger A/B + regression. Summaries stay under `models/artifacts/`. `DRY_RUN=1` prints the command chain. `SMOKE=1` uses `*_smoke.yml`. |
| `make part1-report MODEL=...` | Copy validate / A/B / drift / regression summaries into `reports/part1/<model>/`, each with its machine, MLflow run, git commit, wall time and model ids (`SMOKE=1` copies the smoke run's into `reports/part1/smoke/<model>/`) |
| `make demo` | Download smoke datasets, start the catalog, run Part 1 smoke configs for all three models, and write `reports/part1/smoke/`. `DRY_RUN=1` prints the chain. |
| `make requirements` | Write `requirements.txt` from `uv.lock` (`make check-requirements` fails if it is stale) |
| `make format` | Format code with ruff |
| `make lint` | Run ruff + docstring coverage checks |
| `make docstrings` | Check docstring coverage (interrogate) |
| `make check-all` | Run format, lint, docstrings, and tests |

## Assumptions

The brief left some points open. This project assumes that:

- **The third model is the detector.** The brief asks for three models but names two tasks, so there are two classifiers and one detector. Similarity search was added on top.
- **CPU only.** No GPU was available, so the TensorRT export is written but was never built or measured.
- **Fine-tuning is enough.** All models start from pretrained weights, because training from scratch isn't practical on this laptop.
- **A 1,000-image sample stands in for COCO.**
- **Clients are other services.** That is why there are API keys and no user accounts.
- **One host is enough to deploy on.** Kubernetes is described but not built.

## Known limitations

- **The fully trained models are not in this repository.** The quickstart trains small smoke versions instead. The scores above come from full runs, which the [training guide](docs/training_guide.md) shows how to repeat.
- **Accuracy is limited by short training.** The classifiers trained for two epochs, and YOLOv8n's score rests on 200 images.
- **All measurements come from one laptop.** The best model format and the latency may differ on other CPUs.
- **Scaling with replicas has not been measured.** The load test covers one API container.
- **Alerts reach nobody yet.** Prometheus evaluates the rules, but no Alertmanager is connected.
- **Redis, Postgres and the gateway run as single copies**, so losing the host stops the service.

## Future improvements

1. Repeat the INT8 benchmarks on a CPU with VNNI, and build the TensorRT engines on a GPU.
2. Train for longer, with several seeds and more of COCO.
3. Load-test several API replicas on a machine with more cores.
4. Add an Alertmanager, rolling updates and a command that copies one model into the production catalog.
5. Move to Kubernetes when one host is no longer enough.

The technical report lists more [limitations](docs/technical_report.md#limitations) and [next steps](docs/technical_report.md#next-steps).
