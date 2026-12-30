# Applied Computing — ML Engineer Challenge

This project trains three computer vision models and serves them behind a production-style API: image classification, object detection and image similarity search. Everything was trained, tested and measured on a two-core laptop CPU, with no GPU.

- **Models:** ResNet-50, EfficientNet-B0 and YOLOv8n, exported to ONNX and INT8, then checked for accuracy, drift and regressions.
- **API:** FastAPI on ONNX Runtime, with API key roles, rate limits, a result cache, batch jobs, model versions and fallbacks.
- **Operations:** a Docker Compose stack with a gateway, a worker, Prometheus, Alertmanager and Grafana, a hardened Compose file for production, and a Helm chart for Kubernetes.

To see it working, follow [Try it with the trained models](#try-it-with-the-trained-models). To check it against the brief, [How this answers the brief](#how-this-answers-the-brief) lists each requirement, its status and where to find it. For the reasoning behind the models, results and architecture, read the [technical report](docs/technical_report.md).

## Try it with the trained models

These steps run the finished system on your machine. You don't need a GPU, datasets or any training, and only the tests in step 6 need Python.

You need `git`, `make`, `unzip`, `curl`, and Docker with Compose and the Buildx plugin. Ports 8000 and 5432 must be free, and 3000 for the dashboard. If one isn't, set `GATEWAY_PORT`, `POSTGRES_PORT` or `GRAFANA_PORT` in `.env` after step 1.

### 1. Get the code and choose an API key

```bash
git clone https://github.com/danielkychen/AppliedComputing-ML-Engineer-Challenge.git
cd AppliedComputing-ML-Engineer-Challenge
```

```bash
export API_KEY=local-test-key
sed "s/^API_KEY=$/API_KEY=$API_KEY/" .env.example > .env
```

Any value works as the key. Run the later steps in the same terminal, because they use `$API_KEY`.

### 2. Download the models

Download [trained-models.zip](https://drive.google.com/file/d/1ymI263TgSe3He5FM65x96O5m1z9VBXvP/view?usp=sharing) (about 560 MB) in your browser and save it in the project folder. It holds the [serving bundles](serving/README.md) for all three models, the similarity index and the model catalog, which are too large for the repository. Then unzip it:

```bash
unzip trained-models.zip
```

This adds `serving/catalog.dump` and four folders in `serving/models/`.

### 3. Start the API

Start the database and load the model catalog into it:

```bash
make db-up
docker compose exec -T postgres sh -c 'pg_restore --no-owner --exit-on-error -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < serving/catalog.dump
```

Then build and start everything else. The first build takes a few minutes, and the command returns once every service is healthy:

```bash
make api-up
```

Keep this order: `make api-up` creates empty tables if the catalog isn't there yet. The restore needs an empty database, so if you have used this project before, follow [the steps for an existing catalog](#with-an-existing-catalog) instead.

### 4. Send requests

Check that everything is running. Expect `"status":"ok"` and four loaded models:

```bash
curl -s http://localhost:8000/api/v1/health
```

The next requests all send [`sample.jpg`](docs/api/sample.jpg), a photo of a cup of espresso on a table.

**Classify it.** Expect `n07920052`, Tiny ImageNet's id for espresso, at about 68%:

```bash
curl -s http://localhost:8000/api/v1/classify -H "X-API-Key: $API_KEY" \
  -F file=@docs/api/sample.jpg -F model=efficientnet_b0_tiny_imagenet -F top_k=3
```

**Find objects in it.** Expect a cup at about 93%, then a dining table and a bowl:

```bash
curl -s http://localhost:8000/api/v1/detect -H "X-API-Key: $API_KEY" \
  -F file=@docs/api/sample.jpg -F model=yolov8n_detection
```

**Find similar training images.** Expect three neighbours, all espresso (`n07920052`), with scores of about 0.74:

```bash
curl -s http://localhost:8000/api/v1/similar -H "X-API-Key: $API_KEY" \
  -F file=@docs/api/sample.jpg -F k=3
```

**Send a batch of nine.** More than eight images go to the background worker, so expect `"status":"queued"` and a `job_id`:

```bash
curl -s http://localhost:8000/api/v1/batch -H "X-API-Key: $API_KEY" \
  -F task=classify -F model=efficientnet_b0_tiny_imagenet \
  $(printf -- '-F files=@docs/api/sample.jpg %.0s' 1 2 3 4 5 6 7 8 9)
```

Ask for the result with that id. Expect `"status":"completed"` and `"succeeded":9` within a few seconds:

```bash
curl -s http://localhost:8000/api/v1/batch/<job_id> -H "X-API-Key: $API_KEY"
```

You can also send requests from the interactive docs at `http://localhost:8000/docs`. The [API guide](docs/api/README.md) covers every endpoint and has a Postman collection.

### 5. Open the dashboard

```bash
COMPOSE_PROFILES=monitoring make api-up
```

This adds Prometheus, Alertmanager and Grafana. Send a few more requests, then open the dashboard at `http://127.0.0.1:3000/d/ml-api-overview`. No login is needed.

### 6. Run the tests

GitHub Actions runs every test on each pull request, so you can read the [latest results](https://github.com/danielkychen/AppliedComputing-ML-Engineer-Challenge/actions/workflows/ci.yml) without running them. To run them yourself, install [uv](https://docs.astral.sh/uv/) and then the dependencies, which take about 2.3 GB:

```bash
uv sync
```

The end-to-end tests are the quickest full check. They start a separate copy of the stack on other ports, call it as a client would, and remove it afterwards:

```bash
make test-e2e
```

[Tests](#tests) lists the other layers. The unit tests take about 17 minutes in CI and took 48 minutes on a two-core laptop.

### 7. Stop and clean up

```bash
docker compose --profile monitoring down
```

This keeps the database, so `make api-up` starts everything again. Add `--volumes` to delete the database too.

### With an existing catalog

These steps keep your current catalog and bundles. They extract the zip into its own folder and start a separate Compose project, `ml-trained`, with its own empty database on other ports.

```bash
cp -n .env.example .env   # then set API_KEY in .env to any value
unzip trained-models.zip -d serving/trained
rm trained-models.zip

POSTGRES_PORT=5433 docker compose -p ml-trained up -d --wait postgres
docker compose -p ml-trained exec -T postgres sh -c 'pg_restore --no-owner --exit-on-error -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < serving/trained/serving/catalog.dump

GATEWAY_PORT=8001 POSTGRES_PORT=5433 SERVING_MODELS_HOST_DIR=./serving/trained/serving/models \
  docker compose -p ml-trained up -d --build --wait
```

The API is then at `http://localhost:8001`. To start it again later, repeat the last command. `docker compose -p ml-trained down` stops it and keeps its catalog.

## Train small models yourself

This runs the whole training pipeline with small settings and serves one of the results. It needs [uv](https://docs.astral.sh/uv/) as well as Docker, and it needs no download from Google Drive.

```bash
cp -n .env.example .env   # then set API_KEY in .env to any value
make demo
```

```bash
make serving-bundle MODEL=efficientnet_b0_tiny_imagenet
make api-up
```

`make demo` downloads about 1.5 GB of datasets. After the downloads, it took about 40 minutes on a two-core laptop. The smoke models are barely trained, so expect poor predictions. The [training guide](docs/training_guide.md) covers full training runs.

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
        alerts[alertmanager]
    end
    gateway --> api
    api --> redis
    api --> pg
    worker --> redis
    worker --> pg
    prom -.->|scrapes| api
    grafana -.-> prom
    prom -.->|alerts| alerts
    training[Training pipeline<br/>on the host] --> pg
    training -->|serving bundles| api
    training -->|serving bundles| worker
```

A request passes the gateway's per-address limit, then the API checks the key before it reads the upload, applies the key's rate limit, validates the image, and looks for a cached result. If there is none, it runs the model and logs the prediction. Batches of more than 8 images go to the worker through Redis.

### Design decisions

| Decision | Why |
| --- | --- |
| Serve ONNX Runtime, not PyTorch | 1.5 to 2.6 times faster on this CPU with the same accuracy, and the API image needs no PyTorch |
| FP32 for the classifiers, INT8 for YOLOv8n | INT8 costs the classifiers too much accuracy on this CPU ([why](docs/technical_report.md#why-int8-hurts-the-classifiers)) |
| Models ship as [serving bundles](serving/README.md), mounted read-only | A new model needs no image rebuild, and every replica serves the same files |
| Postgres is the source of truth for model versions | Every prediction traces back to a training run, dataset and commit ([lineage](docs/lineage.md)) |
| Shared state lives in Redis and Postgres | API replicas hold no user data, so they can be added or restarted freely |
| Keep answering when something fails | INT8 falls back to FP32, and single images are still served without Redis or Postgres ([fallbacks](docs/api/README.md#fallbacks-and-degraded-health)) |
| API keys with roles and tiers, not user accounts | Enough for service-to-service calls; only hashes are stored when `API_KEYS` is used, and only `admin` keys reach the catalog |
| Secrets as files in production | Passwords and key hashes stay out of environment variables, and Kubernetes mounts the same files |

The [technical report](docs/technical_report.md) has separate, more detailed diagrams of the [training pipeline](docs/technical_report.md#part-1-pipeline) and the [deployed system](docs/technical_report.md#serving-architecture). It covers model choice, optimisation, architecture and scalability, and the [deployment guide](docs/deployment.md) covers scaling.

## How this answers the brief

This project answers the [ML Engineer Challenge](https://github.com/appliedcomputingtech/ML-Engineer-Challenge). Three items are only partly done, and their names are in bold: mixed precision, TensorRT and the model files.

| Requirement | Status | Where to look |
| --- | --- | --- |
| **Part 1: models** | | |
| Three models, fine-tuned from pretrained weights | Done | [Training](docs/technical_report.md#training) |
| Custom augmentation, gradient clipping, learning rate schedule | Done for the classifiers | [Transform recipes](docs/training_guide.md#transform-recipes) |
| **Mixed precision** | Written, but switched off: it made training about six times slower on this CPU | [Training](docs/technical_report.md#training) |
| INT8 and ONNX for every model, with benchmarks | Done | [Benchmarks](benchmarks/comparison.md) |
| **TensorRT** | Export code only, never built or measured: it needs an NVIDIA GPU | [Limitations](docs/technical_report.md#limitations) |
| Validation, A/B tests, drift, regression checks | Done | [Validation](docs/technical_report.md#validation-drift-and-regression) |
| Model cards | Done | [Model cards](docs/model_cards/) |
| **Training scripts and model artifacts** | Scripts included; the trained serving bundles are a separate download | [Training guide](docs/training_guide.md), [trained models](#try-it-with-the-trained-models) |
| **Part 2: API** | | |
| All six endpoints, plus similarity search | Done | [Endpoints](docs/api/README.md#endpoints) |
| Rate limits per tier, image validation, background jobs, model versions, fallbacks | Done | [API guide](docs/api/README.md) |
| Structured logs with request ids, metrics, dashboard | Done | [Monitoring and logging](docs/technical_report.md#monitoring-and-logging) |
| Alerting | Done: twelve rules, sent to a log by default, or to Slack or a webhook | [Monitoring and logging](docs/technical_report.md#monitoring-and-logging), [alerts](docs/deployment.md#alerts) |
| OpenAPI spec and Postman collection | Done | [Postman](docs/api/README.md#postman) |
| **Part 3: tests** | | |
| Unit, integration and end-to-end tests, run by GitHub Actions | Done, with 93% coverage | [Testing guide](docs/testing.md) |
| Stress test and memory profile | Done for one API container | [Load test](benchmarks/api_load_test.md) |
| **Part 4: containers** | | |
| Separate images, health checks, resource limits | Done | [`docker/`](docker/), [`docker-compose.yml`](docker-compose.yml) |
| Production stack, deployment and scaling guide | Done; several replicas were not load-tested | [Deployment guide](docs/deployment.md) |

Single images take under one second at p95 with four users at once, which meets the brief's sub-second target.

## Using the API

[Step 4](#4-send-requests) has an example request for each task.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/v1/classify` | Classify one image |
| `POST /api/v1/detect` | Find objects in one image |
| `POST /api/v1/similar` | Find the most similar training images |
| `POST /api/v1/batch`, `GET /api/v1/batch/{job_id}` | Send many images, and poll a queued job |
| `GET /api/v1/models`, `GET /api/v1/health` | Loaded models, and service health |
| `/api/v1/catalog/...` | Catalog and prediction log, for `admin` keys only |

Each key has a role. An `inference` key can use the model endpoints, and an `admin` key can also use the catalog. The local `API_KEY` is an `admin` key. Batch jobs and retry keys are private to the key that sent them. See [authentication](docs/api/README.md#authentication-roles-and-tiers) and [retries](docs/api/README.md#retries).

Similarity search also needs an index, which `make similarity` builds ([how](docs/training_guide.md#similarity-search)). Interactive docs are at `http://localhost:8000/docs`. The [API guide](docs/api/README.md) covers every endpoint, authentication, rate limits, errors and the Postman collection.

## Benchmarks

### Models

| Model | Data | Score | Recommended format | p50 latency | Speed-up over PyTorch |
| --- | --- | ---: | --- | ---: | ---: |
| [ResNet-50](docs/model_cards/resnet50_cifar100_head_only.md) | CIFAR-100, 100 classes | 0.784 top-1 | FP32 ONNX | 52.8 ms | 1.7× |
| [EfficientNet-B0](docs/model_cards/efficientnet_b0_tiny_imagenet.md) | Tiny ImageNet, 200 classes | 0.526 top-1 | FP32 ONNX | 11.3 ms | 2.6× |
| [YOLOv8n](docs/model_cards/yolov8n_detection.md) | COCO sample | 0.413 mAP50-95 | INT8 ONNX | 74.3 ms | 1.6× |
| [Similarity search](docs/model_cards/efficientnet_b0_tiny_imagenet_similarity.md) | Tiny ImageNet | 0.707 recall@5 | FP32 ONNX | 11.1 ms | 2.6× |

Latency is for one image at a time on an Intel i7-7500U, using both cores. For similarity search it covers the embedding only, not the index lookup.

- **The classifiers trained for only two epochs**, so the scores show what fits on a laptop, not the best these networks can do. Random guessing would score 0.010 on CIFAR-100 and 0.005 on Tiny ImageNet.
- **ResNet-50's registered name, `resnet50_cifar100_head_only`, is out of date.** The version in production also trained the last two backbone blocks. The name stayed because other records refer to it.
- **INT8 suits only YOLOv8n here.** On this CPU it costs ResNet-50 4.3 points of top-1 and EfficientNet-B0 22.1. The [report](docs/technical_report.md#why-int8-hurts-the-classifiers) shows what was tried and what is known about the cause. Every bundle starts as FP32, so set `SERVING_FORMAT_OVERRIDES=yolov8n_detection=int8` to serve YOLOv8n as INT8.
- **All results are committed:** [benchmarks](benchmarks/comparison.md), and the validation, A/B, drift and regression reports for [ResNet-50](reports/part1/resnet50_cifar100/index.md), [EfficientNet-B0](reports/part1/efficientnet_b0_tiny_imagenet/index.md) and [YOLOv8n](reports/part1/yolov8n/index.md). Each names the MLflow run, model and commit behind it.

### API under load

Four users sent requests without pausing to one API container on one CPU core, with a mix of classify, detect, similarity and batch requests:

| Traffic | Requests per second | p50 | p95 | Errors |
| --- | ---: | ---: | ---: | ---: |
| Every image new | 9.65 | 410 ms | 850 ms | 0 |
| Repeated images, answered from the cache | 34.45 | 35 ms | 450 ms | 0 |

These times are longer than in the table above, because four users share one core and wait for each other. Even so, single images stayed under one second at p95 for every model. The container's memory peaked at 1,200 MiB. The [load test](benchmarks/api_load_test.md) has the full tables, and explains why this laptop needs the API pinned to one core.

### Monitoring

[![Grafana dashboard with request rate, latency and cache hit rate during five minutes of traffic](docs/images/grafana_dashboard.png)](docs/images/grafana_dashboard.png)

This is the Grafana dashboard during a separate five-minute run of the local stack with the trained models. Four users sent new images until about 17:44, then repeated ones. The cache then took over, so latency fell while the request rate rose. "No data" under 5xx error ratio means there were no server errors; that panel has since been changed to show 0% instead.

## Setup

You need:

- [uv](https://docs.astral.sh/uv/), which manages Python and the dependencies. Run `uv sync` to install them. `requirements.txt` is an export for pip users.
- Docker with Compose and the Buildx plugin.

If `docker` fails with permission denied on `/var/run/docker.sock`, add your user to the `docker` group and open a new login shell.

Settings come from `.env`, and [`.env.example`](.env.example) describes each one. These start the stack:

| Command | What it starts |
| --- | --- |
| `make api-up` | Gateway, API, worker, Redis and Postgres |
| `COMPOSE_PROFILES=monitoring make api-up` | The same, plus Prometheus, Alertmanager and Grafana (`http://127.0.0.1:3000`) |
| `make secrets` | Creates the production secret files and prints new API keys once |
| `make prod-up` | The production stack with replicas; follow the [deployment guide](docs/deployment.md) first |
| `make api-down` | Stops the local stack and keeps Postgres running |
| `make mlflow-up` | An optional [MLflow server](docs/ops/mlflow.md) for training runs |
| `make k8s-local` | The [Helm chart](docs/deployment.md#try-it-on-kind) on a local kind cluster |

Only the gateway, Postgres and Grafana publish ports locally, and Grafana listens on this machine only. To try the stack without touching a Postgres that training uses, run it as another project:

```bash
GATEWAY_PORT=8001 POSTGRES_PORT=5433 docker compose -p ml-dev up -d --build --wait
```

To train the models yourself, see the [training guide](docs/training_guide.md).

### Production and operations

The production stack runs with its own hardened settings:

- **Secrets** are files that `make secrets` creates, never environment variables. An optional [OpenBao vault](docs/ops/vault.md) can store them.
- **Database:** a one-shot `migrate` container updates the schema, and the API and workers then connect as a [restricted role](docs/deployment.md#database-roles).
- **Redis** requires a password.
- **New models** reach production one at a time with `make prod-transfer`, which [copies the bundle and its catalog rows](docs/deployment.md#update-a-model-or-the-code).
- **Images** are built on the host. CI [scans them](docs/testing.md#image-scan) for vulnerabilities and secrets.

`COMPOSE_EXTRAS` switches on optional services for either stack: [HTTPS with Caddy](docs/ops/tls.md), [scheduled backups](docs/ops/backup.md) and [prediction retention](docs/ops/retention.md). For example, `COMPOSE_EXTRAS=tls,backup make prod-up`.

For Kubernetes, the [Helm chart](docs/deployment.md#kubernetes) runs the API and workers with an Ingress, autoscaling and a migration Job.

## Tests

| Layer | Command | Needs |
| --- | --- | --- |
| Unit | `make tests` | Nothing else |
| Integration | `make test-integration` | Postgres and Redis on this machine |
| End-to-end | `make test-e2e` | Docker |
| Performance | `make test-performance` | Nothing else |

The Compose stack doesn't publish its Redis, so start one for the integration tests. Without it, the tests that need Redis are skipped:

```bash
make db-up
docker run -d --rm --name test-redis -p 127.0.0.1:6379:6379 redis:7.4.10-alpine
make test-integration
docker stop test-redis
```

These tests create and delete their own databases on the Postgres server at `localhost:5432`. If you changed `POSTGRES_PORT`, set `DATABASE_URL` in `.env` to match, for example `postgresql+psycopg://mlops:mlops@localhost:5433/mlops`.

GitHub Actions runs the first three on every pull request, with lint, image builds and scans, checks of the Prometheus and Alertmanager configuration, and a lint of the Helm chart. It requires at least 90% line coverage of `models` and `api`; the last run on `main` had 93%. The [testing guide](docs/testing.md) has the details.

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
├── scripts/            # Dataset download, sweeps, calibration, load test, API docs export, secrets, kind
├── tests/              # Unit, integration, end-to-end and performance tests
├── docs/               # Reports, guides, model cards and plans
├── benchmarks/         # Committed benchmark, sweep and drift calibration results
├── reports/part1/      # Committed validation, A/B, drift and regression results
├── docker/             # Images for the gateway, API and worker, and scripts for optional services
├── compose/            # Optional services: HTTPS, backups, retention, vault, MLflow server
├── deploy/helm/ml-api/ # Helm chart for Kubernetes
├── mk/                 # Make targets for optional features
├── monitoring/         # Prometheus, Alertmanager and Grafana configuration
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
| [Deployment and scaling](docs/deployment.md) | Production stack, secrets, replicas, backups, Helm chart |
| [API load test](benchmarks/api_load_test.md) | Throughput, latency and memory, and how to reproduce them |
| [Testing guide](docs/testing.md) | Test layers, fixtures and what each one covers |
| [Make targets](docs/make_targets.md) | Every `make` command |

## Assumptions

The brief left some points open. This project assumes that:

- **The third model is the detector.** The brief asks for three models but names two tasks, so there are two classifiers and one detector. Similarity search was added on top.
- **CPU only.** No GPU was available, so the TensorRT export is written but was never built or measured, and mixed precision is switched off for the classifiers.
- **Fine-tuning is enough.** All models start from pretrained weights, because training from scratch isn't practical on this laptop.
- **A 1,000-image sample stands in for COCO.**
- **Clients are other services.** That is why there are API keys and no user accounts.
- **One host is the default deployment.** A Helm chart is there for Kubernetes.

## Known limitations

- **The fully trained models are not in this repository.** Their serving bundles are a [separate download](#try-it-with-the-trained-models), and `make demo` trains small smoke versions instead. The training checkpoints and MLflow runs behind the scores above are not shared; the [training guide](docs/training_guide.md) shows how to repeat those runs.
- **Accuracy is limited by short training.** The classifiers trained for two epochs, and YOLOv8n's score rests on 200 images.
- **All measurements come from one laptop.** The best model format and the latency may differ on other CPUs.
- **Scaling with replicas has not been measured.** The load test covers one API container.
- **The Helm chart hasn't run on a real cluster.** CI only lints and renders it.
- **Alerts go to a log by default.** To notify someone, [give Alertmanager a Slack or webhook URL](docs/deployment.md#alerts).
- **On the Compose stack, Redis, Postgres and the gateway run as single copies**, so losing the host stops the service.

## Future improvements

1. Repeat the INT8 benchmarks on a CPU with VNNI, and build the TensorRT engines on a GPU.
2. Train for longer, with several seeds and more of COCO.
3. Load-test several API replicas on a machine with more cores.
4. Add rolling updates to the Compose stack.
5. Run the Helm chart on a real cluster, add monitoring, backups and retention to it, and scale its workers on the queue length.

The technical report lists more [limitations](docs/technical_report.md#limitations) and [next steps](docs/technical_report.md#next-steps).
