# Make targets

Every command runs from the repository root. The [README](../README.md) covers the few you need to start.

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
| `make api-up` | Build/start the Compose stack: `gateway` on port 8000, `ml-api`, `worker`, `redis`, `postgres` (waits until healthy; `COMPOSE_PROFILES=monitoring` adds Prometheus, Alertmanager + Grafana) |
| `make api-down` | Stop the Compose stack except Postgres |
| `make openapi` | Write `docs/api/openapi.json` from the FastAPI app |
| `make postman` | Refresh `openapi.json`, then write `docs/api/postman_collection.json` from it |
| `make secrets` | Create the missing production secret files in `SECRETS_DIR` and print new API keys once ([details](deployment.md#deploy)) |
| `make prod-up` / `make prod-down` | Start or stop the production stack with replicas |
| `COMPOSE_EXTRAS=<name>[,<name>] make api-up` | Add optional `compose/<name>.yml` overrides to `api-up`, `api-down`, `prod-up` or `prod-down`; [`tls`](ops/tls.md) adds HTTPS, [`backup`](ops/backup.md) adds scheduled dumps, [`backup-upload`](ops/backup.md#off-site-copies) copies them off the host, [`retention`](ops/retention.md) deletes old predictions |
| `make k8s-local` | Bring the [Helm chart](deployment.md#try-it-on-kind) up on a local kind cluster (`K8S_CLUSTER`, `K8S_CATALOG_DUMP`) |
| `make backup-now` | Dump the catalog database into the `backups` volume (`STACK=prod` for production; the [backup service](ops/backup.md) must be running) |
| `make backup-verify` | Restore the newest dump into a scratch database, check it and drop it (`STACK=prod` for production) |
| `make mlflow-up` / `make mlflow-down` | Start or stop the optional [MLflow server](ops/mlflow.md) (its data is kept) |
| `make mlflow-db-upgrade` | Update the MLflow server's database schema after an MLflow upgrade |
| `make mlflow-requirements` | Lock the MLflow server image's packages to the versions in `uv.lock` |
| `make vault-up` / `make vault-down` | Start and unseal, or stop, the optional [OpenBao vault](ops/vault.md) |
| `make vault-seed` | Store the production secrets in OpenBao, or generate them, and render them into `SECRETS_DIR` |
| `make prod-bundles` | Replace the contents of the production bundles volume with your local serving bundles |
| `make prod-transfer MODEL=... VERSION=...` | Copy one model version into production: its bundle and its catalog rows ([details](deployment.md#update-a-model-or-the-code)) |
| `make worker-image` | Build the `ml-api` image, then the worker image on top of it |
| `make api-dev` | Run catalog API on the host (`uvicorn` on port 8000) |
| `make tests` | Run the unit pytest suite with coverage for `models` and `api` |
| `make test-unit` | Same unit suite as `make tests` |
| `make coverage-files` | Write `coverage.xml` and `htmlcov/` from the last `make tests` run |
| `make test-integration` | Run `pytest -m integration` against real Postgres and Redis, with the env from `.env` |
| `make test-e2e` | Run `tests/e2e` (`-m e2e`) |
| `make test-performance` | Run `tests/performance` (`-m performance`) |
| `make load-test` | Locust load test, headless, per cache phase (`LOAD_USERS`, `LOAD_DURATION`, `LOAD_CONTAINER`); results in `benchmarks/load/` |
| `make profile-memory` | Memory per serving model while bundles load (RSS and `tracemalloc`) |
| `make profile-memory-serve` | API memory under load with `tracemalloc` (`make profile-memory-native` runs it under memray) |
| `make ci` | Targeted CI suite (strict YAML contracts, shipped configs, transform golden, train smoke) |
| `make train CONFIG=...` | Train from a YAML config (see the [training guide](training_guide.md#training)) |
| `make reproduce RUN_ID=...` | Retrain from a catalog `training_run`; compare metrics (CPU atol/rtol) |
| `make optimize CONFIG=...` | Export/quantize + per-artifact latency metrics |
| `make benchmarks` | Aggregate MLflow optimize metrics (and similarity retrieval metrics) into `benchmarks/` |
| `make validate CONFIG=...` | Release-gate validate; set `production_ready` on pass |
| `make ab_test CONFIG=...` | Offline A/B (`production_ready` vs `challenger`); optional promote |
| `make drift CONFIG=...` | Drift vs passing validate reference (PSI / KS / chi-square) |
| `make regression CONFIG=...` | Quality + latency/size budgets vs `production_ready` |
| `make quant-sweep CONFIG=...` | Measure 30 INT8 variants of one model and write `benchmarks/quant_sweep_<config>.md` |
| `make serving-bundle MODEL=...` | Export the ONNX files and metadata that the API loads (`VERSION=` optional) |
| `make similarity CONFIG=...` | Build the image similarity index and report recall@k / mAP@10 for FP32 and INT8 embeddings (`MODEL_URI=`, `CARD_DIR=` optional; see the [training guide](training_guide.md#similarity-search)) |
| `make part1 MODEL=...` | End-to-end Part 1: db-up → seed → train → optimize → validate → drift → challenger A/B + regression. Summaries stay under `models/artifacts/`. `DRY_RUN=1` prints the command chain. `SMOKE=1` uses `*_smoke.yml`. |
| `make part1-report MODEL=...` | Copy validate / A/B / drift / regression summaries into `reports/part1/<model>/`, each with its machine, MLflow run, git commit, wall time and model ids (`SMOKE=1` copies the smoke run's into `reports/part1/smoke/<model>/`) |
| `make demo` | Download smoke datasets, start the catalog, run Part 1 smoke configs for all three models, and write `reports/part1/smoke/`. `DRY_RUN=1` prints the chain. |
| `make requirements` | Write `requirements.txt` from `uv.lock` (`make check-requirements` fails if it is stale) |
| `make format` | Format code with ruff |
| `make lint` | Check style, type hints and docstrings with ruff, and docstring coverage |
| `make docstrings` | Check docstring coverage (interrogate) |
| `make check-all` | Run format, lint, docstrings, and tests |
