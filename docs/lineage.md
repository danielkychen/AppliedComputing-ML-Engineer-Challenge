# Lineage and catalog

Every trained model and published result can be traced back to its data, config, code version and weights. This page covers the rules that jobs follow, the Postgres catalog that records them, and MLflow, which keeps metrics and artifacts.

- **Postgres** owns datasets, model records, evaluations, aliases such as `production_ready`, and the prediction log. It stores metadata and file locations, not weights.
- **MLflow** owns run metrics, artifacts and registered model versions. It never decides which model is in production.

## Rules every job follows

These apply to train, optimize, validate, A/B, drift, regression and similarity jobs.

- **Configs are strict.** An unknown YAML key is an error, raised before any dataset lookup.
- **Datasets are pinned.** A job names a catalog `dataset_id`. `name`, `root`, `slug` and YOLO path fallbacks such as `yolo_data_yaml` are rejected.
- **Transform recipes are versioned.** A job pins a recipe's `name` and `version`. Golden tensor hashes in the tests catch a silent edit.
- **The git tree must be clean.** Pass `--allow-dirty`, or `ALLOW_DIRTY=1` with `make`, to override. Training runs from a dirty tree, or with no git SHA, are stored with `reproducible=false`.
- **Inputs and outputs are hashed.** Each job writes `submitted_config.yml` and `resolved_config.yml` with the git SHA, and records its configs, reports and artifacts in the `files` table.
- **Each run gets a row.** Training writes `training_runs`; later jobs write `job_runs`. List them with `make run-list` and `make job-list`.
- **Promotion needs evidence.** A model can become `production_ready` only if it has a passing `evaluations` row.

`make ci` checks the configs, the recipe hashes and a small training run.

## Set up the catalog

Postgres is the source of truth for datasets, model records, and predictions (catalog metadata and pointers only — not weight bytes). Defaults live in [`configs/database.yml`](../configs/database.yml); override with `DATABASE_URL` / `DATABASE_ENABLED` (see [`.env.example`](../.env.example)). A repo-root `.env` is loaded for unset keys so Compose and `make db-init` share credentials.

```bash
cp -n .env.example .env   # optional local overrides
make db-up             # docker compose up -d --wait postgres
make db-init           # alembic upgrade head (re-run after pulling new revisions)
make dataset-seed      # register CIFAR-100, Tiny-ImageNet, and COCO sample defaults
make dataset-list
```

### Schema migrations

The SQLModel table classes are the schema source, and `make db-init` (`python -m models.db`) runs `alembic upgrade head`. Re-run it after pulling new revisions; a second run changes nothing. Never edit live Postgres tables by hand. Each schema change needs a new revision under `alembic/versions/`: `uv run alembic revision -m "..."`, with `--autogenerate` when it fits, then review it.

## Datasets

`make dataset-seed` registers the shipped datasets under stable `uuid5` ids, which the shipped configs pin:

```yaml
eval:
  dataset:
    dataset_id: 47f264f7-d233-5300-8efc-0dce8835673b  # tiny_imagenet@1
    split: val
```

To use your own data, register a root and copy its new id from `make dataset-list`:

```bash
uv run python -m models.dataset_cli register \
  --slug my_cifar --format cifar100 --root datasets/cifar-100-python \
  --num-classes 100 --json

curl -s http://127.0.0.1:8000/api/v1/catalog/datasets -H "X-API-Key: ${API_KEY}" | jq .
curl -s 'http://127.0.0.1:8000/api/v1/catalog/datasets/by-slug/cifar100?version=1' \
  -H "X-API-Key: ${API_KEY}" | jq .
```

Dataset rows are append-only versions, and `root_uri` is stored as an absolute path. Registering the same slug with identical bytes returns the existing `dataset_id`. Changed content keeps a requested free `version`, otherwise allocates N+1 and a new UUID; `make dataset-list` is the source for that id. Updates, deletes, and Postgres `TRUNCATE` are rejected. Resolve and train recompute `content_hash` and fail if the registered root changed on disk; Ultralytics `*.cache` files are not part of the hash. Seed requires dataset roots to exist (`make download_all_datasets` first); `--allow-missing` skips absent defaults so a later seed after download can pin version 1 to the real bytes. CIFAR-100 seed creates separate `cifar100` (train) and `cifar100_test` (val) rows.

YOLO jobs pin a `format=yolo` row and read `data.yaml` from its registered root (`datasets/coco-sample` after download and seed).

The tables, repositories and seeding helpers live in `models/db/`. Unit tests use SQLite, so they don't need Docker.

## Files

The `files` table is append-only. `store_file` hashes a local path with SHA-256 and reuses an existing row for the same `(kind, sha256)`. Reuse is content-addressed: a second path with the same bytes returns the original row even if the first URI is gone. `verify_file` recomputes the digest of the stored URI and fails if those on-disk bytes changed. After `make train`, configs, recipes, `metrics.json`, and `best.pt` are hashed into this table.

`make optimize` hashes only `<output_dir>/export/`, so leftover training files in a shared output directory are not recorded as its outputs.

## Models and aliases

After `make train`, a `model_records` row is inserted with an absolute `artifact_uri` (weights pointer) and `artifact_file_id` for the hashed `best.pt`. The `training_runs` row keeps `config_file_id`, resolved config, dataset/recipe hashes, git SHA, and status. Validate writes an `evaluations` row. Validate / A/B promote, `model_cli promote --alias production_ready`, and the API alias endpoint set `production_ready` **only in Postgres** and only when that model version has a passing evaluation. Alias pins in stage YAML (`mlflow_model_alias`) resolve through the catalog, not the MLflow registry.

```bash
make model-list
uv run python -m models.model_cli promote --id <uuid> --alias production_ready
curl -s http://127.0.0.1:8000/api/v1/catalog/models -H "X-API-Key: ${API_KEY}" | jq .
```

Validate and A/B tests both move `production_ready` through the same check. An A/B test with `promote: true` also clears `challenger` when the challenger wins. Drift and regression never move aliases.

## Load a catalog model

`load_model` rebuilds the architecture from the linked `training_run.resolved_config`, verifies `artifact_file_id` SHA-256, and attaches the versioned val transform used at train/eval time. Mutated weights fail to load.

```python
from models import load_model

loaded = load_model(name="efficientnet_b0_tiny_imagenet", alias="production_ready")
# or: load_model("<model_uuid>")
tensor = loaded.preprocess(pil_image)  # classifiers
logits = loaded.module(tensor.unsqueeze(0))
```

## Reproduce a training run

`make reproduce RUN_ID=<uuid>` (or `python -m models.reproduce --run-id <uuid>`) rebuilds a train YAML from `training_run.resolved_config`, refuses a git SHA mismatch unless `--allow-mismatch` / `ALLOW_MISMATCH=1`, retrains, and writes `reproduce_report.json` with metric diffs under the stated CPU tolerance (default atol/rtol `1e-3`). The new catalog row sets `source_run_id` to the original run. Bit-exact GPU tensors are not required.

```bash
make run-list
make reproduce RUN_ID=<training_run_uuid>
# different checkout:
make reproduce RUN_ID=<uuid> ALLOW_MISMATCH=1
```

The resolved train config includes a SHA-256 of the holdout index list, so a reproduced run uses the same split.

## Model cards

Train and validate refresh `outputs/model_cards/<name>.md` from catalog lineage (data splits, transform pins, training settings, accuracy, FP32 versus INT8, release gates, drift sensitivity, intended and out-of-scope use, limitations and run ids). That path is gitignored so a refresh does not dirty the tree for the next gated job. Missing evaluations are called out explicitly. The published cards for the three production models and the similarity model are in [`docs/model_cards/`](model_cards/). Publish a new one from a clean tree with `OUT=docs/model_cards`, or `CARD_DIR=docs/model_cards` for `make similarity`:

```bash
# after train/validate:
make model-card ID=<model_uuid>
# publish it:
make model-card ID=<model_uuid> OUT=docs/model_cards
# or:
uv run python -m models.model_cli card --id <model_uuid> --out docs/model_cards/
```

`make model-card SHIPPED=1` writes starter cards, without metrics, from the shipped configs. It overwrites the published cards in `docs/model_cards/` unless you pass `OUT`.

Known limits always include CPU-dependent INT8 results and TensorRT skipped without a GPU; head-only fine-tune is noted when `freeze.backbone` was set.

## Prediction log

The API logs classify and detect results to the `predictions` table, keyed by catalog `model_id`. A retry with the same `idempotency_key` or `request_id` for the same model returns the existing row. Classify and detect store both as hashes scoped to the caller's API key ([Retries](api/README.md#retries)); rows logged through the catalog route keep them as sent. Other code can call `models.db.predictions.log_prediction` without HTTP. The routes need an API key with the `admin` role, as the rest of the catalog API does:

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/catalog/predictions \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: ${API_KEY}" \
  -d '{"model_id":"<uuid>","idempotency_key":"req-1","prediction":{"label":3},"confidence":0.91,"latency_ms":12.5}' | jq .

curl -s 'http://127.0.0.1:8000/api/v1/catalog/predictions?model_id=<uuid>' \
  -H "X-API-Key: ${API_KEY}" | jq .
```

## MLflow

[MLflow](https://mlflow.org/) records run metadata, metrics, artifacts and registered model versions. Each job logs a run tagged with its `stage`, and tracking can't be turned off (`mlflow.enabled: false` is rejected).

- **Train** uploads the config, metrics and `best.pt`, registers a version named after `experiment.name`, and prints `mlflow_run_id` and `models:/<name>/<version>`.
- **Optimize** starts from a registered model and logs its export metrics.
- **Validate** scores the model again and logs `validation_passed` as `1` or `0`.

Defaults live in [`configs/mlflow.yml`](../configs/mlflow.yml):

- Tracking DB: `sqlite:///models/mlflow/tracking.db`
- Artifact root: `models/mlflow/artifacts`
- Experiment name: `appliedcomputing-ml`

Override with `MLFLOW_TRACKING_URI`, `MLFLOW_ARTIFACT_ROOT`, `MLFLOW_EXPERIMENT_NAME` or `MLFLOW_CONFIG_PATH`. The helpers live in `models/mlflow_tracking/`, and `models/mlflow/` is gitignored. To log to a shared server instead of these files, see [MLflow server](ops/mlflow.md).
