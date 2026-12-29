# ML Engineer Challenge

.PHONY: download_all_datasets lint format docstrings tests test-unit test-integration test-e2e test-performance coverage-files ci check-all train reproduce optimize quant-sweep benchmarks validate ab_test drift regression similarity serving-bundle db-up db-down db-init dataset-seed dataset-list model-list model-card run-list job-list api-dev api-up api-down openapi postman prod-bundles prod-up prod-down load-test profile-memory profile-memory-serve profile-memory-native worker-image part1 part1-report demo requirements check-requirements _requirements-export

# Linux CPU wheels from uv.lock. pip needs the same index or it looks on PyPI.
PYTORCH_CPU_INDEX := https://download.pytorch.org/whl/cpu
REQUIREMENTS_FILE := requirements.txt

download_all_datasets: ## Create datasets/ (if needed) and download all datasets
	mkdir -p datasets
	uv run python scripts/download_datasets.py --dataset all --data-dir datasets

lint: ## Run ruff + docstring coverage on first-party packages
	uv run ruff check models api
	uv run ruff format --check models api
	uv run interrogate models api

# Fresh export on stdout: CPU torch index first, then uv export of uv.lock.
_requirements-export:
	@echo '# CPU-only PyTorch on Linux. pip uses this extra index so it installs'
	@echo '# the +cpu wheels from uv.lock and does not pull CUDA wheels from PyPI.'
	@echo '# uv remains the primary install path; see README.'
	@echo '--extra-index-url $(PYTORCH_CPU_INDEX)'
	@echo
	@uv export --frozen --format requirements-txt

requirements: ## Write requirements.txt from uv.lock (CPU torch index at the top)
	@$(MAKE) --no-print-directory _requirements-export > $(REQUIREMENTS_FILE)

check-requirements: ## Fail if requirements.txt does not match a fresh uv export
	@tmp="$$(mktemp)"; \
	$(MAKE) --no-print-directory _requirements-export > "$$tmp"; \
	if ! diff -u $(REQUIREMENTS_FILE) "$$tmp"; then \
	  rm -f "$$tmp"; \
	  echo "requirements.txt is out of date. Run 'make requirements' and commit the result." >&2; \
	  exit 1; \
	fi; \
	rm -f "$$tmp"

format: ## Format code with ruff
	uv run ruff format models api

docstrings: ## Check docstring coverage (interrogate)
	uv run interrogate models api

COVERAGE_INCLUDE := 'models/*,api/*'
# Minimum line coverage for each gate. coverage.py's ``fail_under`` is one
# number for the whole report, so the api/ gate is a second report on
# the same data, filtered with --include.
COVERAGE_MIN := 90
API_COVERAGE_MIN := 90

tests: test-unit ## Run the pytest suite with coverage (unit layer)

test-unit: ## Run unit tests with coverage (same suite as ``make tests``)
	# Prefer ``coverage run`` over pytest-cov: the pytest-cov plugin can abort
	# with current torch/triton builds. Measure first-party packages only.
	# Default pytest addopts skip integration, e2e, and performance markers.
	uv run coverage run -m pytest tests/ -v
	uv run coverage report --include=$(COVERAGE_INCLUDE) --show-missing --fail-under=$(COVERAGE_MIN)
	@echo "api/ line coverage (must be >= $(API_COVERAGE_MIN)%):"
	uv run coverage report --include='api/*' --format=total --precision=2 --fail-under=$(API_COVERAGE_MIN)

# Loads .env when present (DATABASE_URL, REDIS_URL, ...); variables already set
# in the shell win. Tests skip when Postgres or Redis is unreachable.
test-integration: ## Run integration tests against real Postgres and Redis (env from .env)
	uv run $(if $(wildcard .env),--env-file .env,) pytest -m integration -v

test-e2e: ## Run tests/e2e against the Compose stack
	uv run pytest tests/e2e -m e2e -v

test-performance: ## Run tests/performance (load and memory)
	uv run pytest tests/performance -m performance -v

coverage-files: ## Write coverage.xml and htmlcov/ from the last `make tests` run
	uv run coverage xml --include=$(COVERAGE_INCLUDE) --fail-under=0 -o coverage.xml
	uv run coverage html --include=$(COVERAGE_INCLUDE) --fail-under=0 -d htmlcov

ci: ## Targeted CI suite: contracts, shipped configs, transform golden, train smoke
	uv run pytest \
		tests/models/test_alembic_migrations.py \
		tests/models/test_load_model.py \
		tests/models/test_reproduce.py \
		tests/models/test_model_cards.py \
		tests/models/test_train_config.py \
		tests/models/test_job_contracts.py \
		tests/models/test_shipped_configs.py \
		tests/models/test_transform_golden.py \
		tests/models/test_transforms.py \
		tests/models/test_train_smoke.py \
		-v --tb=short

train: ## Train from a YAML config (CONFIG=configs/train/....yml; ALLOW_DIRTY=1 to permit a dirty tree)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make train CONFIG=configs/train/resnet50_cifar100.yml"; exit 1; fi
	uv run python -m models.train --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

reproduce: ## Reproduce a training_run (RUN_ID=<uuid>; ALLOW_MISMATCH=1 / ALLOW_DIRTY=1 optional)
	@if [ -z "$(RUN_ID)" ]; then echo "Usage: make reproduce RUN_ID=<training_run_uuid>"; exit 1; fi
	uv run python -m models.reproduce --run-id $(RUN_ID) \
		$(if $(filter 1 true yes TRUE YES,$(ALLOW_MISMATCH)),--allow-mismatch,) \
		$(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

optimize: ## Export/quantize from a YAML config (CONFIG=configs/optimize/....yml; ALLOW_DIRTY=1 to permit a dirty tree)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make optimize CONFIG=configs/optimize/efficientnet_b0_tiny_imagenet.yml"; exit 1; fi
	uv run python -m models.optimize --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

quant-sweep: ## INT8 grid sweep (CONFIG=configs/optimize/....yml; ALLOW_DIRTY=1)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make quant-sweep CONFIG=configs/optimize/efficientnet_b0_tiny_imagenet.yml"; exit 1; fi
	uv run python scripts/quant_sweep.py --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

benchmarks: ## Aggregate MLflow optimize metrics into benchmarks/ comparison report
	uv run python -m models.benchmarks_report --output-dir benchmarks

validate: ## Release-gate validate from a YAML config (CONFIG=configs/validate/....yml; ALLOW_DIRTY=1 to permit a dirty tree)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make validate CONFIG=configs/validate/efficientnet_b0_tiny_imagenet.yml"; exit 1; fi
	uv run python -m models.validate --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

ab_test: ## Offline A/B test from a YAML config (CONFIG=configs/ab_test/....yml; ALLOW_DIRTY=1 to permit a dirty tree)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make ab_test CONFIG=configs/ab_test/efficientnet_b0_tiny_imagenet.yml"; exit 1; fi
	uv run python -m models.ab_test --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

drift: ## Drift detection vs validate reference (CONFIG=configs/drift/....yml; ALLOW_DIRTY=1 to permit a dirty tree)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make drift CONFIG=configs/drift/efficientnet_b0_tiny_imagenet.yml"; exit 1; fi
	uv run python -m models.drift --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

regression: ## Performance regression vs production_ready (CONFIG=configs/regression/....yml; ALLOW_DIRTY=1 to permit a dirty tree)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make regression CONFIG=configs/regression/efficientnet_b0_tiny_imagenet.yml"; exit 1; fi
	uv run python -m models.regression --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

similarity: ## Build the image similarity index (CONFIG=configs/similarity/....yml; MODEL_URI=models:/... optional; CARD_DIR=docs/model_cards optional; ALLOW_DIRTY=1)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make similarity CONFIG=configs/similarity/efficientnet_b0_tiny_imagenet.yml [MODEL_URI=models:/efficientnet_b0_tiny_imagenet/<version>]"; exit 1; fi
	uv run python -m models.similarity --config $(CONFIG) $(if $(MODEL_URI),--model-uri $(MODEL_URI),) $(if $(CARD_DIR),--card-dir $(CARD_DIR),) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

serving-bundle: ## Export ONNX serving bundle (MODEL=<name>; VERSION=<n> optional)
	@if [ -z "$(MODEL)" ]; then echo "Usage: make serving-bundle MODEL=<name> [VERSION=<n>]"; exit 1; fi
	uv run python -m models.serving_bundle --model $(MODEL) $(if $(VERSION),--version $(VERSION),)

part1: ## End-to-end Part 1 pipeline (MODEL=efficientnet_b0_tiny_imagenet|resnet50_cifar100|yolov8n; DRY_RUN=1; ALLOW_DIRTY=1; SMOKE=1)
	@if [ -z "$(MODEL)" ]; then echo "Usage: make part1 MODEL=efficientnet_b0_tiny_imagenet"; exit 1; fi
	uv run python -m models.part1 --model $(MODEL) $(if $(filter 1 true yes TRUE YES,$(DRY_RUN)),--dry-run,) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,) $(if $(filter 1 true yes TRUE YES,$(SMOKE)),--smoke,)

part1-report: ## Copy Part 1 validate/A-B/drift/regression summaries into reports/part1/$(MODEL)/ (SMOKE=1 copies the smoke run's into reports/part1/smoke/$(MODEL)/)
	@if [ -z "$(MODEL)" ]; then echo "Usage: make part1-report MODEL=efficientnet_b0_tiny_imagenet"; exit 1; fi
	uv run python -m models.part1 --model $(MODEL) --report $(if $(filter 1 true yes TRUE YES,$(SMOKE)),--smoke,)

demo: ## Quick Part 1 path: smoke datasets + catalog + part1 for every model (DRY_RUN=1; ALLOW_DIRTY=1)
	uv run python -m models.demo $(if $(filter 1 true yes TRUE YES,$(DRY_RUN)),--dry-run,) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

db-up: ## Start local Postgres (docker compose) and wait until healthy
	docker compose up -d --wait postgres

db-down: ## Stop local Postgres
	docker compose stop postgres

db-init: ## Apply Alembic migrations to head (requires DATABASE_URL / configs/database.yml)
	uv run python -m models.db

dataset-seed: ## Register CIFAR-100, Tiny-ImageNet, and COCO sample catalog defaults
	uv run python -m models.dataset_cli seed

dataset-list: ## List registered datasets
	uv run python -m models.dataset_cli list

model-list: ## List registered model records
	uv run python -m models.model_cli list

model-card: ## Write model card(s): ID=<uuid> or SHIPPED=1 for the starter cards (OUT=docs/model_cards optional)
	@if [ "$(SHIPPED)" = "1" ] || [ "$(SHIPPED)" = "true" ]; then \
		uv run python -m models.model_cli card --shipped $(if $(OUT),--out $(OUT),); \
	elif [ -z "$(ID)" ]; then \
		echo "Usage: make model-card ID=<model_uuid>   OR   make model-card SHIPPED=1   (optional: OUT=<dir>)"; \
		exit 1; \
	else \
		uv run python -m models.model_cli card --id $(ID) $(if $(OUT),--out $(OUT),); \
	fi

run-list: ## List catalog training runs
	uv run python -m models.run_cli list

job-list: ## List catalog later-job runs (optimize/validate/A-B/drift/regression)
	uv run python -m models.job_cli list

api-dev: ## Run catalog API locally (uvicorn; expects Postgres on DATABASE_URL)
	uv run uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# docs/api/openapi.json comes from app.openapi(); the Postman collection
# comes from that file. tests/api/test_api_docs.py fails when either is stale.
openapi: ## Write docs/api/openapi.json from the FastAPI app
	uv run python -m scripts.export_openapi

postman: openapi ## Refresh openapi.json, then write docs/api/postman_collection.json from it
	uv run python -m scripts.export_postman

# Services of the API stack. Postgres is left out of api-down because
# Part 1 training shares it; db-down stops it.
API_STACK_SERVICES := gateway ml-api worker redis prometheus alertmanager alert-sink grafana

# Optional Compose overrides: COMPOSE_EXTRAS=tls,backup appends
# -f compose/tls.yml -f compose/backup.yml to the local and production stacks.
# The production stack also gets compose/<name>.prod.yml where that file exists.
COMPOSE_EXTRAS ?=
comma := ,
COMPOSE_EXTRA_NAMES := $(subst $(comma), ,$(COMPOSE_EXTRAS))
COMPOSE_EXTRA_FILES := $(foreach name,$(COMPOSE_EXTRA_NAMES),-f compose/$(name).yml)
COMPOSE_EXTRA_PROD_FILES := $(foreach name,$(COMPOSE_EXTRA_NAMES),-f compose/$(name).yml$(patsubst %, -f %,$(wildcard compose/$(name).prod.yml)))
COMPOSE_LOCAL := docker compose$(if $(COMPOSE_EXTRA_FILES), -f docker-compose.yml $(COMPOSE_EXTRA_FILES))

api-up: ## Build and start the Compose stack (gateway, ml-api, worker, redis, postgres) and wait until healthy; add COMPOSE_PROFILES=monitoring for Prometheus, Alertmanager + Grafana
	$(COMPOSE_LOCAL) up -d --build --wait

api-down: ## Stop the Compose API stack (Postgres left running; use db-down to stop it)
ifeq ($(COMPOSE_EXTRA_FILES),)
	$(COMPOSE_LOCAL) stop $(API_STACK_SERVICES)
else
	@set -e; \
	services=$$($(COMPOSE_LOCAL) --profile '*' config --services); \
	services=$$(printf '%s\n' $$services | grep -vx postgres); \
	$(COMPOSE_LOCAL) stop $$services
endif

# Production stack: docker-compose.prod.yml over docker-compose.yml, as
# the separate Compose project `ml-prod`. Secrets are read from SECRETS_DIR
# (see .env.example). The project is passed with -p, which beats a
# COMPOSE_PROJECT_NAME in the shell or .env (that would beat the file's own
# `name:`), so these targets never act on the local stack or its pgdata.
PROD_PROJECT ?= ml-prod
COMPOSE_PROD := docker compose -p $(PROD_PROJECT) -f docker-compose.yml -f docker-compose.prod.yml$(if $(COMPOSE_EXTRA_PROD_FILES), $(COMPOSE_EXTRA_PROD_FILES))
BUNDLES_COPY_IMAGE ?= busybox:1.37
# Copy into a staging directory on the volume first, so a failed copy leaves
# the current bundles in place; only then swap the old entries for the new
# ones, which are renames within one volume.
BUNDLES_REPLACE := set -e; staging=/bundles/.incoming; \
	find /bundles -mindepth 1 -maxdepth 1 -name .incoming -exec rm -rf {} +; \
	mkdir "$$staging"; cp -a /src/. "$$staging"/; \
	find /bundles -mindepth 1 -maxdepth 1 ! -name .incoming -exec rm -rf {} +; \
	find "$$staging" -mindepth 1 -maxdepth 1 -exec mv {} /bundles/ \; ; \
	rmdir "$$staging"
# Both names come from Compose itself, so the shell, .env and the defaults
# resolve exactly as they do for `prod-up` and `api-up`: the volume from the
# production config, the source from the local stack's bundle mount.
BUNDLES_VOLUME_NAME := python3 -c 'import json, sys; print(json.load(sys.stdin)["volumes"]["serving-bundles"]["name"])'
BUNDLES_SOURCE_DIR := python3 -c 'import json, sys; print(next(m["source"] for m in json.load(sys.stdin)["services"]["ml-api"]["volumes"] if m["target"] == "/app/serving/models"))'

# --mount (unlike -v) fails on a missing source instead of emptying the volume.
prod-bundles: ## Replace the contents of the production bundles volume (SERVING_BUNDLES_VOLUME) with SERVING_MODELS_HOST_DIR
	@set -e; \
	volume=$$($(COMPOSE_PROD) config --format json | $(BUNDLES_VOLUME_NAME)); \
	src=$$(docker compose config --format json | $(BUNDLES_SOURCE_DIR)); \
	echo "Copying $$src into volume $$volume"; \
	docker volume create "$$volume" >/dev/null; \
	docker run --rm \
		--mount type=bind,src="$$src",dst=/src,readonly \
		--mount type=volume,src="$$volume",dst=/bundles \
		$(BUNDLES_COPY_IMAGE) \
		sh -c '$(BUNDLES_REPLACE)'

prod-up: ## Build and start the production stack (2 ml-api and 2 worker replicas) and wait until healthy; COMPOSE_PROFILES=monitoring adds Prometheus, Alertmanager + Grafana
	$(COMPOSE_PROD) up -d --build --wait

prod-down: ## Stop and remove the production stack's containers (volumes kept)
	$(COMPOSE_PROD) --profile monitoring down

worker-image: ## Build the ml-api image, then the Celery worker image on top of it (docker/worker)
	docker build -f docker/ml-api/Dockerfile -t ml-api .
	docker build -f docker/worker/Dockerfile -t worker .

# --- Load tests and memory profiling (results under benchmarks/load/) ---
LOAD_USERS ?= 4
LOAD_DURATION ?= 60s
LOAD_SPAWN_RATE ?= $(LOAD_USERS)
LOAD_TARGET_URL ?= http://localhost:8000
LOAD_PHASES ?= repeat,unique
LOAD_RESULTS_DIR ?= benchmarks/load
# Container to sample with docker stats during the run (blank: none).
LOAD_CONTAINER ?=
PROFILE_PORT ?= 8001

load-test: ## Locust headless per cache phase (LOAD_USERS, LOAD_DURATION, LOAD_TARGET_URL, LOAD_API_KEY, LOAD_CONTAINER)
	uv run python scripts/run_load_test.py \
		--users $(LOAD_USERS) --spawn-rate $(LOAD_SPAWN_RATE) --duration $(LOAD_DURATION) \
		--target-url $(LOAD_TARGET_URL) --phases $(LOAD_PHASES) --results-dir $(LOAD_RESULTS_DIR) \
		$(if $(LOAD_CONTAINER),--container $(LOAD_CONTAINER),)

profile-memory: ## tracemalloc + RSS per serving model while bundles load (SERVING_MODELS_DIR)
	uv run python scripts/profile_api_memory.py load --output $(LOAD_RESULTS_DIR)/memory_load.json

profile-memory-serve: ## Run the API in-process with tracemalloc and load-test it (PROFILE_PORT, LOAD_USERS, LOAD_DURATION)
	uv run python scripts/profile_api_memory.py serve --port $(PROFILE_PORT) \
		--users $(LOAD_USERS) --duration $(LOAD_DURATION) --phases $(LOAD_PHASES) \
		--results-dir $(LOAD_RESULTS_DIR) --output $(LOAD_RESULTS_DIR)/memory_serve.json

profile-memory-native: ## Same as profile-memory-serve under memray (native allocations); writes a flame graph
	@mkdir -p $(LOAD_RESULTS_DIR)
	uv run memray run --native --force -o $(LOAD_RESULTS_DIR)/memray_serve.bin \
		scripts/profile_api_memory.py serve --no-tracemalloc --port $(PROFILE_PORT) \
		--users $(LOAD_USERS) --duration $(LOAD_DURATION) --phases $(LOAD_PHASES) \
		--results-dir $(LOAD_RESULTS_DIR) --output $(LOAD_RESULTS_DIR)/memory_serve_native.json
	uv run memray stats $(LOAD_RESULTS_DIR)/memray_serve.bin > $(LOAD_RESULTS_DIR)/memray_stats.txt
	uv run memray flamegraph --force -o $(LOAD_RESULTS_DIR)/memray_flamegraph.html $(LOAD_RESULTS_DIR)/memray_serve.bin

check-all: ## Run format, lint, docstrings, and tests
	$(MAKE) format
	$(MAKE) lint
	$(MAKE) docstrings
	$(MAKE) tests

# Targets for optional features, one file each. Included last so they can use
# COMPOSE_LOCAL and COMPOSE_PROD.
-include mk/*.mk
