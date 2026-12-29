# Optional MLflow server, compose/mlflow.yml (docs/ops/mlflow.md).
.PHONY: mlflow-up mlflow-down mlflow-db-upgrade mlflow-requirements

# As an override, the file would rename the API stack's project.
ifneq ($(filter mlflow,$(COMPOSE_EXTRA_NAMES)),)
$(error compose/mlflow.yml is a separate stack. Use `make mlflow-up`, not COMPOSE_EXTRAS=mlflow)
endif

# -p beats a COMPOSE_PROJECT_NAME in the shell or .env, as for COMPOSE_PROD.
# Compose looks for .env next to the first file, so name the one in the
# repository root, where the settings of the other stacks are too.
MLFLOW_PROJECT ?= ml-mlflow
COMPOSE_MLFLOW := docker compose -p $(MLFLOW_PROJECT)$(if $(wildcard .env), --env-file .env) -f compose/mlflow.yml

mlflow-up: ## Build and start the optional MLflow server on 127.0.0.1:5000 (MLFLOW_PORT) and wait until healthy
	$(COMPOSE_MLFLOW) up -d --build --wait

mlflow-down: ## Stop and remove the MLflow server's containers (volumes kept)
	$(COMPOSE_MLFLOW) down

mlflow-db-upgrade: ## Update the MLflow database schema after an MLflow upgrade (back up first; docs/ops/mlflow.md)
	$(COMPOSE_MLFLOW) run --rm --build mlflow sh -c 'mlflow db upgrade "$$MLFLOW_BACKEND_STORE_URI"'

mlflow-requirements: ## Lock docker/mlflow/requirements.txt to the versions in uv.lock
	uv export --frozen --no-hashes --quiet | uv pip compile docker/mlflow/requirements.in \
		--constraints - --universal --python-version 3.12 --generate-hashes --quiet \
		--custom-compile-command "make mlflow-requirements" \
		--output-file docker/mlflow/requirements.txt
