# OpenBao vault for the production secrets, compose/vault.yml
# (docs/ops/vault.md). The targets use the production project, PROD_PROJECT,
# whatever COMPOSE_EXTRAS holds. The unseal key is kept in .vault/<project>/.
.PHONY: vault-up vault-seed vault-down

VAULT_COMMAND := uv run python -m scripts.vault

vault-up: ## Start, initialise and unseal OpenBao and render its secrets into SECRETS_DIR
	$(VAULT_COMMAND) up --project $(PROD_PROJECT)

# VAULT_REPLACE=<name>[,<name>] reaches the script through the environment.
vault-seed: ## Store the current production secrets in OpenBao, or generate them, and render them
	$(VAULT_COMMAND) seed --project $(PROD_PROJECT)

vault-down: ## Stop OpenBao (its volume is kept)
	$(VAULT_COMMAND) down --project $(PROD_PROJECT)
