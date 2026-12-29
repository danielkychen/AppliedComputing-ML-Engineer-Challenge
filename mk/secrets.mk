# Secret files for docker-compose.prod.yml (docs/deployment.md#deploy).
# Names and paths come from that file's `secrets:` block, resolved with the
# shell and .env as Compose resolves them. Existing files are kept.
.PHONY: secrets

secrets: ## Create the missing production secret files in SECRETS_DIR and print new API keys once
	uv run python -m scripts.make_secrets
