# Dumps on demand and restore checks for compose/backup.yml
# (docs/ops/backup.md). Both run inside the running `backup` container, which
# has the credentials and the volume. They name its files themselves, so they
# work whatever COMPOSE_EXTRAS holds.
#
#   make backup-now               # local stack
#   make backup-now STACK=prod    # production stack
.PHONY: backup-now backup-verify

STACK ?= local
BACKUP_COMPOSE_local := docker compose -f docker-compose.yml -f compose/backup.yml
BACKUP_COMPOSE_prod := docker compose -p $(PROD_PROJECT) -f docker-compose.yml -f docker-compose.prod.yml -f compose/backup.yml -f compose/backup.prod.yml
BACKUP_COMPOSE = $(or $(BACKUP_COMPOSE_$(STACK)),$(error STACK must be local or prod, not "$(STACK)"))
BACKUP_RUN = $(BACKUP_COMPOSE) exec -T backup bash /usr/local/bin/backup.sh

backup-now: ## Dump the catalog database now (STACK=prod for production; needs COMPOSE_EXTRAS=backup running)
	$(BACKUP_RUN) now

backup-verify: ## Restore the newest dump into a scratch database, check it and drop it (STACK=prod for production)
	$(BACKUP_RUN) verify
