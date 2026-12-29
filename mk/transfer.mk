# Copy one model version from the local stack into the production stack.
.PHONY: prod-transfer

# Compose service whose image and database login the catalog import uses. It
# must connect to Postgres as the database owner: the import writes to every
# catalog table except predictions.
TRANSFER_IMPORT_SERVICE := ml-api

# The document arrives on stdin, so the container needs no bind mount.
# --no-deps leaves the running production containers alone.
TRANSFER_IMPORT := $(COMPOSE_PROD) run --rm --no-deps -T --entrypoint python $(TRANSFER_IMPORT_SERVICE) -m models.db.transfer import

# Like BUNDLES_REPLACE, but for /bundles/<name>/<version> only ($$1 and $$2).
# The copy goes to a staging directory first, so a failed copy leaves the
# current bundle in place; the swap itself is two renames within one volume.
# The replaced bundle waits in .previous/<name>/<version>, so the next run, for
# any model, first puts back a bundle that an interrupted swap left there.
# Only the two fixed work directories are ever deleted.
BUNDLE_REPLACE := set -e; mkdir -p /bundles/.previous; cd /bundles/.previous; \
	for old in */*; do \
		if [ -d "$$old" ] && [ ! -e "/bundles/$$old" ]; then mv "$$old" "/bundles/$$old"; fi; \
	done; \
	cd /; rm -rf /bundles/.previous /bundles/.incoming; \
	mkdir /bundles/.incoming; cp -a /src/. /bundles/.incoming/; \
	mkdir -p "/bundles/$$1" "/bundles/.previous/$$1"; \
	if [ -e "/bundles/$$1/$$2" ]; then mv "/bundles/$$1/$$2" "/bundles/.previous/$$1/$$2"; fi; \
	mv /bundles/.incoming "/bundles/$$1/$$2"; rm -rf /bundles/.previous

# MODEL and VERSION are read from the environment, where make puts variables
# from its command line, so the shell never parses their values. Both become
# path components: a leading dot or a slash could leave the bundles directory.
#
# Order matters. The dry run finds catalog conflicts before the volume changes
# (and fails if the volume, which Compose treats as external, doesn't exist),
# and the bundle is copied before the import can move an alias to it.
prod-transfer: ## Copy one model version into production: bundle and catalog rows (MODEL=<name> VERSION=<n>)
	@set -e; \
	if [ -z "$$MODEL" ] || [ -z "$$VERSION" ]; then \
		echo "Usage: make prod-transfer MODEL=<name> VERSION=<n>" >&2; exit 1; \
	fi; \
	for part in "$$MODEL" "$$VERSION"; do \
		case "$$part" in .*|*[!A-Za-z0-9._-]*) \
			echo "MODEL and VERSION may hold only letters, digits, '.', '_' and '-', and can't start with '.'" >&2; exit 1;; \
		esac; \
	done; \
	src=$$(docker compose config --format json | $(BUNDLES_SOURCE_DIR)); \
	volume=$$($(COMPOSE_PROD) config --format json | $(BUNDLES_VOLUME_NAME)); \
	bundle="$$src/$$MODEL/$$VERSION"; \
	transfer=$$(uv run python -m models.db.transfer export --bundle "$$bundle"); \
	printf '%s\n' "$$transfer" | $(TRANSFER_IMPORT) --dry-run; \
	echo "Copying $$bundle into volume $$volume"; \
	docker run --rm \
		--mount type=bind,src="$$bundle",dst=/src,readonly \
		--mount type=volume,src="$$volume",dst=/bundles \
		$(BUNDLES_COPY_IMAGE) \
		sh -c '$(BUNDLE_REPLACE)' sh "$$MODEL" "$$VERSION"; \
	printf '%s\n' "$$transfer" | $(TRANSFER_IMPORT) || { \
		echo "The bundle is in $$volume, but its catalog rows are not. Run this target again before restarting ml-api." >&2; exit 1; \
	}; \
	echo "Bundles load at startup. To serve $$MODEL $$VERSION, restart the API and the workers:"; \
	echo "  $(COMPOSE_PROD) restart ml-api worker"
