# Production readiness plan — ML Engineer Challenge

Written 2026-12-29. This file is the brief that agents read; PR status is tracked outside the repo, so agents never edit this file unless a PR says to.

## Context and scope

Parts 1–4 are done (`docs/plans/part1_remediation.md` and `docs/plans/parts2_4_plan.md`). The stack runs locally and has a single-host production override, but several things a real deployment needs are missing or manual. This plan closes those gaps in small PRs that can be built in parallel.

- **Repo:** planned against `main` at `0e65192`.
- **Constraint:** the project still has to run on a 2-core, 7.5 GB laptop. `make api-up` and the README quickstart keep working as they do today.
- **Goal:** the production Compose stack is hardened by default, and the heavier infrastructure (TLS, backups, a secrets vault, an MLflow server, Kubernetes) can be switched on locally to try it and left off otherwise.

### Findings

| Finding | Evidence | Fixed by |
| --- | --- | --- |
| Any valid API key can change the catalog and read the prediction log; catalog reads need no key | `api/routers/catalog.py`, `api/routers/predictions.py` | K1 |
| Any key can read another client's batch job, and idempotency keys are shared across clients | `get_batch` in `api/routers/batch.py`, unique indexes in `models/db/tables/predictions.py` | K2 |
| The API migrates the schema at startup and connects as the Postgres superuser | `lifespan` in `api/main.py`, `x-prod-app-env` in `docker-compose.prod.yml` | K3 |
| Redis has no password | `redis` service in `docker-compose.yml` | K4 |
| Production secrets are created by hand | `docs/deployment.md` | K5, K13 |
| A new model can't be added to production without replacing the catalog | `docs/deployment.md`, "Update a model or the code" | K6 |
| The prediction log grows forever | `models/db/repositories/predictions.py` | K7 |
| The gateway only serves HTTP | `docker/gateway/nginx.conf` | K8 |
| Alerts are evaluated but never delivered | `monitoring/prometheus/prometheus.yml` | K9 |
| No alert fires when Redis or Postgres is down, or when predictions stop being saved | `monitoring/prometheus/alerts.yml` | K9 |
| Backups are a manual command | `docs/deployment.md`, "Backups" | K10 |
| Images are built on the host and never scanned | `.github/workflows/ci.yml`, `make prod-up` | K11 |
| Experiment tracking lives in a local SQLite file | `configs/mlflow.yml` | K12 |
| The Kubernetes mapping is only a table | `docs/deployment.md` | K14 |
| An upload is read in full before the API key is checked, so a caller without a key can make the API read up to 32 MB | FastAPI parses the form before it runs `require_api_key` in `api/middleware/auth.py` | K15 |

### Decisions

- **Hardening every production deploy needs goes in `docker-compose.prod.yml`.** The local `docker-compose.yml` changes only where it has to.
- **Optional infrastructure lives in `compose/<name>.yml`** and is switched on with `COMPOSE_EXTRAS=<name>[,<name>]`.
- **Secrets stay files.** The app already reads `API_KEYS_FILE` and `DATABASE_PASSWORD_FILE`; K4 adds `REDIS_PASSWORD_FILE` in the same style. A vault or Kubernetes only has to put files at those paths.
- **No new Alembic revisions.** The head stays `0004_job_runs_similarity`, so parallel PRs don't compete for the next revision.
- **Don't put plan labels such as `K3` in code comments or user-facing docs.**

## PR sequence

16 PRs. Sizes as in the earlier plans: **S** is fewer than ~150 changed lines in one area; **M** touches two or three modules or needs a long run.

| PR | Title | Size | Depends on |
| --- | --- | --- | --- |
| K0 | Plan and scaffolding | S | — |
| K1 | API key roles and an admin-only catalog | M | K0 |
| K2 | Per-client batch jobs and idempotency | M | K0 |
| K3 | Separate migrations and a restricted database role | M | K0 |
| K4 | Redis password from a secret file | S | K0 |
| K5 | `make secrets` | S | K0; merge after K1 |
| K6 | Transfer one model into production | M | K0 |
| K7 | Prediction retention | S | K0 |
| K8 | Optional TLS with Caddy | M | K0 |
| K9 | Alertmanager | M | K0 |
| K10 | Scheduled backups | M | K0 |
| K11 | Image releases and scanning | M | K0 |
| K12 | Optional MLflow server | M | K0 |
| K13 | OpenBao vault | M | K5 |
| K14 | Helm chart | M | K1, K3, K4, K11 |
| K15 | Check the API key before reading an upload | S | K1, K2 |

### Lanes for parallel agents

| Wave | PRs | Notes |
| --- | --- | --- |
| 0 | K0 | Merge before anything else starts. |
| 1 | K1–K12 | All can start together. Run about four at a time; start with K1, K3, K6 and K2. |
| 2 | K13, K15 | K13 after K5. K15 after K1 and K2. |
| 3 | K14 | After K1, K3, K4 and K11. |

### Keeping parallel PRs from colliding

- Optional services go in `compose/<name>.yml`, each with its own `tests/api/test_compose_<name>.py` and `docs/ops/<name>.md`.
- New make targets go in `mk/<name>.mk`. The root `Makefile` includes these files last, so they can use `$(COMPOSE_LOCAL)` and `$(COMPOSE_PROD)`. Don't add prerequisites to `api-up`, `api-down`, `prod-up` or `prod-down`.
- Override-only variables are documented in `compose/<name>.env.example`. Only core settings go in `.env.example`.
- Test an override with `render_compose_extra` and `undocumented_extra_variables` from `tests/api/compose_helpers.py`. Check it on both the local and the production stack.
- Overrides that also run in production follow the production rules: no bind mounts, read-only root filesystem, `no-new-privileges`, log rotation and resource limits.
- Paths inside an override are relative to the repository root, because `docker-compose.yml` is always the first file.
- Each PR updates only the docs for its own behaviour. K14 does the final pass over `README.md` and `docs/deployment.md`.

Expected overlaps, resolved by rebasing whichever PR merges second:

- K1 and K4 both change `api/settings.py`.
- K1 and K2 both change `docs/api/README.md` and may both regenerate the OpenAPI file.
- K3 and K7 both add a subcommand to `models/db/__main__.py`. Bare `python -m models.db` must keep applying migrations.
- K3, K4 and K9 change `docker-compose.prod.yml` and `tests/api/test_compose_prod.py`.
- K8, K9 and K14 change `.github/workflows/ci.yml`.
- K6 and K7 run with the database owner. Once K3 has merged, they must use the owner credentials rather than the app role's.
- K11's override must also cover the `migrate` service from K3.

## Phase K0 — Setup

### K0 · Plan and scaffolding

**Why:** `.cursor/rules/project.mdc` only allows PRs from the two existing plans, and parallel PRs need somewhere of their own to add services and targets.

**Change:**

- Add this plan as `docs/plans/production_readiness.md` and allow K PRs in `.cursor/rules/project.mdc`.
- Add `-include mk/*.mk` at the end of `Makefile`.
- Add `COMPOSE_EXTRAS`, a comma- or space-separated list of names. Each name appends `-f compose/<name>.yml` to `$(COMPOSE_LOCAL)` and `$(COMPOSE_PROD)`. With extras set, `api-down` stops every service except `postgres`.
- Add `render_compose_extra` and `undocumented_extra_variables` to `tests/api/compose_helpers.py`.

**Tests:** in `tests/api/test_compose_prod.py`, `make -n` shows the unchanged commands without extras and the extra files with them, and the helpers render and check a throwaway override.

**Done when:** `make api-up` and `make prod-up` run exactly the same commands as before with no extras set.

## Phase K1–K2 — Access control

### K1 · API key roles and an admin-only catalog

**Why:** key tiers only set rate limits, so any valid key can change the catalog and read the prediction log. Catalog reads need no key at all.

**Change:**

- Accept `<sha256>:<tier>[:<role>]` in `parse_key_entry` in `api/settings.py`. Roles are `inference` and `admin`, and hashed keys default to `inference`.
- The legacy local `API_KEY` defaults to `admin`, set by `API_KEY_DEFAULT_ROLE`, so local use and existing tests keep working. Production drops `API_KEY`.
- Add `role` to `ApiKeyIdentity` and a `require_admin` dependency in `api/middleware/auth.py`, plus a typed `Forbidden` error in `api/exceptions.py`.
- Put `require_admin` on every route in `api/routers/catalog.py` and `api/routers/predictions.py`. Health and `/api/v1/models` stay open.
- Document the roles in `docs/api/README.md`, `.env.example` and `docs/deployment.md`.

**Tests:** role parsing and invalid roles; 401 without a key and 403 with an inference key on each catalog route. Update the tests that expect open catalog reads and run `make postman`.

**Done when:** an inference key can classify, detect, search and batch, and gets 403 on the whole catalog.

### K2 · Per-client batch jobs and idempotency

**Why:** any key can read another client's batch job, and two clients that pick the same idempotency key get each other's results.

**Change:**

- Store the caller's `key_hash` as `owner` in the `batch:job:<id>` hash in `api/services/batch_service.py`.
- `get_batch` in `api/routers/batch.py` returns the usual 404 `job_not_found` when the owner differs or is missing.
- Scope `idempotency_key` and `request_id` to the caller in `run_inference` in `api/services/inference_service.py` by storing a hash of the caller and the value. Keep `batch:<job_id>:<index>` keys as they are.
- If a response echoes either value, return the client's original value.

**Tests:** two keys with the same idempotency key or request id each get their own result, and a retry with the same key still replays. A second key can't read the first key's batch job.

**Done when:** clients can't see or collide with each other's jobs or retries.

## Phase K3–K5 — Credentials

### K3 · Separate migrations and a restricted database role

**Why:** the API migrates the schema at startup and connects as the Postgres superuser.

**Change:**

- Add `DATABASE_MIGRATE_ON_STARTUP` in `models/db/settings.py`, defaulting to true. When false, `api/main.py` checks that the schema is at head and fails if it isn't.
- Add `python -m models.db migrate` with an option to create or update an app role and grant its permissions. Grants live in `models/db/roles.py` and are reapplied after every migration.
- Grant the app role `SELECT` on `datasets`, `model_records`, `evaluations`, `predictions` and `alembic_version`, `INSERT` on `datasets` and `predictions`, and `UPDATE` on `model_records`.
- In `docker-compose.prod.yml`, add a one-shot `migrate` service from the ml-api image with an overridden entrypoint. `ml-api` and `worker` wait for `service_completed_successfully` and connect as the app role with a new `app_db_password` secret.

**Tests:** unit tests for the startup switch. An integration test against Postgres confirms the app role can serve requests and can't create tables or delete rows. Update the production Compose tests for the one-shot service.

**Done when:** `make prod-up` migrates once and then serves with the restricted role.

### K4 · Redis password from a secret file

**Why:** Redis accepts connections without a password.

**Change:**

- Add `REDIS_PASSWORD_FILE` to `api/settings.py` and apply it to `redis_url` and any explicit Celery URLs, URL-encoding the value. Keep the password out of logs and reprs.
- In production, Redis writes a `requirepass` config to tmpfs from a `redis_password` secret, and its healthcheck uses `REDISCLI_AUTH`.
- The local stack stays passwordless.

**Tests:** settings tests for the password file and production Compose tests for the new secret.

**Done when:** the production stack works with Redis auth on, and an unauthenticated `redis-cli ping` is refused.

### K5 · `make secrets`

**Why:** production secrets are created by hand.

**Change:**

- Add `scripts/make_secrets.py` and a `make secrets` target in `mk/secrets.mk`.
- Read the secret names from the `secrets:` block of `docker-compose.prod.yml`, so secrets added by other PRs are generated without editing this script.
- Generate random values for names ending in `_password`. For `api_keys`, generate one inference key and one admin key in K1's `<sha256>:<tier>:<role>` format, store only their hashes and print the plaintext once.
- Any other name is a value the user supplies, such as a webhook URL. Create it empty and say that it needs filling in.
- Never overwrite an existing file. Create the folder as `700` and the files as `644`.

**Tests:** generation, no overwrite and permissions, using a temporary directory.

**Done when:** `make secrets && make prod-up` works on a fresh checkout once the bundles and catalog are in place.

## Phase K6–K7 — Catalog operations

### K6 · Transfer one model into production

**Why:** there is no way to add one new model to production without replacing the whole catalog.

**Change:**

- Add `models/db/transfer.py`, which the ml-api image already copies. It must not import `models.serving_bundle` or anything else the image leaves out.
- `export` writes a JSON file with the model record and its lineage: datasets, files, training runs and their `source_run_id` ancestors, job runs and evaluations. Move `_job_matches_model` from `models/serving_bundle.py` into `models/db/` and use it from both.
- `import` inserts those rows in dependency order in one transaction. It reuses rows that already exist, remaps files and datasets that match on their unique keys, and applies the alias with `set_alias` after `require_passing_evaluation`.
- `make prod-transfer MODEL=<name> VERSION=<n>` in `mk/transfer.mk` exports from the local catalog, imports through a one-off container on the production network and copies only that bundle directory into the bundles volume. Support similarity bundles through `index.json`'s `embedder.model_id`.
- Name it `transfer` because `models/model_cli.py` already has `promote`.

**Tests:** two SQLite catalogs with foreign keys enabled, covering re-runs, remapping and alias replacement. One Postgres integration test.

**Done when:** a new model version can be added to production while existing predictions stay intact.

### K7 · Prediction retention

**Why:** the prediction log grows forever.

**Change:**

- Add `delete_predictions_before` to `models/db/repositories/predictions.py`, deleting in batches, and a `python -m models.db prune-predictions --days N` command.
- Add `compose/retention.yml` with a small scheduled service that runs the command daily as the owner role. `PREDICTION_RETENTION_DAYS` sets the window.
- Leave out a new `created_at` index for now to avoid a migration.

**Tests:** only rows older than the cutoff are deleted, across several batches.

**Done when:** the retention service removes old predictions and leaves recent ones.

## Phase K8–K12 — Operations

### K8 · Optional TLS with Caddy

**Why:** the gateway only serves HTTP.

**Change:**

- Add `compose/tls.yml` with a Caddy service that publishes 80 and 443 and removes the gateway's published port.
- `TLS_DOMAIN` defaults to `localhost`, which uses Caddy's internal certificate. A real domain gets a Let's Encrypt certificate.
- Make `docker/gateway/nginx.conf` include an optional `real_ip` snippet. The TLS override supplies one that trusts the frontend subnet and passes through `X-Forwarded-Proto`.
- Persist Caddy's certificates in a named volume.

**Tests:** Compose rendering for the override. Validate the Caddyfile and the Nginx config in CI.

**Done when:** `COMPOSE_EXTRAS=tls make api-up` serves HTTPS locally, and the per-IP limit still sees each client's address.

### K9 · Alertmanager

**Why:** alerts are evaluated but never delivered.

**Change:**

- Add `alertmanager` and a small `alert-sink` webhook receiver to the `monitoring` profile in `docker-compose.yml`, and to `API_STACK_SERVICES` in `Makefile`. The sink logs alerts.
- Add an `alerting:` section to `monitoring/prometheus/prometheus.yml` and a config at `monitoring/alertmanager/alertmanager.yml`.
- In production, read an `alert_webhook_url` secret and give Alertmanager access to `frontend` so it can reach Slack or a similar service. An empty value falls back to the sink.
- Export whether the API can reach Redis and Postgres as a gauge read at scrape time, as `batch_queue_depth` is, with a short timeout so that an outage can't stall the scrape.
- Add alert rules for Redis unreachable, Postgres unreachable, and predictions not being saved (`prediction_log_failures_total`).

**Tests:** extend `tests/monitoring/test_monitoring_stack.py`, cover the new gauge with each dependency up and down, and add `amtool check-config` to the CI monitoring job.

**Done when:** stopping the API, Redis or Postgres each produces a logged alert in the sink.

### K10 · Scheduled backups

**Why:** backups are a manual command.

**Change:**

- Add `compose/backup.yml` with a Postgres-client service that runs `pg_dump -Fc` daily into a `backups` volume and keeps `BACKUP_KEEP` copies.
- Optionally upload to S3-compatible storage with rclone, configured through a secret file.
- Add `make backup-now` and `make backup-verify` in `mk/backup.mk`. The second restores the latest dump into a scratch database.

**Tests:** Compose rendering and a shell-level check of the retention logic.

**Done when:** a scheduled dump is written and `make backup-verify` restores it.

### K11 · Image releases and scanning

**Why:** production builds images on the host, and nothing scans them.

**Change:**

- Add `.github/workflows/release.yml`, which builds `ml-api`, `worker` and `gateway` on pushes to `main` and on version tags, scans them with Trivy, and pushes them to GHCR tagged with the commit SHA and version.
- Add `compose/images.yml`, which sets `image:` for those services from `IMAGE_REGISTRY` and `IMAGE_TAG` and removes `build:`.

**Tests:** Compose rendering for the override. Run the workflow on a branch without pushing.

**Done when:** `COMPOSE_EXTRAS=images IMAGE_TAG=<sha> make prod-up` pulls and runs published images.

### K12 · Optional MLflow server

**Why:** experiment tracking lives in a local SQLite file.

**Change:**

- Add a standalone `compose/mlflow.yml` with an MLflow server, its own Postgres and an S3-compatible store such as SeaweedFS. MLflow proxies artifacts, so clients need no storage credentials. This file is run on its own, not through `COMPOSE_EXTRAS`.
- In `models/mlflow_tracking/client.py`, when the tracking URI is HTTP and no artifact root was set, leave `artifact_location` unset so the server's proxy is used.
- Add `make mlflow-up` and `make mlflow-down` in `mk/mlflow.mk` and document `MLFLOW_TRACKING_URI`. The default stays local SQLite.

**Tests:** unit test for the artifact location choice.

**Done when:** a smoke training run logs to the server and its artifacts can be downloaded again.

## Phase K13–K14 — Vault and Kubernetes

### K13 · OpenBao vault

**Why:** secrets are plain files on the host.

**Change:**

- Add `compose/vault.yml` with OpenBao using file storage in a named volume, and an agent that renders each secret into `SECRETS_DIR`.
- `make vault-up` in `mk/vault.mk` initialises and unseals OpenBao for local use, keeping the unseal key in a gitignored folder.
- `make vault-seed` stores the current secrets, or generates them with the K5 script.
- Read the list of secrets from the production Compose file, as K5 does.
- Document that a real deployment should use auto-unseal and keep the unseal material off the host.

**Tests:** Compose rendering and the rendering template.

**Done when:** the production stack starts from secrets rendered by OpenBao.

### K14 · Helm chart

**Why:** the Kubernetes mapping in `docs/deployment.md` is only a table.

**Change:**

- Add `deploy/helm/ml-api/` with Deployments for the API and worker, a Service, an Ingress, an HPA, a pre-upgrade migration Job and a ConfigMap.
- Reference existing Kubernetes Secrets and mount them at the same `/run/secrets` paths.
- Include optional Postgres and Redis for local kind or k3d clusters, and accept external ones for real use.
- Load bundles with an init container from object storage or a read-only volume.
- Add `make k8s-local` in `mk/k8s.mk` to bring the chart up on kind.
- Update `README.md` and `docs/deployment.md` to cover everything from this plan that has merged.

**Tests:** `helm lint` and `helm template` in CI.

**Done when:** the chart runs on a local kind cluster and answers a classify request.

## Phase K15 — Upload authentication

### K15 · Check the API key before reading an upload

**Why:** FastAPI reads and parses the whole form before it runs a route's dependencies. A request with a missing or unknown key gets its 401 only after the API has read the upload, which can be 32 MB.

**Change:**

- Reject a missing or unknown key before the body is read on the classify, detect, similar and batch routes. Use one shared mechanism, such as a custom `APIRoute` class, that reuses the existing key lookup.
- Keep `require_api_key` as the source of the OpenAPI security scheme. Status codes, error bodies and `X-Request-ID` stay the same.

**Tests:** on each upload route, a request without a valid key gets 401 and its body is never read. A valid key still works, and 503 is still returned when no keys are configured.

**Done when:** no upload route reads a request body before it has accepted the key.

## Running each PR

- Name branches `prod-ready/<id>-<slug>`, for example `prod-ready/k1-api-key-roles`.
- Test stacks under their own project name (`docker compose -p ml-dev …`), so the training catalog in the local `pgdata` volume is left alone.
- Stop for a human review on K1, K2, K3, K11 and K15, since they touch auth, database access or CI.

### Definition of done for every PR

The Part 1 and Parts 2–4 lists apply, plus:

- [ ] `make lint`, `make ci` and the changed tests pass with `DATABASE_LOAD_DOTENV=false DATABASE_ENABLED=false`.
- [ ] Compose changes pass `tests/api/test_compose_stack.py`, `tests/api/test_compose_prod.py` and the override's own tests.
- [ ] Route or auth changes regenerate the OpenAPI file and Postman collection with `make postman`.
- [ ] No new Alembic revision and no new secret value in code, images or Compose files.
- [ ] `make api-up` still works with no extras set.
