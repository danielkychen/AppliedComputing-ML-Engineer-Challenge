# Deployment and scaling

How to run the API in production with `docker-compose.prod.yml`, how to scale it, and how to run it on [Kubernetes](#kubernetes) with the Helm chart.

## What gets deployed

```mermaid
flowchart LR
    client[Client] -->|HTTPS| tls[Caddy or your TLS proxy]
    tls -->|HTTP| gateway[gateway: Nginx]
    gateway --> api[ml-api: 2 replicas]
    api --> redis[(Redis)]
    api --> pg[(Postgres)]
    worker[worker: 2 replicas] --> redis
    worker --> pg
    bundles[(Bundles volume)] -.-> api
    bundles -.-> worker
    prom[Prometheus] -.-> api
    grafana[Grafana] -.-> prom
    prom -.-> alerts[Alertmanager]
```

Only the gateway, or Caddy when [HTTPS](#tls-and-client-addresses) is on, publishes a port. Prometheus, Alertmanager and Grafana are optional, and so are [HTTPS, backups and retention](#optional-services). The stack runs on **one Docker host** as its own Compose project, `ml-prod`, with its own volumes, so it never touches the local stack or the training database.

With the default limits, the containers can use up to 3.5 CPUs and 4.4 GiB (5.4 GiB with the memory setting in step 2). Monitoring adds 1.2 CPUs and 1 GiB.

## Deploy

You need Docker with Compose and Buildx, and a checkout of this repository that contains the bundles to serve in `serving/models/` ([how to build them](../serving/README.md)). Run every command from the repository root.

The steps use this shortcut. If you turn on [optional services](#optional-services), add their files to it as well.

```bash
alias prod='docker compose -p ml-prod -f docker-compose.yml -f docker-compose.prod.yml'
```

**1. Create the secrets.** `secrets/` is gitignored. The containers run as other users, so the files must be readable by everyone; the folder itself is not. If you want another folder, set `SECRETS_DIR` in `.env` first.

```bash
make secrets
```

This creates a file for each secret that `docker-compose.prod.yml` declares, and never replaces a file that already exists:

- **Passwords:** each `*_password` gets a random value.
- **API keys:** `api_keys` gets the hashes of one `inference` key for your clients and one `admin` key for the catalog and the prediction log, both on the `internal` tier. The keys themselves are printed once, so save them somewhere safe. Don't give the admin key to clients.
- **Other secrets:** these are created empty. Fill in each one that the output says needs a value.

The webhook URL for [alerts](#alerts) is optional and defaults to `/dev/null`, so `make secrets` skips it. To use one, set `ALERT_WEBHOOK_URL_FILE=./secrets/alert_webhook_url` in `.env`, run `make secrets` again and write the URL into that file.

To keep the secrets in a vault instead, follow [OpenBao vault](ops/vault.md), which creates the same files.

To add another API key later, append its hash:

```bash
read -rs KEY
printf '%s:internal:inference\n' "$(printf %s "$KEY" | sha256sum | cut -d' ' -f1)" >> secrets/api_keys
```

**2. Set the options** in `.env`. For the three trained models and the similarity index, start with:

```
SERVING_FORMAT_OVERRIDES=yolov8n_detection=int8
ML_API_MEMORY=1536M
```

The default of 1,024 MiB per API replica is too tight with the similarity index: the [load test](../benchmarks/api_load_test.md#container) reached it. Without the index, the default leaves more room.

**3. Copy the bundles** into the production volume:

```bash
make prod-bundles
```

**4. Copy the catalog.** The production database starts empty, and classify and detect return 404 for a model that isn't in the catalog. Copy it from the training database before the API first starts. Keep dumps outside the repository, so they can't be committed:

```bash
mkdir -p -m 700 ~/ml-backups
docker compose exec -T postgres sh -c 'pg_dump -Fc -U "$POSTGRES_USER" "$POSTGRES_DB"' > ~/ml-backups/catalog.dump
prod up -d --wait postgres
prod exec -T postgres sh -c 'pg_restore --no-owner --no-acl --exit-on-error -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < ~/ml-backups/catalog.dump
```

**5. Start the stack.** A one-shot `migrate` container first updates the schema and creates the [restricted database role](#database-roles). The API and the workers start once it succeeds, so it's normal for `prod ps -a` to show it as exited with code 0. Add `COMPOSE_PROFILES=monitoring` in front for Prometheus, Alertmanager and Grafana.

```bash
make prod-up
```

**6. Check it.** `status` should be `ok`, and the second command should list every model.

```bash
curl -s http://localhost:8000/health
curl -s http://localhost:8000/api/v1/models
```

`make prod-down` stops the stack and keeps its data.

### Optional services

`COMPOSE_EXTRAS` adds services from `compose/` to `make prod-up` and `make api-up`. List several with commas, and pass the same list to `make prod-down` or `make api-down`.

| `COMPOSE_EXTRAS` | Adds |
| --- | --- |
| `tls` | [HTTPS with Caddy](ops/tls.md) |
| `backup` | [Daily database dumps](ops/backup.md) |
| `backup-upload` | [Copies of those dumps in object storage](ops/backup.md#off-site-copies), together with `backup` |
| `retention` | [Daily deletion of old predictions](ops/retention.md) |
| `vault` | [An OpenBao vault for the secrets](ops/vault.md). Run `make vault-up` and `make vault-seed` first |

```bash
COMPOSE_EXTRAS=tls,backup,retention make prod-up
```

Each service's settings are described in its `compose/<name>.env.example`.

### TLS and client addresses

The gateway serves plain HTTP, so production needs a proxy that terminates TLS in front of it.

**With the built-in proxy.** The `tls` override adds Caddy, which gets and renews the certificates, and removes the gateway's own port. Client addresses and the `https` scheme are passed through correctly. Set `TLS_DOMAIN` in `.env`, then:

```bash
COMPOSE_EXTRAS=tls make prod-up
```

[HTTPS with Caddy](ops/tls.md) covers the settings, certificates and local use.

**With your own load balancer or proxy.** Don't expose the gateway's port directly: only the proxy should be able to reach it. The gateway also needs to know which addresses to trust. It limits each client address to 20 requests per second, with bursts of 40, and by default every request appears to come from the proxy, so **all clients would share that one limit**. In the `server` block of `docker/gateway/nginx.conf`, add these lines after the `include`:

```nginx
set_real_ip_from 10.0.0.0/8;   # your proxy's address range
real_ip_header   X-Forwarded-For;
set $forwarded_proto $http_x_forwarded_proto;
```

The API also ignores the forwarded scheme until it trusts the gateway, so the links it returns would start with `http`. Set `FORWARDED_ALLOW_IPS` on the `ml-api` service, as [`compose/tls.yml`](../compose/tls.yml) does.

## Configuration and secrets

[`.env.example`](../.env.example) describes every setting. These matter most in production:

| Setting | Production default | Purpose |
| --- | --- | --- |
| `ML_API_REPLICAS`, `WORKER_REPLICAS` | 2, 2 | Number of containers |
| `ML_API_CPUS`, `ML_API_MEMORY` | 0.75, 1,024 MiB | Limits per API replica |
| `WORKER_CPUS`, `WORKER_MEMORY` | 0.5, 768 MiB | Limits per worker |
| `ML_API_CPUSET` | Any core | Cores that all API replicas share ([why](../benchmarks/api_load_test.md#cpu-limit-and-clock-speed)) |
| `RATE_LIMIT_TIERS` | 60, 600 and 6,000 a minute | Limits for free, pro and internal keys |
| `SERVING_VERSION_PINS` | Newest version | Model version to serve by default |
| `POSTGRES_APP_USER` | `mlops_app` | Database role of the API and the workers |
| `SECRETS_DIR` | `./secrets` | Folder with the secret files |
| `ALERT_RECEIVER`, `ALERT_WEBHOOK_URL_FILE` | `sink`, none | [Where alerts go](#alerts) |
| `GATEWAY_PORT` | 8000 | Published port |

Secrets reach the containers as files, never as environment variables:

- **API keys:** the file holds hashes only, one `<sha256>:<tier>[:<role>]` per line. The role is `inference` (the default) or `admin`; see [key roles](api/README.md#authentication-roles-and-tiers). Restart `ml-api` after changing it.
- **Database owner's password** (`postgres_password`): used only when the database volume is first created. To change it later, run `ALTER ROLE` in Postgres as well as editing the file.
- **App role's password** (`app_db_password`): applied on every `make prod-up`. To change it, edit the file, run `make prod-up`, then [restart the API replicas and the workers](#update-a-model-or-the-code) so they read the new one.
- **Redis password** (`redis_password`): Redis, the API and the workers read it when they start. To change it, edit the file in place and run `prod restart redis ml-api worker`. To run a command yourself, use `prod exec redis sh -c 'REDISCLI_AUTH=$(cat /run/secrets/redis_password) redis-cli ping'`.
- **Grafana admin password** (`grafana_admin_password`): used when monitoring is on.
- **Back up `secrets/` separately.** It isn't in git or in the database dump.

### Access control

- **Roles:** an `inference` key can classify, detect, search and batch. Only an `admin` key can use the catalog and the prediction log under `/api/v1/catalog/...`. Health and `/api/v1/models` need no key.
- **Uploads:** classify, detect, similar and batch check the key before they read the request body, so a caller without a valid key can't make the API read an upload.
- **Isolation between clients:** only the key that submitted a batch job can read it, and `idempotency_key` and `request_id` are private to each key. A replacement key counts as a new client. See [retries](api/README.md#retries) and [batch jobs](api/README.md#batch-jobs).

### Database roles

| Role | Used by | Can |
| --- | --- | --- |
| Owner (`POSTGRES_USER`) | Postgres itself, the `migrate` container, the catalog import in `make prod-transfer`, and the optional [`backup`](ops/backup.md) and [`retention`](ops/retention.md) services | Everything |
| App role (`POSTGRES_APP_USER`) | API and workers | Read the catalog tables it serves from, add datasets and predictions, and change a model's alias and status |

The app role can't create or alter tables, or delete rows. The exact list is `APP_ROLE_GRANTS` in [`models/db/roles.py`](../models/db/roles.py), and every `migrate` run resets the role to it, so grants made by hand don't last.

If the schema isn't at the version the code needs, the API refuses to start and says which version it found. `make prod-up` fixes that. If `make prod-up` itself fails with `service "migrate" didn't complete successfully`, read `prod logs migrate`.

## Update a model or the code

**One new model version:** this copies its bundle and its catalog rows from the local stack into production. `MODEL` and `VERSION` are the two folder names under `serving/models/`.

```bash
make prod-transfer MODEL=<name> VERSION=<version>
```

- **What it adds:** the model, with the datasets, files, training runs, jobs and evaluations behind it. Rows that production already has are reused, and predictions are neither copied nor changed.
- **Alias:** if the model is `production_ready` or `challenger` in the training database, that alias moves to it in production too. `production_ready` needs a passing evaluation. A similarity bundle brings in its embedder's rows but leaves the aliases alone.
- **Conflicts:** if production has different data for the same model or dataset version, the command names the difference and stops before it changes anything.
- **Order:** the bundle is copied before the rows, so an alias never points at a missing bundle. The rows go in as one transaction. If that last step fails, run the command again before you restart the API.

To only look at what would be copied, write the catalog rows to a file:

```bash
uv run python -m models.db.transfer export --bundle serving/models/<name>/<version> --output model.json
```

**Every bundle at once:** `make prod-bundles` replaces the whole volume with your local bundles. It doesn't touch the catalog.

**Restart to load the change:** bundles load at startup, and neither command restarts anything. `make prod-transfer` ends by printing the short way, which restarts all replicas together:

```bash
prod restart ml-api worker
```

To avoid an interruption, restart one replica at a time. Wait until `prod ps` shows the first as healthy before restarting the next.

```bash
docker restart ml-prod-ml-api-1
docker restart ml-prod-ml-api-2
prod restart worker
```

In a test under steady traffic, restarting the API replicas this way lost none of 760 requests.

A worker gets 150 seconds to finish its current job before it stops (`stop_grace_period`), so restarting it can take that long.

**New code:** run `make prod-up` again. It rebuilds the images and recreates the changed containers. Compose doesn't do rolling updates, so expect a short interruption. Database migrations run once, in the `migrate` container, before the new API and worker containers start.

**From a version without the app role:** create its password before running `make prod-up`. Without the file, `make prod-up` fails and leaves the running containers as they are.

```bash
make secrets
```

The existing data stays in place. `migrate` creates the role in the database you already have, and the API and the workers switch to it.

**From a version without a Redis password:** create it before running `make prod-up`. Redis keeps its data and starts asking for the password.

```bash
make secrets
```

**Upgrading from a version without key roles:** existing `<sha256>:<tier>` entries become `inference` keys. They keep working for classify, detect, similar and batch, but every `/api/v1/catalog/...` route, including reads that needed no key before, now answers them with 403. If you use a key for the catalog, add `:admin` to its line in `secrets/api_keys` before upgrading the code:

```diff
-<sha256>:internal
+<sha256>:internal:admin
```

Then run `make prod-up`. If you have already upgraded, change the line and run `prod restart ml-api`. The same applies to `API_KEYS` entries on a local stack; a plaintext `API_KEY` stays an admin key. Versions without key roles refuse to start with a three-part entry, so remove `:admin` again if you roll back to one.

**From a version that shared retries between clients:** a retry of a request made before the upgrade runs again, and batch jobs queued before it return 404. See [retries](api/README.md#retries).

**From a version without Alertmanager:** nothing to prepare. With monitoring on, `make prod-up` adds the two new containers, and alerts go to a log until you [choose a receiver](#alerts).

**Rollback:** pin the earlier version with `SERVING_VERSION_PINS`, or check out the earlier commit, and run `make prod-up`.

### Images

The host builds `ml-api`, `worker` and `gateway` itself. CI builds the same images on every pull request and [scans them](testing.md#image-scan) for vulnerabilities and secrets, but publishes none. To run them elsewhere, such as on [Kubernetes](#kubernetes), build them and push them to your own registry.

## Scaling the API

API replicas hold no user data, so any replica can answer any request. Shared state lives elsewhere:

| State | Where | If it is down |
| --- | --- | --- |
| Rate limits | Redis | Each process counts on its own |
| Result cache | Redis | Every request runs the model |
| Batch jobs, progress and results | Redis | Small batches still run inside the request; larger ones can't be queued |
| Model catalog, prediction history | Postgres | Models already looked up keep serving, but predictions aren't recorded |
| Models | Bundles volume, read-only | Already in memory |

To add replicas, set `ML_API_REPLICAS` in `.env` and run `make prod-up`. The gateway looks up the replicas again every 10 seconds, and Prometheus every 30.

### How many replicas

The [load test](../benchmarks/api_load_test.md) measured **one replica on one CPU core** of an i7-7500U laptop, with four users and a mix of classify, detect, similar and batch requests:

| Traffic | Requests per second | p95 |
| --- | ---: | ---: |
| Every image new | 9.65 | 850 ms |
| Repeated images, answered from the cache | 34.45 | 450 ms |

As a starting point, plan for 70% of the measured rate, so there is room for peaks:

> replicas = peak requests per second ÷ (9.65 × 0.7), rounded up

For 50 new images per second, that gives 8 replicas with one core each. This assumes that throughput grows in step with cores, which hasn't been tested. A replica at the production default of 0.75 CPU will do less than the measured rate, so run `make load-test` on the real hardware before relying on these numbers.

### Limits to raise as you grow

- **CPU cores:** give each replica its own core. More replicas than cores only adds waiting. If the measured rate is far below one core's worth, check for [CPU throttling](../benchmarks/api_load_test.md#cpu-limit-and-clock-speed).
- **Memory:** every replica loads its own copy of the models. The load test peaked at 1,200 MiB per container, and the similarity index is the largest part. The same is true of each extra Uvicorn worker (`UVICORN_WORKERS`), so replicas are simpler: they also fail independently.
- **Postgres connections:** each API or worker process can open up to 15 connections (`configs/database.yml`: pool of 5 plus 10 overflow), and Postgres accepts 100 by default. That is safe for **6 processes in total**. Beyond that, lower the pool, raise `max_connections`, or add PgBouncer.
- **Gateway limit:** 20 requests per second per client address. Raise it in `nginx.conf` if one client needs more.
- **Key limits:** a pro key's 600 requests a minute is about what one replica can handle for new images.

## Scaling the batch workers

Batches of up to 8 images run inside the request. Larger ones, up to 100 images, go to a queue in Redis, and each worker container processes one job at a time.

The API exports the number of waiting jobs as `batch_queue_depth`, read from Redis each time Prometheus scrapes it. Every replica reports the same queue, so use the `max` across replicas, not the sum. While Redis is unreachable the value is `NaN`, so the alert can't fire. The `BatchQueueBacklog` alert fires when more than 50 jobs wait for 10 minutes. To add workers, set `WORKER_REPLICAS` and run `make prod-up`.

- Add workers when the queue keeps growing, not after one spike.
- If a worker dies during a job, another one continues it 10 to 12 minutes later and skips the images that already have results. Until then, the job shows as `running`, and `batch_queue_depth` doesn't count it. `BATCH_VISIBILITY_TIMEOUT_SECONDS` sets the wait. Keep it longer than your longest job, or that job runs twice at once.
- Workers don't load the similarity index, so they need less memory than API replicas.
- Worker throughput hasn't been measured, so watch the queue instead of planning from a number.

## Beyond one host

`docker-compose.prod.yml` is for a single host. It has one gateway, one Redis and one Postgres, so losing the host stops the service. Its internal network has no route out, so it can't use a managed Redis or Postgres without changes. When you need more than one host, use the Helm chart.

## Kubernetes

The Helm chart in [`deploy/helm/ml-api/`](../deploy/helm/ml-api/) runs the API and the workers on Kubernetes 1.25 or later. [`values.yaml`](../deploy/helm/ml-api/values.yaml) describes every setting.

| Compose | Helm chart |
| --- | --- |
| `gateway`, TLS proxy | Service and Ingress. The Ingress leaves out `/api/v1/metrics` |
| `ml-api` replicas | Deployment, with readiness on `/health` and a TCP liveness check |
| `ML_API_REPLICAS` | HorizontalPodAutoscaler on CPU, 2 to 4 replicas |
| `worker` replicas | Deployment with a fixed number of replicas |
| `migrate` container | Job that runs before every install and upgrade |
| `redis`, `postgres` | External services, or optional single copies for a local cluster |
| Bundles volume | Read-only PersistentVolumeClaim, or an init container that downloads the bundles |
| `secrets/` files | Existing Kubernetes Secrets, mounted at the same `/run/secrets` paths |
| Settings in `.env` | ConfigMap filled from `config` |

Every container runs as a non-root user with a read-only root filesystem, no Linux capabilities and CPU and memory limits. The API and the workers connect as the [restricted database role](#database-roles).

### Try it on kind

You need Docker, [kind](https://kind.sigs.k8s.io/), `kubectl` and Helm, and serving bundles in `serving/models/`.

```bash
make k8s-local
```

This creates a kind cluster named `ml-api`, builds and loads the images, runs `make secrets` and copies those files into the cluster, copies the bundles onto a volume and installs the chart with [`values-kind.yaml`](../deploy/helm/ml-api/values-kind.yaml). While the cluster's catalog is empty, it restores `serving/catalog.dump`, or a dump of the running local Postgres when that file is missing. `K8S_CATALOG_DUMP=<file>` picks another dump, and `K8S_CLUSTER=<name>` another cluster name.

```bash
kubectl --context kind-ml-api -n ml-api port-forward svc/ml-api 8000:80
curl -s http://localhost:8000/api/v1/classify -H "X-API-Key: <inference key>" \
  -F file=@docs/api/sample.jpg -F model=efficientnet_b0_tiny_imagenet
```

Run `make k8s-local` again to update the code and bundles. `kind delete cluster --name ml-api` removes everything.

### Install on a cluster

**1. Push the images** to a registry your cluster can pull from:

```bash
REGISTRY=registry.example.com/ml TAG=$(git rev-parse --short HEAD)
docker build -f docker/ml-api/Dockerfile -t "$REGISTRY/ml-api:$TAG" .
docker build -f docker/worker/Dockerfile --build-arg ML_API_IMAGE="$REGISTRY/ml-api:$TAG" -t "$REGISTRY/worker:$TAG" .
docker push "$REGISTRY/ml-api:$TAG"
docker push "$REGISTRY/worker:$TAG"
```

**2. Create the Secret.** The chart creates no Secrets and its values hold no secret values. `make secrets` can generate the files:

```bash
kubectl create namespace ml-api
kubectl -n ml-api create secret generic ml-api-secrets \
  --from-file=secrets/api_keys --from-file=secrets/app_db_password \
  --from-file=secrets/postgres_password --from-file=secrets/redis_password
```

`postgres_password` must be the password of the database owner and `redis_password` the one Redis expects. To keep a file in a Secret of its own, set `secretName` and `key` under `secrets`.

**3. Prepare Postgres and Redis.** The database owner needs the right to create roles, because the migration Job creates `mlops_app`. Restore the catalog into the empty database with `pg_restore --no-owner --no-acl` before the first install.

**4. Provide the bundles**, laid out as `<name>/<version>/`:

- **Volume:** put them on a PersistentVolumeClaim that every API and worker pod can read, such as a `ReadOnlyMany` or `ReadWriteMany` claim, and set `bundles.volume.claimName`.
- **Object storage:** upload them, create a Secret `ml-api-bundles` whose key `rclone_conf` holds an [rclone config](ops/backup.md#off-site-copies), and set `bundles.source: objectStorage` and `bundles.objectStorage.remote: <remote>:<bucket>/<path>`. Each pod downloads its own copy when it starts.

**5. Write a values file and install:**

```yaml
image:
  registry: registry.example.com/ml
  tag: 0123abc
database:
  external:
    host: postgres.example.com
    params: sslmode=require
redis:
  external:
    url: rediss://redis.example.com:6380/0
bundles:
  volume:
    claimName: ml-serving-bundles
ingress:
  host: api.example.com
  className: nginx
  tlsSecretName: ml-api-tls
  annotations:
    nginx.ingress.kubernetes.io/proxy-body-size: 32m
    nginx.ingress.kubernetes.io/limit-rps: "20"
config:
  SERVING_FORMAT_OVERRIDES: yolov8n_detection=int8
```

```bash
helm upgrade --install ml-api deploy/helm/ml-api -n ml-api -f my-values.yaml --wait
```

The Ingress annotations depend on your controller. Allow uploads of 32 MB and limit each client address, as the gateway does. The autoscaler needs the metrics server.

### Operate the release

- **Migrations:** the Job `<release>-migrate` runs before each install and upgrade. If it fails, Helm stops and the running pods stay. Read its log with `kubectl -n ml-api logs job/ml-api-migrate`.
- **New bundles:** update the volume or the bucket, change `bundles.revision` and upgrade. To add catalog rows, run `python -m models.db.transfer import` as the database owner, for example in a one-off pod from the `ml-api` image with the owner credentials.
- **Changed secrets:** update the Secret, upgrade if the app role's password changed, then run `kubectl -n ml-api rollout restart deployment/ml-api-api deployment/ml-api-worker`.
- **Scaling:** set `api.autoscaling` and `worker.replicas`. Keep the [Postgres connection limit](#limits-to-raise-as-you-grow) in mind.
- **CPU limits:** Kubernetes enforces them the same way as Docker, by pausing the container. For whole, dedicated cores, use the static CPU manager policy with equal whole-number CPU requests and limits.
- **Monitoring:** the chart doesn't install Prometheus or Grafana. Scrape `/api/v1/metrics` on port 8000 of the API pods from inside the cluster, and reuse the rules in [`alerts.yml`](../monitoring/prometheus/alerts.yml).
- **Backups and retention:** use your database provider's backups. Run `python -m models.db prune-predictions --days N` as the database owner from a CronJob of your own.
- **In-cluster Postgres:** with `postgres.enabled`, the first install creates Postgres ahead of the migration Job. Run `helm upgrade` once afterwards so that `helm uninstall` removes it too. `make k8s-local` does this for you.

## Backups

| Data | Where | What to do |
| --- | --- | --- |
| Catalog and prediction history | `ml-prod_pgdata` volume | Dump it daily, and keep copies off the host |
| Queued jobs, cache, rate limits | `ml-prod_redisdata` volume | No backup needed; losing it loses unfinished jobs and recent batch results |
| Bundles | `ml-serving-bundles` volume | Rebuild them, or copy `serving/models/` |
| Secrets | `secrets/` | Keep a copy in a password manager |

For daily dumps, add the optional backup service to the stack:

```bash
COMPOSE_EXTRAS=backup make prod-up
make backup-verify STACK=prod
```

It keeps the last 7 dumps, and the second command checks that the newest one can be restored. The dumps are in a volume **on the same host**, so they aren't an off-site backup until you also turn on the upload to object storage. [Scheduled backups](ops/backup.md) covers the upload, the settings and how to restore.

To take a single dump without the service:

```bash
prod exec -T postgres sh -c 'pg_dump -Fc -U "$POSTGRES_USER" "$POSTGRES_DB"' > ~/ml-backups/"ml-prod-$(date +%F).dump"
```

**A restore replaces the data in the database.** Test one before you need it.

## Prediction history

Every request adds a row to the `predictions` table, which grows without limit. The optional retention service deletes predictions older than a number of days you choose, once a day. Set `PREDICTION_RETENTION_DAYS` in `.env`, then:

```bash
COMPOSE_EXTRAS=retention make prod-up
```

**Deleted predictions are gone**, except from dumps taken before. [Prediction retention](ops/retention.md) shows how to count the rows first, and covers the settings, dumps and disk space.

## Monitoring

Start the stack with `COMPOSE_PROFILES=monitoring`. Prometheus scrapes every API replica and evaluates the rules in [`alerts.yml`](../monitoring/prometheus/alerts.yml): instances down, Redis or Postgres unreachable, predictions not saved, error rate, latency, model fallbacks and queue backlog. The [monitoring guide](../monitoring/README.md#alerts) lists them all.

### Alerts

Prometheus passes its alerts to Alertmanager, which groups them and sends them to one receiver. `ALERT_RECEIVER` in `.env` chooses it:

| `ALERT_RECEIVER` | Alerts go to |
| --- | --- |
| `sink` (default) | The log of the `alert-sink` container: `prod logs alert-sink` |
| `slack` | A Slack channel, through an [incoming webhook](https://docs.slack.dev/messaging/sending-messages-using-incoming-webhooks/) |
| `webhook` | Any service that accepts [Alertmanager's JSON payload](https://prometheus.io/docs/alerting/latest/configuration/#webhook_config) |

With the sink, **nobody is notified**: someone has to read the log. To use Slack or a webhook:

1. Put the URL in a file. Anyone who has it can post to the channel, so treat it as a password. This reads it without leaving it in the shell history:

   ```bash
   read -rs URL
   printf '%s' "$URL" > secrets/alert_webhook_url
   chmod 644 secrets/alert_webhook_url
   ```

2. Set both options in `.env`:

   ```
   ALERT_RECEIVER=slack
   ALERT_WEBHOOK_URL_FILE=./secrets/alert_webhook_url
   ```

3. Apply them, and check the receiver in the first line of the log:

   ```bash
   COMPOSE_PROFILES=monitoring make prod-up
   prod logs alertmanager
   ```

4. Send a test alert. It arrives after about 30 seconds:

   ```bash
   prod exec alertmanager amtool alert add TestAlert --annotation='summary="Test alert"' --alertmanager.url=http://127.0.0.1:9093
   ```

If `ALERT_WEBHOOK_URL_FILE` is unset or the file is empty, alerts go to the sink, and the Alertmanager log says so. If it names a file that doesn't exist, Docker refuses to start Alertmanager. After changing the URL in the file, run `prod restart alertmanager`.

Alertmanager has no published port. It joins the `frontend` network as well as `backend`, because `backend` has no route out.

### Grafana

Grafana isn't published. To reach it, save this as `grafana-local.yml` on the host:

```yaml
services:
  grafana:
    ports: !override
      - "127.0.0.1:3000:3000"
```

Then add it to the command, and open an SSH tunnel from your machine:

```bash
prod -f grafana-local.yml --profile monitoring up -d grafana
```

```bash
ssh -L 3000:127.0.0.1:3000 <host>
```

## Experiment tracking

Training logs to local MLflow files by default. The optional [MLflow server](ops/mlflow.md) is a stack of its own, started with `make mlflow-up`, and jobs use it when `MLFLOW_TRACKING_URI` points at it. It has no login, so put HTTPS and a login in front of it before anyone else can reach it.

## Known limits

- The full production stack has been run with the real models, but not load-tested. The measured numbers come from one API replica.
- The Compose stack has no rolling update.
- On the Compose stack, Redis, Postgres and the gateway each run as a single copy.
- The Helm chart hasn't run on a real cluster. CI only lints and renders it.
- The chart covers the API and the workers. Monitoring, backups and retention on Kubernetes are left to the cluster.
