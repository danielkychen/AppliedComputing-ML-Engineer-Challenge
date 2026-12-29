# Scheduled backups

An optional `backup` service dumps the catalog database (models, evaluations and prediction history) once a day and keeps the last 7 dumps. Another optional service copies them to object storage.

**The dumps live in a Docker volume on the same host as the database.** That covers a bad migration or a deleted table, but not a lost disk or host. For that you need copies elsewhere: turn on the [off-site upload](#off-site-copies), or copy the dumps yourself.

## Turn it on

Run every command from the repository root.

```bash
COMPOSE_EXTRAS=backup make api-up    # local stack
COMPOSE_EXTRAS=backup make prod-up   # production stack
```

Pass the same `COMPOSE_EXTRAS` to `make api-down` and `make prod-down`, so they stop the service too.

The first dump is written as soon as the API is healthy, and the next one when that dump is a day old. Restarting the container doesn't change the schedule. To change the defaults, set these in `.env`:

| Setting | Default | Purpose |
| --- | --- | --- |
| `BACKUP_KEEP` | 7 | Dumps to keep, at least 1 |
| `BACKUP_INTERVAL_SECONDS` | 86400 | Time between dumps, at least 60 |
| `BACKUP_CPUS`, `BACKUP_MEMORY` | 0.5, 256M | Resource limits |

The service won't start with an invalid value. The disk needs room for one dump more than `BACKUP_KEEP`.

If you run `docker compose` yourself, add `compose/backup.yml`, and on production also `compose/backup.prod.yml`, which switches to the production password secret. `make` does this for you.

## Dump and check on demand

The service must be running. Both commands use the local stack unless you add `STACK=prod`:

```bash
make backup-now                  # local stack
make backup-now STACK=prod       # production stack
make backup-verify STACK=prod
```

- **`make backup-now`** writes a dump straight away. It counts as the newest dump, so the next scheduled one comes a full interval later.
- **`make backup-verify`** restores the newest dump into a scratch database called `backup_verify`, checks that every catalog table is there, and drops the scratch database even if the check fails. It never writes to the live database, but it runs on the same server and needs disk space for a second copy of the data. Don't use the name `backup_verify` for a database of your own.

Run `make backup-verify` regularly: a dump that has never been restored may not work.

## When a dump fails

Every dump is written under a temporary name, read back, and checked for the catalog tables before it counts. Old dumps are deleted only after that, so a failed dump never costs you a good one.

A failure is logged, and the next try comes one interval later. Once the newest dump is one and a half intervals old, the container shows as `unhealthy`. Nothing sends a notification, so watch the container's health.

```bash
docker ps --filter name=backup
docker logs ml-prod-backup-1
```

## Off-site copies

The `backup-upload` service uses [rclone](https://rclone.org/s3/) to copy new dumps to S3-compatible storage every hour. It is off unless you name it, can only read the dumps, and has no access to the database.

**1. Create `secrets/rclone_conf`**, an rclone config file. Use a key that can only reach this bucket:

```ini
[offsite]
type = s3
provider = AWS
region = eu-west-1
access_key_id = ...
secret_access_key = ...
no_check_bucket = true
```

The container runs as another user, so the file must be readable by everyone, like the [other secrets](../deployment.md#deploy): `chmod 644 secrets/rclone_conf`.

**2. Set the destination** in `.env`, as `<remote>:<bucket>/<path>`:

```
BACKUP_UPLOAD_DEST=offsite:my-bucket/ml-backups
```

**3. Start both services:**

```bash
COMPOSE_EXTRAS=backup,backup-upload make prod-up
```

- **Nothing is deleted from the bucket.** Set a lifecycle rule there to expire old dumps.
- **Dumps contain the prediction history**, so keep the bucket private and encrypted.
- **Health:** the container is `unhealthy` until an upload succeeds, and again if none succeeds for one and a half intervals. `make prod-up` waits for it, so a wrong key or bucket shows up there.
- `BACKUP_UPLOAD_INTERVAL_SECONDS` (3600), `BACKUP_UPLOAD_CPUS` (0.25) and `BACKUP_UPLOAD_MEMORY` (128M) change the defaults.

## Restore

**A restore replaces all the data in the database.** Everything recorded since the dump is lost, including predictions, so take a fresh dump first if the database still works (`make backup-now STACK=prod`).

These steps are for production. For the local stack, use `docker compose -f docker-compose.yml -f compose/backup.yml` as the alias. Its database also holds your Part 1 training catalog.

```bash
alias prod='docker compose -p ml-prod -f docker-compose.yml -f docker-compose.prod.yml -f compose/backup.yml -f compose/backup.prod.yml'
```

**1. Copy the dump out of the volume.** List the dumps, then copy the one you want:

```bash
prod exec backup ls -l /var/lib/postgresql/data
mkdir -p -m 700 ~/ml-backups
prod cp backup:/var/lib/postgresql/data/catalog-<time>.dump ~/ml-backups/restore.dump
```

That path is where the volume is mounted in the `backup` container. It holds only dumps, not the live database.

**2. Stop everything that uses the database:**

```bash
prod stop gateway ml-api worker backup
```

**3. Replace the database.** This deletes the current data:

```bash
prod exec -T postgres sh -c 'dropdb --force -U "$POSTGRES_USER" "$POSTGRES_DB" && createdb -U "$POSTGRES_USER" "$POSTGRES_DB"'
prod exec -T postgres sh -c 'pg_restore --no-owner --no-acl --exit-on-error -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < ~/ml-backups/restore.dump
```

**4. Start the stack again:**

```bash
COMPOSE_EXTRAS=backup make prod-up
```

The restore skips the app role's permissions (`--no-acl`). `make prod-up` runs `migrate`, which creates that role if needed and sets its permissions again.

On a new host, start only Postgres (`prod up -d --wait postgres`), then follow steps 3 and 4 with a dump from your off-site copy.

## Removing it

`docker compose down -v` deletes the `backups` volume along with the database. `make prod-down` keeps both.
