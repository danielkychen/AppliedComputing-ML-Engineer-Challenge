# Prediction retention

Every request adds a row to the `predictions` table, and nothing removes them. The optional `retention` service deletes the predictions older than a number of days you choose, once a day.

**Deleted predictions are gone.** Only a [database dump](../deployment.md#backups) taken before the run still holds them.

> **Think twice on the local stack.** It shares its database with the Part 1 training catalog, so the service deletes that prediction history too. This is why the number of days has no default.

## Turn it on

Run every command from the repository root.

**1. Count what would go.** This deletes nothing:

```bash
alias prod='docker compose -p ml-prod -f docker-compose.yml -f docker-compose.prod.yml'
prod run --rm --build migrate prune-predictions --days 90 --dry-run   # production
uv run python -m models.db prune-predictions --days 90 --dry-run      # local stack
```

**2. Set the number of days** in `.env`:

```
PREDICTION_RETENTION_DAYS=90
```

**3. Start the stack with the service:**

```bash
COMPOSE_EXTRAS=retention make prod-up   # production stack
COMPOSE_EXTRAS=retention make api-up    # local stack: read the warning above
```

It prunes as soon as the API is healthy, again every day, and each time the container starts. Pass the same `COMPOSE_EXTRAS` to `make prod-down` and `make api-down`, so they stop the service too. To combine it with other services, list them: `COMPOSE_EXTRAS=backup,retention`.

If you run `docker compose` yourself, add `compose/retention.yml`, and on production also `compose/retention.prod.yml`, which switches to the production password secret. `make` does this for you.

## Settings

| Setting | Default | Purpose |
| --- | --- | --- |
| `PREDICTION_RETENTION_DAYS` | None, required | Days of predictions to keep, 1 to 36500 |
| `PREDICTION_RETENTION_INTERVAL_SECONDS` | 86400 | Time between runs, at least 60 |
| `RETENTION_CPUS`, `RETENTION_MEMORY` | 0.25, 256M | Resource limits |

With a missing or invalid number of days, the service logs the reason, deletes nothing and doesn't start, so `make prod-up` reports an error.

## What a run does

- **What goes:** predictions made more than that many days (of 24 hours) before the run started. One made exactly at the cutoff stays. The model, datasets and evaluations are never touched.
- **In batches:** it deletes 5,000 rows at a time and commits each batch, so the API keeps writing meanwhile. If a run is interrupted, the next one deletes the rest.
- **As the database owner:** the [role that the API uses](../deployment.md#database-roles) can't delete rows.

To run it once yourself, use the command from step 1 without `--dry-run`.

## What to expect afterwards

- **Backups keep the rows for longer.** A dump taken before a run still holds the deleted predictions until that dump is deleted. If you must remove data by a deadline, count the age of your oldest dump as well, including off-site copies. Restoring an old dump brings its predictions back until the next run.
- **The disk doesn't get emptier.** Postgres reuses the freed space for new rows, so the table stops growing but its files don't shrink. `VACUUM FULL predictions` returns the space, but blocks all use of the table while it runs.
- **Old ids stop working.** `GET /api/v1/catalog/predictions/{id}` returns 404 for a deleted prediction.
- **Very late retries run again.** The API recognises a repeated `request_id` or `idempotency_key` by the stored prediction. After that is deleted, the same key runs the model again and stores a new row.
- **Nothing else depends on the rows.** No other table refers to them, and the drift, validation and A/B jobs read datasets, not this table.

## When a run fails

The error is logged, the container shows as `unhealthy` within a minute, and the next try comes one interval later. It is also `unhealthy` when no run has succeeded for one and a half intervals. Nothing sends a notification, so watch the container's health.

```bash
docker ps --filter name=retention
docker logs ml-prod-retention-1
```

To try again straight away, restart the container: `docker restart ml-prod-retention-1`.

A very large first run can take longer than the two minutes that the health check allows for it. `make prod-up` then reports the container as unhealthy, but the run carries on, and the container turns healthy when it finishes.
