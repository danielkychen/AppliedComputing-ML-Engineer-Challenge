# Monitoring

Prometheus scrape config, alert rules, Alertmanager config and Grafana provisioning for the ML API. The `prometheus`, `alertmanager`, `alert-sink` and `grafana` services in `docker-compose.yml` run them behind the `monitoring` profile: `docker compose --profile monitoring up -d --wait`. Grafana listens on `127.0.0.1:${GRAFANA_PORT:-3000}` with read-only anonymous access; the others are reachable only inside the stack.

## Files

| Path | What it is | Mount point |
| --- | --- | --- |
| `prometheus/prometheus.yml` | Scrapes `ml-api:8000/api/v1/metrics` and Prometheus itself; loads `alerts.yml`; sends alerts to `alertmanager:9093` | `/etc/prometheus` (the whole directory) |
| `prometheus/alerts.yml` | Alert rules, listed below | loaded by `prometheus.yml` |
| `alertmanager/alertmanager.yml` | Receivers, grouping and which alerts mute others | `/etc/alertmanager` (the whole directory) |
| `alertmanager/start.sh` | Selects the receiver from `ALERT_RECEIVER`, then starts Alertmanager | `/etc/alertmanager` |
| `alert-sink/nginx.conf` | An Nginx server that logs each notification | `/etc/nginx/nginx.conf` |
| `grafana/provisioning/datasources/prometheus.yml` | Prometheus datasource at `http://prometheus:9090`, uid `prometheus` | `/etc/grafana/provisioning/datasources` |
| `grafana/provisioning/dashboards/dashboards.yml` | File provider that loads dashboards into the "ML API" folder | `/etc/grafana/provisioning/dashboards` |
| `grafana/dashboards/ml-api.json` | The "ML API overview" dashboard | `/var/lib/grafana/dashboards` |

The `ml-api` job finds its targets by DNS, so each replica in the production file is scraped as its own instance. Queries sum across instances. A stopped container leaves DNS and its `up` series goes stale rather than reading 0, so `MLApiDown` alone misses it; `MLApiNoHealthyInstance` and `MLApiInstanceLost` cover that case.

Metric names come from `api/middleware/monitoring.py`. `tests/monitoring/test_monitoring_stack.py` fails if a dashboard query or alert uses a metric or label that module does not define. CI also runs `promtool` on the config and the rules, including the unit tests in `tests/monitoring/alerts.test.yml`, and `amtool check-config` for every receiver. It then starts Alertmanager and the sink and checks that an alert arrives.

## Alerts

| Alert | Fires when | Severity |
| --- | --- | --- |
| `MLApiDown` | An `ml-api` target fails scrapes for 1 minute | critical |
| `MLApiNoHealthyInstance` | No `ml-api` target answers scrapes for 1 minute, including when every replica has left DNS | critical |
| `MLApiInstanceLost` | Fewer `ml-api` targets than at any point in the last hour, for 5 minutes (also fires after an intended scale-down) | warning |
| `MLApiHighErrorRate` | More than 5% of requests return 5xx for 5 minutes, with at least 0.1 req/s of traffic | critical |
| `MLApiHighP95Latency` | p95 latency on `/api/v1/classify` or `/api/v1/detect` is above 1s for 10 minutes | warning |
| `ModelHighP95InferenceLatency` | p95 model run time for a model, version and format is above 500ms for 10 minutes | warning |
| `ModelFallbacks` | Any format fallback in the last 10 minutes | warning |
| `ModelBreakerOpen` | An API worker has no format of a model version that can serve (circuit breakers open), for 1 minute | critical |
| `BatchQueueBacklog` | A batch queue stays above 50 jobs for 10 minutes | warning |
| `RedisUnreachable` | At least one `ml-api` instance can't reach Redis for 1 minute | critical |
| `PostgresUnreachable` | At least one `ml-api` instance can't reach Postgres for 1 minute; clears 5 minutes after it is back | critical |
| `PredictionsNotSaved` | A model's predictions couldn't be written to the database in the last 5 minutes, for 2 minutes | warning |

`ModelBreakerOpen` reads the `model_version_unavailable` gauge: 1 in a worker when every format that model version can use has an open circuit breaker or failed to load there. Breakers are per worker, so each worker decides availability itself and the multiprocess merge (`livemax`) keeps the max; merging per-format gauges first could show a version as down when each worker still has a format that serves. A worker refreshes the gauge on each request to the version and on each health check. `model_breaker_open` (per version and format, 1 while open or half-open) stays on the dashboard to show which format tripped. A Postgres outage no longer returns 503: inference keeps serving and only skips the prediction log, counted by `prediction_log_failures_total`.

`RedisUnreachable` and `PostgresUnreachable` read the `dependency_up` gauge (1 or 0, labels `redis` and `database`). On each scrape, the API runs the same two checks as `/health` and waits at most a second for them. Each alert counts the instances that report 0, so an outage raises one alert however many replicas see it. With `DATABASE_ENABLED=false` the `database` series doesn't exist and its alert can't fire. Redis can't be switched off: an API without one reports it as unreachable.

`PredictionsNotSaved` covers the API only. The batch workers have no metrics endpoint, so their failed writes appear only in their logs.

The thresholds suit a two-core laptop. Revisit them with your own [load-test](../benchmarks/api_load_test.md) numbers.

## Notifications

Alertmanager sends one notification per alert name, 30 seconds after the first alert, and repeats it every 4 hours while it lasts. A second notification says when it is resolved. Two alerts mute others, so that one outage sends one notification:

| While this fires | These are muted |
| --- | --- |
| `MLApiNoHealthyInstance` | `MLApiDown`, `MLApiInstanceLost` |
| `PostgresUnreachable` | `PredictionsNotSaved` |

The local stack sends everything to `alert-sink`, which writes one JSON object per notification to its log:

```bash
docker compose logs -f alert-sink
```

To see one, stop a dependency with `docker compose stop redis` and wait about two minutes. Production can send alerts to Slack or another webhook instead: see [Alerts](../docs/deployment.md#alerts) in the deployment guide.

## Dashboard

"ML API overview" (uid `ml-api-overview`) has a `model` filter and these rows:

- **Overview:** request rate, 5xx ratio, p95 latency on the inference routes, cache hit rate.
- **Traffic:** requests by route and by status.
- **Latency:** HTTP p50, p95 and p99 by route; inference p50 and p95 and inference rate by model, version and format.
- **Errors and fallbacks:** 4xx and 5xx by route, format fallbacks, unavailable versions and open circuit breakers.
- **Cache, rate limits and queue:** cache hits and misses by cache (`result` or `models`), rate-limit rejections by tier, batch queue depth.

The cache panels count only lookups that Redis answered, so they stay flat while Redis is down.
