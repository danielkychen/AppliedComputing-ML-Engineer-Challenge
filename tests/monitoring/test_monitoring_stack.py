"""Checks for the Prometheus, Alertmanager and Grafana files in ``monitoring/``.

CI also runs promtool on the Prometheus files, with the rule unit tests in
``alerts.test.yml``, and amtool on the Alertmanager config. These tests cover
what those cannot: the dashboard JSON parses, every query in the dashboard and
the alert rules uses a metric and label that ``api/middleware/monitoring.py``
defines, and ``start.sh`` picks the right receiver.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from prometheus_client.metrics import MetricWrapperBase

from api.middleware import monitoring
from api.routers import classification, detection, similarity

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MONITORING = _REPO_ROOT / "monitoring"
_PROMETHEUS_CONFIG = _MONITORING / "prometheus" / "prometheus.yml"
_ALERTS = _MONITORING / "prometheus" / "alerts.yml"
_ALERTMANAGER = _MONITORING / "alertmanager"
_WEBHOOK_URL_FILE = "/run/secrets/alert_webhook_url"
_DATASOURCES = _MONITORING / "grafana" / "provisioning" / "datasources"
_DASHBOARD_PROVIDERS = _MONITORING / "grafana" / "provisioning" / "dashboards"
_DASHBOARD = _MONITORING / "grafana" / "dashboards" / "ml-api.json"

# Labels Prometheus adds to every scraped series.
_TARGET_LABELS = frozenset({"job", "instance"})
# Series Prometheus itself generates for each scrape target.
_BUILTIN_SERIES = {"up": _TARGET_LABELS}
_PROMQL_KEYWORDS = frozenset({"and", "or", "unless", "bool", "offset"})

_IDENT = r"[a-zA-Z_:][a-zA-Z0-9_:]*"
_SELECTOR_RE = re.compile(rf"({_IDENT})\s*\{{([^}}]*)\}}")
_MATCHER_KEY_RE = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=~|!~|!=|=)")
_RANGE_RE = re.compile(r"\[[^\]]*\]")
_STRING_RE = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'')
_GROUPING_RE = re.compile(
    r"\b(?:by|without|on|ignoring|group_left|group_right)\s*\(([^)]*)\)"
)
_TOKEN_RE = re.compile(rf"({_IDENT})(\s*\()?")


def _defined_series() -> dict[str, frozenset[str]]:
    """Return each sample name the API exports, with its allowed labels.

    Returns:
        Map of sample name (``*_total``, ``*_bucket`` and so on) to the label
        names a query may match on, including Prometheus target labels.
    """
    series: dict[str, frozenset[str]] = {}
    for obj in vars(monitoring).values():
        if not isinstance(obj, MetricWrapperBase):
            continue
        family = obj.describe()[0]
        labels = frozenset(obj._labelnames) | _TARGET_LABELS
        if family.type == "counter":
            series[f"{family.name}_total"] = labels
        elif family.type == "histogram":
            series[f"{family.name}_bucket"] = labels | {"le"}
            series[f"{family.name}_count"] = labels
            series[f"{family.name}_sum"] = labels
        elif family.type == "gauge":
            series[family.name] = labels
        else:  # pragma: no cover - only reached if a new metric type is added
            raise AssertionError(f"unhandled metric type {family.type!r}")
    return series


def _parse_promql(expr: str) -> tuple[dict[str, set[str]], set[str]]:
    """Find the metric names, matcher labels and grouping labels in ``expr``.

    A small scanner, not a full PromQL parser: it is enough for the queries
    in ``monitoring/`` and fails loudly on anything it reads as a metric name.

    Args:
        expr: PromQL expression, possibly with Grafana ``$variables``.

    Returns:
        ``(metrics, grouping)``: each metric name mapped to the label names
        used in its selector, and the labels named in ``by``/``on`` clauses.
    """
    text = _RANGE_RE.sub("", expr)
    metrics: dict[str, set[str]] = {}

    def _record_selector(match: re.Match[str]) -> str:
        body = _STRING_RE.sub('""', match.group(2))
        keys = set(_MATCHER_KEY_RE.findall(body))
        metrics.setdefault(match.group(1), set()).update(keys)
        return match.group(1)

    text = _SELECTOR_RE.sub(_record_selector, text)
    text = _STRING_RE.sub("", text)
    grouping: set[str] = set()
    for clause in _GROUPING_RE.findall(text):
        grouping.update(label.strip() for label in clause.split(",") if label.strip())
    text = _GROUPING_RE.sub("", text)
    for name, call in _TOKEN_RE.findall(text):
        if call or name in _PROMQL_KEYWORDS:
            continue
        metrics.setdefault(name, set())
    return metrics, grouping


def _undefined_references(expr: str) -> list[str]:
    """List metrics and labels in ``expr`` that the API does not export.

    Args:
        expr: PromQL expression to check.

    Returns:
        Human-readable problems; empty when every reference is defined.
    """
    allowed = {**_defined_series(), **_BUILTIN_SERIES}
    metrics, grouping = _parse_promql(expr)
    problems: list[str] = []
    known_labels: set[str] = set()
    for name, labels in metrics.items():
        if name not in allowed:
            problems.append(f"unknown metric {name!r}")
            continue
        known_labels |= allowed[name]
        for label in sorted(labels - allowed[name]):
            problems.append(f"{name} has no label {label!r}")
    for label in sorted(grouping - known_labels):
        problems.append(f"grouping label {label!r} is not on any queried metric")
    return problems


def _load_yaml(path: Path) -> Any:
    """Parse one YAML file.

    Args:
        path: File to read.

    Returns:
        The parsed document.
    """
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _alert_rules() -> list[dict[str, Any]]:
    """Return every rule from ``alerts.yml``."""
    doc = _load_yaml(_ALERTS)
    return [rule for group in doc["groups"] for rule in group["rules"]]


def _dashboard() -> dict[str, Any]:
    """Return the parsed dashboard JSON."""
    return json.loads(_DASHBOARD.read_text(encoding="utf-8"))


def _walk_panels(panels: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Yield every panel, including panels nested in collapsed rows.

    Args:
        panels: Top-level ``panels`` list of a dashboard.

    Yields:
        Each panel dict.
    """
    for panel in panels:
        yield panel
        yield from _walk_panels(panel.get("panels", []))


def _dashboard_queries(dashboard: dict[str, Any]) -> list[tuple[str, str]]:
    """Return ``(where, expr)`` for every PromQL query in the dashboard.

    Args:
        dashboard: Parsed dashboard JSON.

    Returns:
        Panel target expressions and query-variable definitions.
    """
    queries: list[tuple[str, str]] = []
    for panel in _walk_panels(dashboard["panels"]):
        for target in panel.get("targets", []):
            queries.append((f"panel {panel['title']!r}", target["expr"]))
    for variable in dashboard.get("templating", {}).get("list", []):
        if variable.get("type") != "query":
            continue
        query = variable["query"]
        expr = query["query"] if isinstance(query, dict) else query
        inner = re.fullmatch(r"label_values\((.*),\s*\w+\)", expr.strip())
        selector = inner.group(1) if inner else expr
        queries.append((f"variable {variable['name']!r}", selector))
    return queries


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ('sum by (route) (rate(http_requests_total{status=~"5.."}[5m]))', []),
        (
            "histogram_quantile(0.95, sum by (le, model) "
            '(rate(inference_duration_seconds_bucket{model=~"$model"}[$__rate_interval])))',
            [],
        ),
        ('up{job="ml-api"} == 0', []),
        ("rate(http_request_total[5m])", ["unknown metric 'http_request_total'"]),
        (
            'rate(http_requests_total{status_code="500"}[5m])',
            ["http_requests_total has no label 'status_code'"],
        ),
        (
            "sum by (tier) (rate(cache_requests_total[5m]))",
            ["grouping label 'tier' is not on any queried metric"],
        ),
        ("max by (queue) (batch_queue_depth) > 50", []),
        ('absent(up{job="ml-api"} == 1)', []),
        ('count(up) < max_over_time(count(up{job="ml-api"})[1h:1m])', []),
        (
            "max_over_time(count(http_requests_totl)[1h:1m])",
            ["unknown metric 'http_requests_totl'"],
        ),
    ],
)
def test_reference_checker(expr: str, expected: list[str]) -> None:
    assert _undefined_references(expr) == expected


def test_prometheus_scrapes_ml_api_metrics_path() -> None:
    config = _load_yaml(_PROMETHEUS_CONFIG)
    jobs = {job["job_name"]: job for job in config["scrape_configs"]}
    assert "ml-api" in jobs
    assert jobs["ml-api"]["metrics_path"] == "/api/v1/metrics"
    names = [name for sd in jobs["ml-api"]["dns_sd_configs"] for name in sd["names"]]
    assert names == ["ml-api"]


def test_prometheus_rule_files_exist() -> None:
    config = _load_yaml(_PROMETHEUS_CONFIG)
    assert config["rule_files"], "prometheus.yml should load alerts.yml"
    for rule_file in config["rule_files"]:
        assert (_PROMETHEUS_CONFIG.parent / rule_file).is_file(), rule_file


def test_alert_rules_cover_required_signals() -> None:
    names = {rule["alert"] for rule in _alert_rules()}
    assert {
        "MLApiDown",
        "MLApiNoHealthyInstance",
        "MLApiInstanceLost",
        "MLApiHighErrorRate",
        "MLApiHighP95Latency",
        "ModelFallbacks",
        "ModelBreakerOpen",
        "BatchQueueBacklog",
        "RedisUnreachable",
        "PostgresUnreachable",
        "PredictionsNotSaved",
    } <= names


def test_alert_rules_have_severity_and_summary() -> None:
    rules = _alert_rules()
    assert len({rule["alert"] for rule in rules}) == len(rules), "duplicate alert"
    for rule in rules:
        assert rule["labels"]["severity"] in {"warning", "critical"}, rule["alert"]
        assert rule["annotations"]["summary"], rule["alert"]
        assert rule["annotations"]["description"], rule["alert"]


@pytest.mark.parametrize("rule", _alert_rules(), ids=lambda rule: rule["alert"])
def test_alert_rules_use_defined_metrics(rule: dict[str, Any]) -> None:
    assert _undefined_references(rule["expr"]) == []


def _duration_seconds(text: str) -> int:
    """Convert a one-unit Prometheus duration such as ``5m`` to seconds."""
    return int(text[:-1]) * {"s": 1, "m": 60, "h": 3600}[text[-1]]


def test_postgres_alert_outlasts_the_one_it_mutes() -> None:
    """PredictionsNotSaved starts later and its window has emptied sooner."""
    rules = {rule["alert"]: rule for rule in _alert_rules()}
    postgres, predictions = rules["PostgresUnreachable"], rules["PredictionsNotSaved"]
    window = re.search(r"\[(\w+)\]", predictions["expr"])
    assert window
    assert _duration_seconds(postgres["for"]) < _duration_seconds(predictions["for"])
    assert _duration_seconds(postgres["keep_firing_for"]) >= _duration_seconds(
        window.group(1)
    )


def _alertmanager_config() -> dict[str, Any]:
    """Return the parsed ``alertmanager.yml``."""
    return _load_yaml(_ALERTMANAGER / "alertmanager.yml")


def test_prometheus_sends_alerts_to_alertmanager() -> None:
    [alertmanager] = _load_yaml(_PROMETHEUS_CONFIG)["alerting"]["alertmanagers"]
    assert alertmanager["static_configs"] == [{"targets": ["alertmanager:9093"]}]


def test_alertmanager_receivers() -> None:
    """The sink is the default; the others read their URL from the secret."""
    config = _alertmanager_config()
    receivers = {receiver["name"]: receiver for receiver in config["receivers"]}
    assert config["route"]["receiver"] == "sink"
    assert set(receivers) == {"sink", "webhook", "slack"}
    assert receivers["sink"]["webhook_configs"] == [
        {"url": "http://alert-sink:8080/alerts"}
    ]
    assert receivers["webhook"]["webhook_configs"] == [{"url_file": _WEBHOOK_URL_FILE}]
    [slack] = receivers["slack"]["slack_configs"]
    assert slack["api_url_file"] == _WEBHOOK_URL_FILE
    assert slack["send_resolved"] is True


def test_inhibit_rules_name_existing_alerts() -> None:
    names = {rule["alert"] for rule in _alert_rules()}
    for rule in _alertmanager_config()["inhibit_rules"]:
        for matcher in rule["source_matchers"] + rule["target_matchers"]:
            label, value = re.split(r"\s*=~?\s*", matcher)
            assert label == "alertname"
            assert set(value.strip('"').split("|")) <= names, matcher


def _run_start_script(
    tmp_path: Path, *, receiver: str | None, webhook_url: str | None
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any] | None]:
    """Run ``start.sh`` with its container paths moved under ``tmp_path``.

    Args:
        tmp_path: Directory for the script, its input and its output.
        receiver: ``ALERT_RECEIVER``, or ``None`` to leave it unset.
        webhook_url: Content of the secret file, or ``None`` for no file.

    Returns:
        The finished process and the config it wrote, if any.
    """
    secret = tmp_path / "alert_webhook_url"
    output = tmp_path / "out.yml"
    script = (_ALERTMANAGER / "start.sh").read_text(encoding="utf-8")
    assert _WEBHOOK_URL_FILE in script
    script = script.replace(_WEBHOOK_URL_FILE, str(secret))
    script = script.replace("/tmp/alertmanager.yml", str(output))
    (tmp_path / "start.sh").write_text(script, encoding="utf-8")
    (tmp_path / "alertmanager.yml").write_bytes(
        (_ALERTMANAGER / "alertmanager.yml").read_bytes()
    )
    if webhook_url is not None:
        secret.write_text(webhook_url, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "ALERT_RECEIVER"}
    if receiver is not None:
        env["ALERT_RECEIVER"] = receiver
    result = subprocess.run(
        ["sh", str(tmp_path / "start.sh"), "echo", "started"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, _load_yaml(output) if output.exists() else None


@pytest.mark.parametrize(
    ("receiver", "webhook_url", "expected"),
    [
        (None, None, "sink"),
        ("", None, "sink"),
        ("sink", "https://example.com/hook-token", "sink"),
        ("slack", "https://example.com/hook-token\n", "slack"),
        ("webhook", "https://example.com/hook-token", "webhook"),
        ("slack", None, "sink"),
        ("slack", "", "sink"),
        ("webhook", " \n", "sink"),
    ],
)
def test_start_script_selects_the_receiver(
    tmp_path: Path, receiver: str | None, webhook_url: str | None, expected: str
) -> None:
    result, config = _run_start_script(
        tmp_path, receiver=receiver, webhook_url=webhook_url
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "started\n", "the script runs its arguments"

    # Only the route's receiver differs from the file in the repository.
    source = _alertmanager_config()
    source["route"]["receiver"] = expected
    assert config == source

    fell_back = expected != (receiver or "sink")
    assert ("missing, empty or unreadable" in result.stderr) is fell_back
    assert "hook-token" not in result.stderr


def test_start_script_rejects_an_unknown_receiver(tmp_path: Path) -> None:
    result, config = _run_start_script(tmp_path, receiver="email", webhook_url=None)
    assert result.returncode == 64
    assert "sink, slack or webhook" in result.stderr
    assert (result.stdout, config) == ("", None)


def test_dashboard_json_parses_with_unique_panel_ids() -> None:
    dashboard = _dashboard()
    assert dashboard["uid"] == "ml-api-overview"
    ids = [panel["id"] for panel in _walk_panels(dashboard["panels"])]
    assert len(ids) == len(set(ids)), "panel ids must be unique"
    assert _dashboard_queries(dashboard), "dashboard has no queries"


def test_dashboard_queries_use_defined_metrics() -> None:
    problems = [
        f"{where}: {problem}"
        for where, expr in _dashboard_queries(_dashboard())
        for problem in _undefined_references(expr)
    ]
    assert problems == []


def test_dashboard_covers_required_series() -> None:
    used: set[str] = set()
    for _where, expr in _dashboard_queries(_dashboard()):
        used.update(_parse_promql(expr)[0])
    assert {
        "http_requests_total",
        "http_request_duration_seconds_bucket",
        "inference_duration_seconds_bucket",
        "model_fallback_total",
        "cache_requests_total",
        "rate_limit_rejections_total",
        "batch_queue_depth",
        "model_version_unavailable",
        "model_breaker_open",
    } <= used


def test_breaker_alert_uses_the_per_worker_version_gauge() -> None:
    """Availability is decided per worker, never by merging format gauges."""
    [rule] = [rule for rule in _alert_rules() if rule["alert"] == "ModelBreakerOpen"]
    metrics = _parse_promql(rule["expr"])[0]
    assert set(metrics) == {"model_version_unavailable"}
    assert monitoring.MODEL_VERSION_UNAVAILABLE._multiprocess_mode == "livemax"


def test_grafana_provisioning_points_at_prometheus() -> None:
    datasources = [
        source
        for path in sorted(_DATASOURCES.glob("*.yml"))
        for source in _load_yaml(path)["datasources"]
    ]
    assert [source["type"] for source in datasources] == ["prometheus"]
    assert datasources[0]["url"] == "http://prometheus:9090"
    providers = [
        provider
        for path in sorted(_DASHBOARD_PROVIDERS.glob("*.yml"))
        for provider in _load_yaml(path)["providers"]
    ]
    assert [provider["type"] for provider in providers] == ["file"]

    dashboard = _dashboard()
    variables = {var["name"]: var for var in dashboard["templating"]["list"]}
    assert variables["datasource"]["query"] == datasources[0]["type"]
    for panel in _walk_panels(dashboard["panels"]):
        if panel["type"] == "row":
            continue
        assert panel["datasource"]["uid"] == "${datasource}", panel["title"]


def test_latency_queries_cover_every_inference_route() -> None:
    routers = (classification.router, detection.router, similarity.router)
    routes = {f"/api/v1{route.path}" for router in routers for route in router.routes}
    exprs = [rule["expr"] for rule in _alert_rules()]
    exprs += [expr for _, expr in _dashboard_queries(_dashboard())]
    patterns = [
        match.group(1)
        for expr in exprs
        if (match := re.search(r'route=~"([^"]+)"', expr))
    ]
    assert len(patterns) >= 2
    for pattern in patterns:
        assert {route for route in routes if re.fullmatch(pattern, route)} == routes
