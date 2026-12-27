"""End-to-end Part 1 pipeline for one shipped model.

``make part1 MODEL=…`` takes a clean catalog through dataset seed, train,
optimize, validate and drift, then trains an alternative recipe as
``challenger`` and runs A/B plus regression. Each later job receives the
MLflow URI from the matching train step via ``--model-uri`` so a re-run
does not depend on YAML version pins such as ``mlflow_model_version: "1"``.
Job summaries stay under gitignored ``models/artifacts/`` so a rerun does
not dirty the tree.

``make part1-report MODEL=…`` copies the small validate / A/B / drift /
regression summaries into ``reports/part1/<model>/``. Smoke summaries go to
``reports/part1/smoke/<model>/``, so they never replace the committed ones.

``--smoke`` (``make part1 SMOKE=1``) swaps every job YAML for its
``*_smoke.yml`` sibling so ``make demo`` can finish on a laptop CPU.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from models.mlflow_tracking.lineage import STAGE_TRAIN
from models.optimization.report import (
    collect_report_environment,
    environment_header_lines,
)
from models.provenance import (
    Provenance,
    format_duration,
    load_provenance,
    short_sha,
)

SUPPORTED_MODELS = (
    "efficientnet_b0_tiny_imagenet",
    "resnet50_cifar100",
    "yolov8n",
)

PRODUCTION_URI_PLACEHOLDER = "<production_model_uri>"
CHALLENGER_URI_PLACEHOLDER = "<challenger_model_uri>"
CHALLENGER_ID_PLACEHOLDER = "<challenger_model_id>"

_MODEL_URI_RE = re.compile(r"model_uri=(models:/\S+)")
_MODEL_ID_RE = re.compile(
    r"model_id=([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)

# A/B, drift and regression exit 1 when the comparison or gate fails.
# The same CLIs also exit 1 for dirty trees, config errors, and crashes, so
# exit 1 counts as a recorded result only when the job printed its completion
# line and wrote a fresh report.
_CHECK_EXIT_CODES = frozenset({0, 1})
_CHECK_COMPLETE_MARKERS = {
    "drift": "Drift check complete.",
    "ab-test": "A/B test complete.",
    "regression": "Regression check complete.",
}
_CHECK_REPORT_NAMES = {
    "drift": "drift_report.json",
    "ab-test": "ab_test_report.json",
    "regression": "regression_report.json",
}

# Report file → payload key that holds its outcome.
_REPORT_OUTCOME_KEYS = {
    "validate": "validation_passed",
    "ab_test": "challenger_wins",
    "drift": "drift_detected",
    "regression": "regression_passed",
}
_MODEL_URI_KEYS = (
    "model_uri",
    "baseline_model_uri",
    "candidate_model_uri",
    "prediction_model_uri",
)

Runner = Callable[[Sequence[str], Path], "CommandResult"]


@dataclass(frozen=True)
class ModelSpec:
    """Shipped configs and catalog identity for one Part 1 model."""

    model: str
    catalog_name: str
    train_config: str
    optimize_config: str
    validate_config: str
    drift_config: str
    ab_config: str
    regression_config: str
    classify: bool


@dataclass(frozen=True)
class CommandResult:
    """Captured subprocess outcome."""

    returncode: int
    output: str


@dataclass(frozen=True)
class PipelineStep:
    """One command in the Part 1 chain."""

    name: str
    argv: tuple[str, ...]
    allow_exit_codes: frozenset[int] = frozenset({0})


_SPECS: dict[str, ModelSpec] = {
    "efficientnet_b0_tiny_imagenet": ModelSpec(
        model="efficientnet_b0_tiny_imagenet",
        catalog_name="efficientnet_b0_tiny_imagenet",
        train_config="configs/train/efficientnet_b0_tiny_imagenet.yml",
        optimize_config="configs/optimize/efficientnet_b0_tiny_imagenet.yml",
        validate_config="configs/validate/efficientnet_b0_tiny_imagenet.yml",
        drift_config="configs/drift/efficientnet_b0_tiny_imagenet.yml",
        ab_config="configs/ab_test/efficientnet_b0_tiny_imagenet.yml",
        regression_config="configs/regression/efficientnet_b0_tiny_imagenet.yml",
        classify=True,
    ),
    "resnet50_cifar100": ModelSpec(
        model="resnet50_cifar100",
        catalog_name="resnet50_cifar100_head_only",
        train_config="configs/train/resnet50_cifar100.yml",
        optimize_config="configs/optimize/resnet50_cifar100.yml",
        validate_config="configs/validate/resnet50_cifar100.yml",
        drift_config="configs/drift/resnet50_cifar100.yml",
        ab_config="configs/ab_test/resnet50_cifar100.yml",
        regression_config="configs/regression/resnet50_cifar100.yml",
        classify=True,
    ),
    "yolov8n": ModelSpec(
        model="yolov8n",
        catalog_name="yolov8n_detection",
        train_config="configs/train/yolov8n_coco_sample.yml",
        optimize_config="configs/optimize/yolov8n.yml",
        validate_config="configs/validate/yolov8n.yml",
        drift_config="configs/drift/yolov8n.yml",
        ab_config="configs/ab_test/yolov8n.yml",
        regression_config="configs/regression/yolov8n.yml",
        classify=False,
    ),
}


def repo_root() -> Path:
    """Return the repository root (parent of ``models/``)."""
    return Path(__file__).resolve().parent.parent


def smoke_config_path(path: str) -> str:
    """Return the ``*_smoke.yml`` sibling of a shipped job config.

    Args:
        path: Production config path such as ``configs/train/yolov8n.yml``.

    Returns:
        Path with ``_smoke`` inserted before the suffix.
    """
    parsed = Path(path)
    return str(parsed.with_name(f"{parsed.stem}_smoke{parsed.suffix}"))


def spec_for(model: str, *, smoke: bool = False) -> ModelSpec:
    """Return the shipped spec for ``model``.

    Args:
        model: One of ``SUPPORTED_MODELS``.
        smoke: When True, point every job at the matching ``*_smoke.yml``.

    Returns:
        Matching ``ModelSpec``.

    Raises:
        ValueError: Unknown model name.
    """
    try:
        spec = _SPECS[model]
    except KeyError as exc:
        known = ", ".join(SUPPORTED_MODELS)
        raise ValueError(f"Unknown MODEL {model!r}. Expected one of: {known}") from exc
    if not smoke:
        return spec
    return ModelSpec(
        model=spec.model,
        catalog_name=spec.catalog_name,
        train_config=smoke_config_path(spec.train_config),
        optimize_config=smoke_config_path(spec.optimize_config),
        validate_config=smoke_config_path(spec.validate_config),
        drift_config=smoke_config_path(spec.drift_config),
        ab_config=smoke_config_path(spec.ab_config),
        regression_config=smoke_config_path(spec.regression_config),
        classify=spec.classify,
    )


def spec_uses_smoke_configs(spec: ModelSpec) -> bool:
    """Return True when ``spec`` points at ``*_smoke.yml`` job configs."""
    return Path(spec.train_config).name.endswith("_smoke.yml")


def generated_dir(
    model: str,
    *,
    root: Path | None = None,
    smoke: bool = False,
) -> Path:
    """Directory for generated challenger configs and checkpoints.

    Smoke and production runs keep separate trees so a cheap demo cannot
    overwrite a full Part 1 challenger checkpoint or YAML.

    Args:
        model: One of ``SUPPORTED_MODELS``.
        root: Repo root.
        smoke: When True, use the ``<model>_smoke`` artifact directory.

    Returns:
        ``models/artifacts/part1/<model>`` or ``…/<model>_smoke``.
    """
    base = root if root is not None else repo_root()
    dirname = f"{model}_smoke" if smoke else model
    return base / "models" / "artifacts" / "part1" / dirname


def part1_report_make_command(model: str, *, smoke: bool = False) -> str:
    """Return the ``make part1-report`` command that matches ``smoke``."""
    command = f"make part1-report MODEL={model}"
    if smoke:
        return f"{command} SMOKE=1"
    return command


def required_config_paths(spec: ModelSpec, *, root: Path | None = None) -> list[Path]:
    """Return the shipped YAML paths ``spec`` needs for a full run."""
    base = root if root is not None else repo_root()
    relatives = (
        spec.train_config,
        spec.optimize_config,
        spec.validate_config,
        spec.drift_config,
        spec.ab_config,
        spec.regression_config,
    )
    return [base / relative for relative in relatives]


def missing_configs(spec: ModelSpec, *, root: Path | None = None) -> list[Path]:
    """Return required configs that are not on disk."""
    return [
        path for path in required_config_paths(spec, root=root) if not path.is_file()
    ]


def _python() -> str:
    """Interpreter used for ``python -m models.*`` steps."""
    return sys.executable


def _job_argv(
    module: str,
    config: str,
    *,
    model_uri: str | None = None,
    allow_dirty: bool = False,
) -> tuple[str, ...]:
    """Build a models CLI argv list."""
    argv = [_python(), "-m", module, "--config", config]
    if model_uri is not None:
        argv.extend(["--model-uri", model_uri])
    if allow_dirty:
        argv.append("--allow-dirty")
    return tuple(argv)


def format_command(argv: Sequence[str]) -> str:
    """Render argv as a shell-quoted command string."""
    return " ".join(shlex.quote(part) for part in argv)


def build_command_chain(
    spec: ModelSpec,
    *,
    production_uri: str = PRODUCTION_URI_PLACEHOLDER,
    challenger_uri: str = CHALLENGER_URI_PLACEHOLDER,
    challenger_id: str = CHALLENGER_ID_PLACEHOLDER,
    challenger_train_config: str | None = None,
    challenger_optimize_config: str | None = None,
    allow_dirty: bool = False,
    root: Path | None = None,
) -> list[PipelineStep]:
    """Return the ordered Part 1 command chain.

    Placeholders stand in for URIs that a live run fills after each train.

    Args:
        spec: Model to run.
        production_uri: URI passed to production optimize and validate.
        challenger_uri: URI passed to challenger optimize.
        challenger_id: Catalog id promoted to the ``challenger`` alias.
        challenger_train_config: Generated train YAML path.
        challenger_optimize_config: Generated optimize YAML path.
        allow_dirty: Forward ``--allow-dirty`` to later jobs.
        root: Repo root used to resolve generated config paths.

    Returns:
        Ordered pipeline steps, including catalog setup.
    """
    base = root if root is not None else repo_root()
    gen = generated_dir(spec.model, root=base, smoke=spec_uses_smoke_configs(spec))
    train_cfg = challenger_train_config or str(gen / "configs" / "challenger_train.yml")
    opt_cfg = challenger_optimize_config or str(
        gen / "configs" / "challenger_optimize.yml"
    )
    dirty = allow_dirty
    return [
        PipelineStep(
            "db-up",
            ("docker", "compose", "up", "-d", "--wait", "postgres"),
        ),
        PipelineStep("db-init", (_python(), "-m", "models.db")),
        PipelineStep(
            "dataset-seed",
            (_python(), "-m", "models.dataset_cli", "seed"),
        ),
        PipelineStep(
            "train-production",
            _job_argv("models.train", spec.train_config, allow_dirty=dirty),
        ),
        PipelineStep(
            "optimize-production",
            _job_argv(
                "models.optimize",
                spec.optimize_config,
                model_uri=production_uri,
                allow_dirty=dirty,
            ),
        ),
        PipelineStep(
            "validate-production",
            _job_argv(
                "models.validate",
                spec.validate_config,
                model_uri=production_uri,
                allow_dirty=dirty,
            ),
        ),
        PipelineStep(
            "drift",
            _job_argv("models.drift", spec.drift_config, allow_dirty=dirty),
            allow_exit_codes=_CHECK_EXIT_CODES,
        ),
        PipelineStep(
            "train-challenger",
            _job_argv("models.train", train_cfg, allow_dirty=dirty),
        ),
        PipelineStep(
            "optimize-challenger",
            _job_argv(
                "models.optimize",
                opt_cfg,
                model_uri=challenger_uri,
                allow_dirty=dirty,
            ),
        ),
        PipelineStep(
            "promote-challenger",
            (
                _python(),
                "-m",
                "models.model_cli",
                "promote",
                "--id",
                challenger_id,
                "--alias",
                "challenger",
            ),
        ),
        PipelineStep(
            "ab-test",
            _job_argv("models.ab_test", spec.ab_config, allow_dirty=dirty),
            allow_exit_codes=_CHECK_EXIT_CODES,
        ),
        PipelineStep(
            "regression",
            _job_argv("models.regression", spec.regression_config, allow_dirty=dirty),
            allow_exit_codes=_CHECK_EXIT_CODES,
        ),
    ]


def parse_train_identity(output: str) -> tuple[str, str | None]:
    """Extract the MLflow model URI and optional catalog id from train logs.

    Args:
        output: Combined stdout/stderr from ``models.train``.

    Returns:
        ``(model_uri, model_id)``. ``model_id`` is ``None`` when the catalog
        line is absent.

    Raises:
        ValueError: No ``model_uri=models:/…`` line was printed.
    """
    uri_match = _MODEL_URI_RE.search(output)
    if uri_match is None:
        raise ValueError("Train output did not include model_uri=models:/…")
    id_match = _MODEL_ID_RE.search(output)
    model_id = id_match.group(1) if id_match else None
    return uri_match.group(1).rstrip(".,;"), model_id


def write_challenger_train_config(
    spec: ModelSpec,
    dest: Path,
    *,
    root: Path | None = None,
) -> Path:
    """Write a challenger train YAML derived from the production recipe.

    Classifiers keep the same data pins and flip the freeze policy:
    head-only production unfreezes the last 2 feature blocks, and partly
    unfrozen production becomes head-only. YOLO keeps the architecture and
    bumps the seed so the second catalog row is a distinct run. Both write
    a separate ``output_dir`` so production checkpoints are not overwritten.

    Args:
        spec: Production model spec.
        dest: Destination YAML path.
        root: Repo root that holds the production train config.

    Returns:
        ``dest``.
    """
    base = root if root is not None else repo_root()
    source = base / spec.train_config
    payload = yaml.safe_load(source.read_text()) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Train config root must be a mapping: {source}")
    experiment = dict(payload.get("experiment") or {})
    experiment["output_dir"] = str(
        generated_dir(spec.model, root=base, smoke=spec_uses_smoke_configs(spec))
        / "challenger"
    )
    if spec.classify:
        model = dict(payload.get("model") or {})
        freeze = dict(model.get("freeze") or {})
        if freeze.get("except_last_n") is not None:
            freeze["backbone"] = True
            freeze["except_last_n"] = None
        else:
            freeze["backbone"] = False
            freeze["except_last_n"] = 2
        freeze.setdefault("unfreeze_modules", [])
        model["freeze"] = freeze
        payload["model"] = model
    else:
        seed = int(experiment.get("seed") or 42)
        experiment["seed"] = seed + 1
    payload["experiment"] = experiment
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(payload, sort_keys=False))
    return dest


def write_challenger_optimize_config(
    spec: ModelSpec,
    dest: Path,
    *,
    root: Path | None = None,
) -> Path:
    """Write a challenger optimize YAML with a distinct ``output_dir``.

    Args:
        spec: Production model spec.
        dest: Destination YAML path.
        root: Repo root that holds the production optimize config.

    Returns:
        ``dest``.
    """
    base = root if root is not None else repo_root()
    source = base / spec.optimize_config
    payload = yaml.safe_load(source.read_text()) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Optimize config root must be a mapping: {source}")
    experiment = dict(payload.get("experiment") or {})
    experiment["output_dir"] = str(
        generated_dir(spec.model, root=base, smoke=spec_uses_smoke_configs(spec))
        / "challenger"
    )
    payload["experiment"] = experiment
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(payload, sort_keys=False))
    return dest


def _job_output_dir(config_path: Path) -> Path:
    """Read ``experiment.output_dir`` from a job YAML."""
    payload = yaml.safe_load(config_path.read_text()) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")
    experiment = payload.get("experiment") or {}
    output_dir = experiment.get("output_dir")
    if not output_dir:
        raise ValueError(f"{config_path} is missing experiment.output_dir")
    return Path(str(output_dir))


def _argv_config_path(argv: Sequence[str], *, root: Path) -> Path | None:
    """Return the ``--config`` path from a job argv, resolved against ``root``."""
    try:
        index = list(argv).index("--config")
    except ValueError:
        return None
    if index + 1 >= len(argv):
        return None
    path = Path(argv[index + 1])
    return path if path.is_absolute() else root / path


def check_report_path(step: PipelineStep, *, root: Path) -> Path | None:
    """Return the JSON report a drift / A/B / regression step must write."""
    filename = _CHECK_REPORT_NAMES.get(step.name)
    if filename is None:
        return None
    config_path = _argv_config_path(step.argv, root=root)
    if config_path is None or not config_path.is_file():
        return None
    output_dir = _job_output_dir(config_path)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    return output_dir / filename


def clear_check_report(step: PipelineStep, *, root: Path) -> None:
    """Remove a previous check report so a crash cannot reuse stale JSON."""
    path = check_report_path(step, root=root)
    if path is not None and path.is_file():
        path.unlink()


def check_recorded_result(
    step: PipelineStep, result: CommandResult, *, root: Path
) -> bool:
    """Return True when exit 1 is a completed comparison, not a crash.

    Args:
        step: Pipeline step that just ran.
        result: Captured exit code and output.
        root: Repo root used to resolve the job report path.

    Returns:
        ``True`` only when the CLI printed its completion line and wrote the
        expected report JSON.
    """
    marker = _CHECK_COMPLETE_MARKERS.get(step.name)
    report = check_report_path(step, root=root)
    if marker is None or report is None:
        return False
    return marker in result.output and report.is_file()


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object from ``path``."""
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _markdown_for_summary(title: str, payload: dict[str, Any]) -> str:
    """Render a short Markdown summary from a job JSON payload."""
    keys = (
        "model_uri",
        "validation_passed",
        "production_ready_uri",
        "challenger_wins",
        "pvalue_primary",
        "drift_detected",
        "regression_passed",
        "baseline_model_uri",
        "candidate_model_uri",
    )
    lines = [f"# {title}", ""]
    for key, value in payload.get("provenance", {}).items():
        lines.append(f"- `{key}`: {value}")
    for key in keys:
        if key in payload and payload[key] is not None:
            lines.append(f"- `{key}`: {payload[key]}")
    metrics = payload.get("metrics")
    if isinstance(metrics, dict):
        nested = metrics.get("pytorch")
        pytorch = nested if isinstance(nested, dict) else metrics
        if isinstance(pytorch, dict):
            for metric_key in ("top1", "top5", "macro_f1", "ece", "map50_95", "map50"):
                if metric_key in pytorch:
                    lines.append(f"- `{metric_key}`: {pytorch[metric_key]}")
    lines.append("")
    return "\n".join(lines)


def _report_provenance(
    stage: str,
    payload: dict[str, Any],
    provenance: Provenance,
    machine: str | None,
) -> dict[str, str]:
    """Describe the job behind one summary: machine, run, commit, time, models.

    ``validation_metrics.json`` is written before its MLflow run exists, so
    the validate run is looked up by model instead.
    """
    run_id = payload.get("mlflow_run_id")
    if run_id:
        origin = provenance.runs.get(run_id)
    else:
        origin = provenance.latest_run(stage, payload.get("model_uri"))
        run_id = origin.mlflow_run_id if origin else None
    details = {
        "machine": machine,
        "run_id": run_id,
        "git_sha": origin.git_sha if origin else None,
        "wall_time": format_duration(origin.seconds) if origin else None,
    }
    for key in _MODEL_URI_KEYS:
        details[key.replace("_uri", "_id")] = provenance.model_id(payload.get(key))
    return {key: value for key, value in details.items() if value}


def _index_markdown(
    model: str,
    payloads: dict[str, dict[str, Any]],
    provenance: Provenance,
    environment: dict[str, Any] | None,
) -> str:
    """Render ``index.md``: the machine, the four reports and their models."""
    lines = [f"# Part 1 report: {model}", "", *environment_header_lines(environment)]
    lines += [
        "| report | outcome | MLflow run | git commit | wall time |",
        "|---|---|---|---|---:|",
    ]
    uris: dict[str, None] = {}
    for stage, payload in payloads.items():
        details = payload["provenance"]
        outcome_key = _REPORT_OUTCOME_KEYS[stage]
        outcome = "yes" if payload.get(outcome_key) else "no"
        lines.append(
            f"| [{stage}]({stage}.md) | `{outcome_key}`: {outcome} "
            f"| `{details.get('run_id', 'n/a')}` "
            f"| {short_sha(details.get('git_sha'))} "
            f"| {details.get('wall_time', 'n/a')} |"
        )
        uris.update(
            dict.fromkeys(payload[k] for k in _MODEL_URI_KEYS if payload.get(k))
        )
    comparison = payloads["ab_test"]
    roles = {
        comparison.get("baseline_model_uri"): "baseline",
        comparison.get("candidate_model_uri"): "challenger",
    }
    lines += [
        "",
        "| model | A/B role | catalog alias now | model_id | training run "
        "| git commit | training time |",
        "|---|---|---|---|---|---|---:|",
    ]
    for uri in sorted(uris):
        origin = provenance.models.get(uri)
        training = provenance.latest_run(STAGE_TRAIN, uri)
        lines.append(
            f"| `{uri}` | {roles.get(uri, 'n/a')} "
            f"| {(origin.alias if origin else None) or 'none'} "
            f"| {origin.model_id if origin else 'n/a'} "
            f"| `{training.mlflow_run_id if training else 'n/a'}` "
            f"| {short_sha(training.git_sha if training else None)} "
            f"| {format_duration(training.seconds if training else None)} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_part1_report(
    model: str,
    *,
    root: Path | None = None,
    dest_root: Path | None = None,
    smoke: bool = False,
) -> Path:
    """Copy validate / A/B / drift / regression summaries into ``reports/part1``.

    Each copy gains a ``provenance`` block: the machine, MLflow run, git
    commit, wall time and catalog model ids behind its numbers.

    Args:
        model: One of ``SUPPORTED_MODELS``.
        root: Repo root that holds job artifacts and configs.
        dest_root: Optional override for the parent of ``<model>``.
        smoke: Read summaries from the ``*_smoke.yml`` output directories.

    Returns:
        Destination directory ``reports/part1/<model>``, or
        ``reports/part1/smoke/<model>`` for a smoke run.

    Raises:
        FileNotFoundError: A required job config or summary JSON is missing.
        ValueError: Unknown model name.
    """
    spec = spec_for(model, smoke=smoke)
    base = root if root is not None else repo_root()
    missing = missing_configs(spec, root=base)
    if missing:
        listed = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing Part 1 configs for {model}: {listed}")

    sources = {
        "validate": (
            base
            / _job_output_dir(base / spec.validate_config)
            / "validation_metrics.json"
        ),
        "ab_test": (
            base / _job_output_dir(base / spec.ab_config) / "ab_test_report.json"
        ),
        "drift": base / _job_output_dir(base / spec.drift_config) / "drift_report.json",
        "regression": (
            base
            / _job_output_dir(base / spec.regression_config)
            / "regression_report.json"
        ),
    }
    absent = [str(path) for path in sources.values() if not path.is_file()]
    if absent:
        raise FileNotFoundError(
            "Missing Part 1 summaries (run `make part1` first): " + ", ".join(absent)
        )

    if dest_root is None:
        dest_root = base / "reports" / "part1"
        if smoke:
            dest_root /= "smoke"
    dest = dest_root / model
    dest.mkdir(parents=True, exist_ok=True)
    provenance = load_provenance()
    environment = collect_report_environment()
    machine = environment.get("cpu_model") if environment else None
    payloads: dict[str, dict[str, Any]] = {}
    for stage, source in sources.items():
        payload = _load_json(source)
        details = _report_provenance(stage, payload, provenance, machine)
        payload = {"provenance": details, **payload}
        payloads[stage] = payload
        (dest / f"{stage}.json").write_text(json.dumps(payload, indent=2) + "\n")
        (dest / f"{stage}.md").write_text(
            _markdown_for_summary(f"{model} {stage}", payload)
        )
    (dest / "index.md").write_text(
        _index_markdown(model, payloads, provenance, environment)
    )
    return dest


def run_command(argv: Sequence[str], cwd: Path) -> CommandResult:
    """Run ``argv`` in ``cwd``, streaming combined output to stdout.

    Args:
        argv: Command and arguments.
        cwd: Working directory.

    Returns:
        Exit code and captured text.
    """
    print(f"+ {format_command(argv)}", flush=True)
    proc = subprocess.Popen(
        list(argv),
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    chunks: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        chunks.append(line)
    returncode = proc.wait()
    return CommandResult(returncode=returncode, output="".join(chunks))


def print_command_chain(steps: Sequence[PipelineStep]) -> None:
    """Print the dry-run command chain, one command per line."""
    print("# part1 dry-run")
    for step in steps:
        print(format_command(step.argv))


def run_pipeline(
    model: str,
    *,
    dry_run: bool = False,
    allow_dirty: bool = False,
    smoke: bool = False,
    root: Path | None = None,
    runner: Runner | None = None,
) -> int:
    """Run or print the Part 1 chain for ``model``.

    Args:
        model: One of ``SUPPORTED_MODELS``.
        dry_run: Print commands and return without executing.
        allow_dirty: Forward ``--allow-dirty`` to job CLIs.
        smoke: Use ``*_smoke.yml`` configs instead of the production YAMLs.
        root: Repo root.
        runner: Optional command runner (tests inject a fake).

    Returns:
        Process exit code. ``0`` when the chain completes. Summaries stay
        under ``models/artifacts/``; ``make part1-report`` copies them.
        Pass ``SMOKE=1`` after a smoke run so the copy reads the smoke
        output directories.
    """
    spec = spec_for(model, smoke=smoke)
    base = root if root is not None else repo_root()
    execute = runner or run_command

    if dry_run:
        steps = build_command_chain(spec, allow_dirty=allow_dirty, root=base)
        print_command_chain(steps)
        return 0

    missing = missing_configs(spec, root=base)
    if missing:
        listed = ", ".join(str(path.relative_to(base)) for path in missing)
        print(
            f"Missing Part 1 configs for {model}: {listed}",
            file=sys.stderr,
        )
        return 1

    gen_cfg = generated_dir(spec.model, root=base, smoke=smoke) / "configs"
    challenger_train = write_challenger_train_config(
        spec, gen_cfg / "challenger_train.yml", root=base
    )
    challenger_optimize = write_challenger_optimize_config(
        spec, gen_cfg / "challenger_optimize.yml", root=base
    )

    production_uri = PRODUCTION_URI_PLACEHOLDER
    challenger_uri = CHALLENGER_URI_PLACEHOLDER
    challenger_id = CHALLENGER_ID_PLACEHOLDER

    steps = build_command_chain(
        spec,
        production_uri=production_uri,
        challenger_uri=challenger_uri,
        challenger_id=challenger_id,
        challenger_train_config=str(challenger_train),
        challenger_optimize_config=str(challenger_optimize),
        allow_dirty=allow_dirty,
        root=base,
    )

    index = 0
    while index < len(steps):
        step = steps[index]
        if step.name in _CHECK_REPORT_NAMES:
            clear_check_report(step, root=base)
        result = execute(step.argv, base)
        recorded = result.returncode == 1 and check_recorded_result(
            step, result, root=base
        )
        if result.returncode not in step.allow_exit_codes or (
            result.returncode != 0 and not recorded
        ):
            print(
                f"part1 step {step.name} failed with exit {result.returncode}",
                file=sys.stderr,
            )
            return result.returncode or 1
        if recorded:
            print(
                f"part1 step {step.name} finished with exit {result.returncode} "
                "(recorded result; continuing)"
            )
        if step.name == "train-production":
            production_uri, _ = parse_train_identity(result.output)
            steps = build_command_chain(
                spec,
                production_uri=production_uri,
                challenger_uri=challenger_uri,
                challenger_id=challenger_id,
                challenger_train_config=str(challenger_train),
                challenger_optimize_config=str(challenger_optimize),
                allow_dirty=allow_dirty,
                root=base,
            )
        elif step.name == "train-challenger":
            challenger_uri, parsed_id = parse_train_identity(result.output)
            if not parsed_id:
                print(
                    "Challenger train did not print a catalog model_id",
                    file=sys.stderr,
                )
                return 1
            challenger_id = parsed_id
            steps = build_command_chain(
                spec,
                production_uri=production_uri,
                challenger_uri=challenger_uri,
                challenger_id=challenger_id,
                challenger_train_config=str(challenger_train),
                challenger_optimize_config=str(challenger_optimize),
                allow_dirty=allow_dirty,
                root=base,
            )
        index += 1

    print(
        f"Part 1 jobs finished for {model}. "
        f"Copy summaries with `{part1_report_make_command(model, smoke=smoke)}`."
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the Part 1 CPU pipeline for one model, or copy its summaries."
        )
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=SUPPORTED_MODELS,
        help=(
            "Shipped model key: efficientnet_b0_tiny_imagenet, "
            "resnet50_cifar100, or yolov8n."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command chain without running it.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Forward --allow-dirty to train / optimize / validate / later jobs.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Copy job summaries into reports/part1/[smoke/]<model>/ and exit.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use the shipped *_smoke.yml configs (make demo).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m models.part1``."""
    args = parse_args(argv)
    try:
        if args.report:
            dest = write_part1_report(args.model, smoke=args.smoke)
            print(f"Wrote {dest}")
            return 0
        return run_pipeline(
            args.model,
            dry_run=args.dry_run,
            allow_dirty=args.allow_dirty,
            smoke=args.smoke,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
