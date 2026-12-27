"""Tests for the Part 1 orchestrator and report copy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from models.part1 import (
    CHALLENGER_URI_PLACEHOLDER,
    PRODUCTION_URI_PLACEHOLDER,
    CommandResult,
    build_command_chain,
    generated_dir,
    main,
    missing_configs,
    parse_train_identity,
    part1_report_make_command,
    run_command,
    run_pipeline,
    spec_for,
    write_challenger_optimize_config,
    write_challenger_train_config,
    write_part1_report,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_unknown_model_rejected():
    with pytest.raises(ValueError, match="Unknown MODEL"):
        spec_for("not_a_model")


def test_smoke_dry_run_prints_smoke_configs(capsys):
    code = main(["--model", "efficientnet_b0_tiny_imagenet", "--dry-run", "--smoke"])
    assert code == 0
    out = capsys.readouterr().out
    assert "configs/train/efficientnet_b0_tiny_imagenet_smoke.yml" in out
    assert "configs/optimize/efficientnet_b0_tiny_imagenet_smoke.yml" in out
    assert "configs/validate/efficientnet_b0_tiny_imagenet_smoke.yml" in out
    assert "configs/train/efficientnet_b0_tiny_imagenet.yml" not in out
    assert "models/artifacts/part1/efficientnet_b0_tiny_imagenet_smoke/" in out


def test_dry_run_prints_command_chain(capsys):
    code = main(["--model", "efficientnet_b0_tiny_imagenet", "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "docker compose up -d --wait postgres" in out
    assert "models.db" in out
    assert "models.dataset_cli seed" in out
    assert "configs/train/efficientnet_b0_tiny_imagenet.yml" in out
    assert "--model-uri" in out
    assert PRODUCTION_URI_PLACEHOLDER in out
    assert CHALLENGER_URI_PLACEHOLDER in out
    assert "configs/validate/efficientnet_b0_tiny_imagenet.yml" in out
    assert "configs/drift/efficientnet_b0_tiny_imagenet.yml" in out
    assert "configs/ab_test/efficientnet_b0_tiny_imagenet.yml" in out
    assert "configs/regression/efficientnet_b0_tiny_imagenet.yml" in out
    assert "--alias challenger" in out
    train_at = out.index("models.train")
    optimize_at = out.index("models.optimize")
    validate_at = out.index("models.validate")
    drift_at = out.index("models.drift")
    challenger_train_at = out.index("challenger_train.yml")
    ab_at = out.index("models.ab_test")
    regression_at = out.index("models.regression")
    assert train_at < optimize_at < validate_at < drift_at
    assert drift_at < challenger_train_at < ab_at < regression_at


def test_make_style_dry_run_requires_model():
    with pytest.raises(SystemExit):
        main(["--dry-run"])


def test_parse_train_identity():
    output = (
        "Catalog model_record created: "
        "model_id=11111111-1111-1111-1111-111111111111 "
        "artifact_uri=/tmp/best.pt\n"
        "MLflow train run registered: run_id=abc "
        "model_uri=models:/efficientnet_b0_tiny_imagenet/2\n"
    )
    uri, model_id = parse_train_identity(output)
    assert uri == "models:/efficientnet_b0_tiny_imagenet/2"
    assert model_id == "11111111-1111-1111-1111-111111111111"


def test_parse_train_identity_requires_uri():
    with pytest.raises(ValueError, match="model_uri"):
        parse_train_identity("Training complete.\n")


@pytest.mark.parametrize(
    "model", ["efficientnet_b0_tiny_imagenet", "resnet50_cifar100"]
)
def test_challenger_train_flips_partial_unfreeze_to_head_only(
    model: str, tmp_path: Path
):
    spec = spec_for(model)
    dest = tmp_path / "challenger_train.yml"
    write_challenger_train_config(spec, dest, root=_REPO_ROOT)
    payload = yaml.safe_load(dest.read_text())
    freeze = payload["model"]["freeze"]
    assert freeze["backbone"] is True
    assert freeze["except_last_n"] is None
    assert payload["experiment"]["name"] == spec.catalog_name
    assert payload["experiment"]["output_dir"].endswith(
        f"models/artifacts/part1/{model}/challenger"
    )
    source = yaml.safe_load((_REPO_ROOT / spec.train_config).read_text())
    assert source["model"]["freeze"]["except_last_n"] == 2
    assert (
        payload["data"]["train_dataset"]["dataset_id"]
        == source["data"]["train_dataset"]["dataset_id"]
    )


def test_challenger_train_unfreezes_head_only_last_blocks(tmp_path: Path):
    # The smoke recipe is still head-only.
    spec = spec_for("resnet50_cifar100", smoke=True)
    dest = tmp_path / "challenger_train.yml"
    write_challenger_train_config(spec, dest, root=_REPO_ROOT)
    payload = yaml.safe_load(dest.read_text())
    freeze = payload["model"]["freeze"]
    assert freeze["backbone"] is False
    assert freeze["except_last_n"] == 2
    source = yaml.safe_load((_REPO_ROOT / spec.train_config).read_text())
    assert source["model"]["freeze"]["backbone"] is True
    assert (
        payload["data"]["train_dataset"]["dataset_id"]
        == source["data"]["train_dataset"]["dataset_id"]
    )


def test_challenger_optimize_uses_separate_output_dir(tmp_path: Path):
    spec = spec_for("efficientnet_b0_tiny_imagenet")
    dest = tmp_path / "challenger_optimize.yml"
    write_challenger_optimize_config(spec, dest, root=_REPO_ROOT)
    payload = yaml.safe_load(dest.read_text())
    assert payload["experiment"]["output_dir"].endswith(
        "models/artifacts/part1/efficientnet_b0_tiny_imagenet/challenger"
    )
    source = yaml.safe_load((_REPO_ROOT / spec.optimize_config).read_text())
    assert payload["model"]["mlflow_model_name"] == source["model"]["mlflow_model_name"]


def test_smoke_challenger_artifacts_do_not_overlap_production(tmp_path: Path):
    production = spec_for("efficientnet_b0_tiny_imagenet")
    smoke = spec_for("efficientnet_b0_tiny_imagenet", smoke=True)
    prod_train = tmp_path / "prod_train.yml"
    smoke_train = tmp_path / "smoke_train.yml"
    write_challenger_train_config(production, prod_train, root=_REPO_ROOT)
    write_challenger_train_config(smoke, smoke_train, root=_REPO_ROOT)
    prod_dir = yaml.safe_load(prod_train.read_text())["experiment"]["output_dir"]
    smoke_dir = yaml.safe_load(smoke_train.read_text())["experiment"]["output_dir"]
    assert prod_dir.endswith(
        "models/artifacts/part1/efficientnet_b0_tiny_imagenet/challenger"
    )
    assert smoke_dir.endswith(
        "models/artifacts/part1/efficientnet_b0_tiny_imagenet_smoke/challenger"
    )
    assert generated_dir("efficientnet_b0_tiny_imagenet") != generated_dir(
        "efficientnet_b0_tiny_imagenet", smoke=True
    )
    smoke_steps = build_command_chain(smoke, root=_REPO_ROOT)
    challenger_train = next(
        step.argv[step.argv.index("--config") + 1]
        for step in smoke_steps
        if step.name == "train-challenger"
    )
    assert "part1/efficientnet_b0_tiny_imagenet_smoke/" in challenger_train


def test_part1_report_make_command_includes_smoke_flag():
    assert part1_report_make_command("yolov8n") == "make part1-report MODEL=yolov8n"
    assert (
        part1_report_make_command("yolov8n", smoke=True)
        == "make part1-report MODEL=yolov8n SMOKE=1"
    )


def test_efficientnet_shipped_configs_present():
    spec = spec_for("efficientnet_b0_tiny_imagenet")
    assert missing_configs(spec, root=_REPO_ROOT) == []
    smoke = spec_for("efficientnet_b0_tiny_imagenet", smoke=True)
    assert missing_configs(smoke, root=_REPO_ROOT) == []


def _write_job_summaries(root: Path) -> None:
    spec = spec_for("efficientnet_b0_tiny_imagenet")
    mapping = {
        spec.validate_config: (
            "validation_metrics.json",
            {
                "mlflow_run_id": "val-run",
                "validation_passed": 1,
                "metrics": {"pytorch": {"top1": 0.42}},
            },
        ),
        spec.ab_config: (
            "ab_test_report.json",
            {"mlflow_run_id": "ab-run", "challenger_wins": False},
        ),
        spec.drift_config: (
            "drift_report.json",
            {"mlflow_run_id": "drift-run", "drift_detected": 0},
        ),
        spec.regression_config: (
            "regression_report.json",
            {"mlflow_run_id": "reg-run", "regression_passed": 1},
        ),
    }
    for config_rel, (filename, payload) in mapping.items():
        source = _REPO_ROOT / config_rel
        dest_cfg = root / config_rel
        dest_cfg.parent.mkdir(parents=True, exist_ok=True)
        dest_cfg.write_text(source.read_text())
        output_dir = yaml.safe_load(source.read_text())["experiment"]["output_dir"]
        report_dir = root / output_dir
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / filename).write_text(json.dumps(payload))
    for relative in (spec.train_config, spec.optimize_config):
        dest = root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text((_REPO_ROOT / relative).read_text())


def _write_stage_report(
    root: Path, config_rel: str, filename: str, payload: dict
) -> Path:
    source = root / config_rel
    output_dir = yaml.safe_load(source.read_text())["experiment"]["output_dir"]
    report_dir = root / output_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / filename
    path.write_text(json.dumps(payload))
    return path


def test_part1_report_copies_json_and_markdown(tmp_path: Path, mlflow_env: Path):
    _write_job_summaries(tmp_path)
    dest = write_part1_report(
        "efficientnet_b0_tiny_imagenet",
        root=tmp_path,
        dest_root=tmp_path / "reports" / "part1",
    )
    assert dest == tmp_path / "reports" / "part1" / "efficientnet_b0_tiny_imagenet"
    validate = json.loads((dest / "validate.json").read_text())
    assert validate["mlflow_run_id"] == "val-run"
    markdown = (dest / "validate.md").read_text()
    assert "val-run" in markdown
    assert "0.42" in markdown
    index = (dest / "index.md").read_text()
    assert "ab-run" in index
    assert (dest / "drift.json").is_file()
    assert (dest / "regression.md").is_file()


def test_part1_report_fails_when_summaries_missing(tmp_path: Path):
    spec = spec_for("efficientnet_b0_tiny_imagenet")
    for relative in (
        spec.train_config,
        spec.optimize_config,
        spec.validate_config,
        spec.drift_config,
        spec.ab_config,
        spec.regression_config,
    ):
        dest = tmp_path / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text((_REPO_ROOT / relative).read_text())
    with pytest.raises(FileNotFoundError, match="Missing Part 1 summaries"):
        write_part1_report("efficientnet_b0_tiny_imagenet", root=tmp_path)


def test_run_pipeline_passes_uris_between_steps(tmp_path: Path):
    spec = spec_for("efficientnet_b0_tiny_imagenet")
    for relative in (
        spec.train_config,
        spec.optimize_config,
        spec.validate_config,
        spec.drift_config,
        spec.ab_config,
        spec.regression_config,
    ):
        dest = tmp_path / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text((_REPO_ROOT / relative).read_text())

    calls: list[tuple[str, ...]] = []

    def runner(argv, cwd):
        calls.append(tuple(argv))
        module = argv[2] if len(argv) > 2 and argv[1] == "-m" else ""
        if module == "models.train":
            config = argv[argv.index("--config") + 1]
            if "challenger_train" in config:
                output = (
                    "Catalog model_record created: "
                    "model_id=22222222-2222-2222-2222-222222222222\n"
                    "MLflow train run registered: run_id=c "
                    "model_uri=models:/efficientnet_b0_tiny_imagenet/2\n"
                )
            else:
                output = (
                    "Catalog model_record created: "
                    "model_id=11111111-1111-1111-1111-111111111111\n"
                    "MLflow train run registered: run_id=p "
                    "model_uri=models:/efficientnet_b0_tiny_imagenet/1\n"
                )
            return CommandResult(0, output)
        if module == "models.validate":
            _write_stage_report(
                tmp_path,
                spec.validate_config,
                "validation_metrics.json",
                {"mlflow_run_id": "val-run", "validation_passed": 1},
            )
            return CommandResult(0, "Validation complete.\n")
        if module == "models.drift":
            _write_stage_report(
                tmp_path,
                spec.drift_config,
                "drift_report.json",
                {"mlflow_run_id": "drift-run", "drift_detected": 0},
            )
            return CommandResult(0, "Drift check complete.\nNo drift detected.\n")
        if module == "models.ab_test":
            _write_stage_report(
                tmp_path,
                spec.ab_config,
                "ab_test_report.json",
                {"mlflow_run_id": "ab-run", "challenger_wins": False},
            )
            return CommandResult(1, "A/B test complete.\nChallenger did not win.\n")
        if module == "models.regression":
            _write_stage_report(
                tmp_path,
                spec.regression_config,
                "regression_report.json",
                {"mlflow_run_id": "reg-run", "regression_passed": 1},
            )
            return CommandResult(0, "Regression check complete.\n")
        return CommandResult(0, "")

    code = run_pipeline(
        "efficientnet_b0_tiny_imagenet",
        root=tmp_path,
        runner=runner,
    )
    assert code == 0
    optimize_prod = next(
        argv
        for argv in calls
        if argv[1:3] == ("-m", "models.optimize")
        and "challenger_optimize" not in argv[argv.index("--config") + 1]
    )
    validate = next(argv for argv in calls if argv[1:3] == ("-m", "models.validate"))
    optimize_chal = next(
        argv
        for argv in calls
        if argv[1:3] == ("-m", "models.optimize")
        and "challenger_optimize" in argv[argv.index("--config") + 1]
    )
    promote = next(argv for argv in calls if "promote" in argv)
    assert optimize_prod[optimize_prod.index("--model-uri") + 1] == (
        "models:/efficientnet_b0_tiny_imagenet/1"
    )
    assert validate[validate.index("--model-uri") + 1] == (
        "models:/efficientnet_b0_tiny_imagenet/1"
    )
    assert optimize_chal[optimize_chal.index("--model-uri") + 1] == (
        "models:/efficientnet_b0_tiny_imagenet/2"
    )
    assert promote[promote.index("--id") + 1] == (
        "22222222-2222-2222-2222-222222222222"
    )
    assert not (tmp_path / "reports").exists()


def test_smoke_pipeline_points_report_copy_at_smoke_outputs(
    tmp_path: Path, capsys, mlflow_env: Path
):
    spec = spec_for("efficientnet_b0_tiny_imagenet", smoke=True)
    for relative in (
        spec.train_config,
        spec.optimize_config,
        spec.validate_config,
        spec.drift_config,
        spec.ab_config,
        spec.regression_config,
    ):
        dest = tmp_path / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text((_REPO_ROOT / relative).read_text())

    def runner(argv, cwd):
        module = argv[2] if len(argv) > 2 and argv[1] == "-m" else ""
        if module == "models.train":
            config = argv[argv.index("--config") + 1]
            if "challenger_train" in config:
                output = (
                    "Catalog model_record created: "
                    "model_id=22222222-2222-2222-2222-222222222222\n"
                    "MLflow train run registered: run_id=c "
                    "model_uri=models:/efficientnet_b0_tiny_imagenet/2\n"
                )
            else:
                output = (
                    "Catalog model_record created: "
                    "model_id=11111111-1111-1111-1111-111111111111\n"
                    "MLflow train run registered: run_id=p "
                    "model_uri=models:/efficientnet_b0_tiny_imagenet/1\n"
                )
            return CommandResult(0, output)
        if module == "models.validate":
            _write_stage_report(
                tmp_path,
                spec.validate_config,
                "validation_metrics.json",
                {"mlflow_run_id": "val-run", "validation_passed": 1},
            )
            return CommandResult(0, "Validation complete.\n")
        if module == "models.drift":
            _write_stage_report(
                tmp_path,
                spec.drift_config,
                "drift_report.json",
                {"mlflow_run_id": "drift-run", "drift_detected": 0},
            )
            return CommandResult(0, "Drift check complete.\nNo drift detected.\n")
        if module == "models.ab_test":
            _write_stage_report(
                tmp_path,
                spec.ab_config,
                "ab_test_report.json",
                {"mlflow_run_id": "ab-run", "challenger_wins": False},
            )
            return CommandResult(1, "A/B test complete.\nChallenger did not win.\n")
        if module == "models.regression":
            _write_stage_report(
                tmp_path,
                spec.regression_config,
                "regression_report.json",
                {"mlflow_run_id": "reg-run", "regression_passed": 1},
            )
            return CommandResult(0, "Regression check complete.\n")
        return CommandResult(0, "")

    code = run_pipeline(
        "efficientnet_b0_tiny_imagenet",
        smoke=True,
        root=tmp_path,
        runner=runner,
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "make part1-report MODEL=efficientnet_b0_tiny_imagenet SMOKE=1" in out
    # Smoke reports stay apart from the committed full-run ones.
    report = write_part1_report(
        "efficientnet_b0_tiny_imagenet", root=tmp_path, smoke=True
    )
    assert report == (
        tmp_path / "reports" / "part1" / "smoke" / "efficientnet_b0_tiny_imagenet"
    )
    challenger = yaml.safe_load(
        (
            tmp_path
            / "models"
            / "artifacts"
            / "part1"
            / "efficientnet_b0_tiny_imagenet_smoke"
            / "configs"
            / "challenger_train.yml"
        ).read_text()
    )
    assert challenger["experiment"]["output_dir"].endswith(
        "models/artifacts/part1/efficientnet_b0_tiny_imagenet_smoke/challenger"
    )
    assert not (
        tmp_path
        / "models"
        / "artifacts"
        / "part1"
        / "efficientnet_b0_tiny_imagenet"
        / "configs"
        / "challenger_train.yml"
    ).exists()


def test_run_pipeline_stops_when_check_crashes(tmp_path: Path):
    spec = spec_for("efficientnet_b0_tiny_imagenet")
    for relative in (
        spec.train_config,
        spec.optimize_config,
        spec.validate_config,
        spec.drift_config,
        spec.ab_config,
        spec.regression_config,
    ):
        dest = tmp_path / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text((_REPO_ROOT / relative).read_text())

    stale = _write_stage_report(
        tmp_path,
        spec.drift_config,
        "drift_report.json",
        {"mlflow_run_id": "stale-drift", "drift_detected": 0},
    )
    calls: list[str] = []

    def runner(argv, cwd):
        module = argv[2] if len(argv) > 2 and argv[1] == "-m" else ""
        calls.append(module)
        if module == "models.train":
            return CommandResult(
                0,
                "Catalog model_record created: "
                "model_id=11111111-1111-1111-1111-111111111111\n"
                "model_uri=models:/efficientnet_b0_tiny_imagenet/1\n",
            )
        if module == "models.drift":
            return CommandResult(
                1,
                "Refusing to run on a dirty git tree. "
                "Commit changes or pass --allow-dirty.\n",
            )
        return CommandResult(0, "")

    code = run_pipeline(
        "efficientnet_b0_tiny_imagenet",
        root=tmp_path,
        runner=runner,
    )
    assert code == 1
    assert "models.ab_test" not in calls
    assert "models.regression" not in calls
    assert not stale.is_file()


def test_run_pipeline_stops_when_validate_fails(tmp_path: Path):
    spec = spec_for("efficientnet_b0_tiny_imagenet")
    for relative in (
        spec.train_config,
        spec.optimize_config,
        spec.validate_config,
        spec.drift_config,
        spec.ab_config,
        spec.regression_config,
    ):
        dest = tmp_path / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text((_REPO_ROOT / relative).read_text())

    def runner(argv, cwd):
        module = argv[2] if len(argv) > 2 and argv[1] == "-m" else ""
        if module == "models.train":
            return CommandResult(
                0,
                "Catalog model_record created: "
                "model_id=11111111-1111-1111-1111-111111111111\n"
                "model_uri=models:/efficientnet_b0_tiny_imagenet/1\n",
            )
        if module == "models.validate":
            return CommandResult(1, "Gates FAILED\n")
        return CommandResult(0, "")

    code = run_pipeline(
        "efficientnet_b0_tiny_imagenet",
        root=tmp_path,
        runner=runner,
    )
    assert code == 1


def test_run_pipeline_missing_configs(tmp_path: Path):
    code = run_pipeline(
        "resnet50_cifar100",
        root=tmp_path,
        runner=lambda argv, cwd: CommandResult(0, ""),
    )
    assert code == 1


def test_build_command_chain_includes_allow_dirty():
    spec = spec_for("yolov8n")
    steps = build_command_chain(spec, allow_dirty=True, root=_REPO_ROOT)
    train = next(step for step in steps if step.name == "train-production")
    assert "--allow-dirty" in train.argv


def test_run_command_captures_stdout(tmp_path: Path, capsys):
    result = run_command([sys.executable, "-c", "print('hello-part1')"], tmp_path)
    assert result.returncode == 0
    assert "hello-part1" in result.output
    assert "hello-part1" in capsys.readouterr().out


def test_main_report_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    _write_job_summaries(tmp_path)
    monkeypatch.setattr("models.part1.repo_root", lambda: tmp_path)
    code = main(["--model", "efficientnet_b0_tiny_imagenet", "--report"])
    assert code == 0
    assert "Wrote" in capsys.readouterr().out
