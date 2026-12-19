"""Tests for the ``make demo`` orchestrator."""

from __future__ import annotations

from pathlib import Path

from models.demo import DEMO_DATASETS, download_commands, main, run_demo
from models.part1 import CommandResult, missing_configs, spec_for

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_demo_downloads_skip_test_images(tmp_path: Path) -> None:
    commands = download_commands(root=tmp_path)
    datasets = [argv[argv.index("--dataset") + 1] for argv in commands]
    assert datasets == list(DEMO_DATASETS)
    assert "test_images" not in datasets
    assert all(str(tmp_path / "datasets") in argv for argv in commands)


def test_demo_dry_run_prints_smoke_part1(capsys) -> None:
    code = main(["--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "uv sync --frozen" in out
    assert "--dataset cifar100" in out
    assert "--dataset tiny_imagenet" in out
    assert "--dataset coco_sample" in out
    assert "--dataset test_images" not in out
    assert "configs/train/efficientnet_b0_tiny_imagenet_smoke.yml" in out
    assert "configs/train/resnet50_cifar100_smoke.yml" in out
    assert "configs/train/yolov8n_coco_sample_smoke.yml" in out
    assert "--smoke" in out
    assert "--report" in out


def test_smoke_configs_exist_for_every_model() -> None:
    for model in (
        "efficientnet_b0_tiny_imagenet",
        "resnet50_cifar100",
        "yolov8n",
    ):
        spec = spec_for(model, smoke=True)
        assert missing_configs(spec, root=_REPO_ROOT) == []
        production = spec_for(model)
        assert spec.train_config != production.train_config
        assert spec.train_config.endswith("_smoke.yml")


def test_run_demo_stops_when_download_fails(tmp_path: Path) -> None:
    def runner(argv, cwd):
        if argv[:2] == ("uv", "sync"):
            return CommandResult(0, "")
        return CommandResult(1, "download failed\n")

    code = run_demo(root=tmp_path, runner=runner)
    assert code == 1


def test_run_demo_copies_reports_after_every_pipeline(
    monkeypatch, tmp_path: Path
) -> None:
    order: list[tuple[str, str]] = []

    def runner(argv, cwd):
        return CommandResult(0, "")

    def fake_pipeline(model, **kwargs):
        order.append(("pipeline", model))
        return 0

    def fake_report(model, **kwargs):
        order.append(("report", model))
        return tmp_path / "reports" / "part1" / model

    monkeypatch.setattr("models.demo.run_pipeline", fake_pipeline)
    monkeypatch.setattr("models.demo.write_part1_report", fake_report)

    code = run_demo(root=tmp_path, runner=runner)
    assert code == 0
    models = [
        "efficientnet_b0_tiny_imagenet",
        "resnet50_cifar100",
        "yolov8n",
    ]
    assert order == [("pipeline", model) for model in models] + [
        ("report", model) for model in models
    ]
