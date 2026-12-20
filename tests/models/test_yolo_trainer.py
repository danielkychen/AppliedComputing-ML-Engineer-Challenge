"""Tests for YOLO trainer wiring (Ultralytics mocked)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
import yaml

from models.training.config import (
    DetectDataConfig,
    DetectTrainConfig,
    load_train_config,
)
from models.training.tracking import build_train_run_spec
from models.training.yolo_trainer import (
    resolve_yolo_device,
    train_yolo,
    yolo_wall_time_s,
)
from tests.models.conftest import register_catalog_dataset


def test_resolve_yolo_device_variants():
    assert resolve_yolo_device("cpu") == "cpu"
    assert resolve_yolo_device("cuda") == 0
    assert resolve_yolo_device("cuda:1") == 1
    with patch("torch.cuda.is_available", return_value=False):
        assert resolve_yolo_device("auto") == "cpu"


def test_train_yolo_forwards_config(tmp_path: Path, catalog_db: Path):
    root = tmp_path / "yolo_ds"
    dataset_id = register_catalog_dataset(slug="yolo_fwd", format="yolo", root=root)
    data_yaml = root / "data.yaml"
    config_path = tmp_path / "train.yml"
    output_dir = tmp_path / "artifacts"
    config_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "yolo_smoke",
                    "output_dir": str(output_dir),
                    "device": "cpu",
                    "seed": 7,
                },
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {
                    "dataset_id": dataset_id,
                    "image_size": 320,
                    "num_workers": 0,
                },
                "train": {
                    "epochs": 2,
                    "batch_size": 4,
                    "amp": False,
                    "yolo_kwargs": {"patience": 3},
                },
            }
        )
    )
    config = load_train_config(config_path)

    mock_model = MagicMock()
    mock_model.train.return_value = {"ok": True}
    with patch("models.training.yolo_trainer.YoloModel", return_value=mock_model):
        summary = train_yolo(config)

    mock_model.train.assert_called_once()
    kwargs = mock_model.train.call_args.kwargs
    assert kwargs["data_yaml"] == str(data_yaml.resolve())
    assert "data" not in kwargs
    assert kwargs["epochs"] == 2
    assert kwargs["imgsz"] == 320
    assert kwargs["batch"] == 4
    assert kwargs["amp"] is False
    assert kwargs["patience"] == 3
    assert kwargs["seed"] == 7
    assert (output_dir / "config.yml").exists()
    assert (output_dir / "data.yaml").exists()
    assert (output_dir / "metrics.json").exists()
    assert "best_checkpoint" in summary
    metrics = json.loads((output_dir / "metrics.json").read_text())
    assert metrics["best_checkpoint"].endswith("best.pt")
    assert metrics["last_checkpoint"].endswith("last.pt")
    assert "ultralytics_results" in metrics
    assert "metrics" in metrics
    assert metrics["wall_time_s"] >= 0
    spec = build_train_run_spec(config, summary)
    assert spec.metrics["wall_time_s"] == metrics["wall_time_s"]


def test_train_yolo_passes_an_absolute_project(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
):
    """Ultralytics moves a relative project under its own runs directory."""
    from tests.models.conftest import register_yolo_dataset

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "yolo_ds"
    root.mkdir()
    dataset_id = register_yolo_dataset(root, "yolo_relative_output")
    config_path = tmp_path / "yolo.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "yolo", "output_dir": "models/artifacts/y"},
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {"dataset_id": dataset_id},
                "train": {"epochs": 1},
            }
        )
    )
    mock_model = MagicMock()
    mock_model.train.return_value = {"ok": True}
    with patch("models.training.yolo_trainer.YoloModel", return_value=mock_model):
        summary = train_yolo(load_train_config(config_path))

    kwargs = mock_model.train.call_args.kwargs
    assert Path(kwargs["project"]).is_absolute()
    saved = Path(kwargs["project"]) / kwargs["name"] / "weights" / "best.pt"
    assert saved == Path(summary["best_checkpoint"]).resolve()


def test_yolo_wall_time_reads_ultralytics_results_csv(tmp_path: Path):
    csv_path = tmp_path / "yolo" / "results.csv"
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text("epoch,time,metrics/mAP50(B)\n1,12.5,0.1\n2,25.0,0.2\n")
    mock_model = type("MockYolo", (), {"model": None})()
    assert yolo_wall_time_s(tmp_path, mock_model, started=0.0) == 25.0


def test_yolo_kwargs_cannot_override_data_yaml(tmp_path: Path, catalog_db: Path):
    dataset_id = register_catalog_dataset(
        slug="yolo_block",
        format="yolo",
        root=tmp_path / "yolo_block",
    )
    config_path = tmp_path / "train.yml"
    config_path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {"dataset_id": dataset_id},
                "train": {
                    "epochs": 1,
                    "yolo_kwargs": {"data_yaml": "/tmp/other.yaml"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="yolo_kwargs"):
        load_train_config(config_path)


def test_train_yolo_requires_data_yaml(tmp_path: Path, catalog_db: Path):
    dataset_id = register_catalog_dataset(
        slug="yolo_req",
        format="yolo",
        root=tmp_path / "yolo_req",
    )
    config_path = tmp_path / "train.yml"
    config_path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {"dataset_id": dataset_id},
                "train": {"epochs": 1},
            }
        )
    )
    config = load_train_config(config_path)
    config.data.yolo_data_yaml = ""
    with pytest.raises(ValueError, match="yolo_data_yaml"):
        train_yolo(config)


def test_yolo_trainer_rejects_reserved_kwargs(tmp_path: Path) -> None:
    config = DetectTrainConfig(
        data=DetectDataConfig(
            dataset_id=str(uuid4()),
            yolo_data_yaml=str(tmp_path / "data.yaml"),
        )
    )
    config.train.yolo_kwargs = {"data": "other.yaml"}
    with pytest.raises(ValueError, match="yolo_kwargs"):
        train_yolo(config)
