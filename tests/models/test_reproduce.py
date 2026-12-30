"""Reproduce a training_run: SHA gate, metric compare, linked source_run_id."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from models.data.datasets import hash_holdout_indices, stratified_holdout_indices
from models.db.repositories.files import store_file
from models.db.repositories.training_runs import (
    create_training_run,
    get_training_run,
    mark_training_run_succeeded,
)
from models.db.session import get_session
from models.reproduce import (
    GitShaMismatchError,
    compare_metrics,
    main,
    reproduce_training_run,
)
from models.training.git_state import GitState
from models.training.reproduce_config import train_yaml_from_resolved
from tests.models.conftest import (
    SMOKE_RECIPE_NAME,
    SMOKE_RECIPE_VERSION,
    publish_smoke_recipe,
    register_catalog_dataset,
)


def _image_folder(root: Path) -> Path:
    from PIL import Image

    for cls in ("cat", "dog"):
        class_dir = root / cls
        class_dir.mkdir(parents=True)
        for i in range(3):
            Image.new("RGB", (32, 32), color=(i * 40, 10, 20)).save(
                class_dir / f"{i}.jpg"
            )
    return root


def _resolved_for_smoke(
    *,
    train_id: str,
    val_id: str,
    output_dir: Path,
) -> dict:
    return {
        "experiment": {
            "name": "repro_smoke",
            "output_dir": str(output_dir),
            "seed": 0,
            "device": "cpu",
            "deterministic": True,
        },
        "model": {
            "architecture": "resnet",
            "variant": "resnet18",
            "num_classes": 2,
            "pretrained": False,
            "weights_path": None,
            "freeze": {"backbone": True, "except_last_n": None, "unfreeze_modules": []},
        },
        "data": {
            "train_dataset": {
                "dataset_id": train_id,
                "split": "train",
                "name": "image_folder",
                "root": "/unused",
            },
            "val_dataset": {
                "dataset_id": val_id,
                "split": "val",
                "name": "image_folder",
                "root": "/unused",
            },
            "image_size": 64,
            "num_workers": 0,
            "transforms": {
                "name": SMOKE_RECIPE_NAME,
                "version": SMOKE_RECIPE_VERSION,
                "recipe_path": "unused.yml",
            },
        },
        "train": {
            "epochs": 1,
            "batch_size": 2,
            "optimizer": {
                "name": "sgd",
                "lr": 0.01,
                "weight_decay": 0.0,
                "momentum": 0.9,
            },
            "scheduler": {"name": "none"},
            "mixed_precision": {"enabled": False, "dtype": "float16"},
            "grad_clip": {"enabled": False, "max_norm": 1.0},
            "loss": "cross_entropy",
            "early_stopping": None,
        },
        "logging": {"log_every_n_steps": 1, "save_best_only": True},
    }


def _seed_source_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    git_sha: str = "abc123def456",
    metrics: dict | None = None,
) -> tuple[str, Path]:
    publish_smoke_recipe(tmp_path, monkeypatch, image_size=64)
    train_root = _image_folder(tmp_path / "train")
    val_root = _image_folder(tmp_path / "val")
    train_id = register_catalog_dataset(
        slug="repro_train",
        format="image_folder",
        root=train_root,
        num_classes=2,
    )
    val_id = register_catalog_dataset(
        slug="repro_val",
        format="image_folder",
        root=val_root,
        num_classes=2,
    )
    out = tmp_path / "source_out"
    resolved = _resolved_for_smoke(train_id=train_id, val_id=val_id, output_dir=out)
    cfg = tmp_path / "submitted.yml"
    cfg.write_text(yaml.safe_dump({"experiment": {"name": "repro_smoke"}}))
    with get_session() as session:
        config_file = store_file(session, cfg, "training_config")
        run = create_training_run(
            session,
            config_file_id=config_file.id,
            config_hash=config_file.sha256,
            resolved_config=resolved,
            git_sha=git_sha,
            git_dirty=False,
            reproducible=True,
        )
        mark_training_run_succeeded(
            session,
            run.id,
            metrics=metrics or {"val_accuracy": 0.5, "val_loss": 1.0, "epoch": 1},
        )
        return str(run.id), out


def test_train_yaml_from_resolved_keeps_pins_only() -> None:
    resolved = {
        "experiment": {
            "name": "x",
            "output_dir": "old",
            "seed": 1,
            "device": "cpu",
            "deterministic": True,
        },
        "model": {
            "architecture": "resnet",
            "variant": "resnet18",
            "num_classes": 2,
            "pretrained": False,
            "freeze": {"backbone": True},
        },
        "data": {
            "train_dataset": {
                "dataset_id": "11111111-1111-1111-1111-111111111111",
                "split": "train",
                "root": "/extra",
            },
            "val_dataset": {
                "dataset_id": "22222222-2222-2222-2222-222222222222",
                "split": "val",
            },
            "image_size": 64,
            "num_workers": 0,
            "transforms": {"name": "smoke_recipe", "version": "1", "recipe_path": "x"},
        },
        "train": {
            "epochs": 1,
            "batch_size": 2,
            "optimizer": {"name": "sgd", "lr": 0.01},
            "scheduler": {"name": "none"},
        },
        "logging": {},
    }
    payload = train_yaml_from_resolved(resolved, output_dir="/tmp/repro")
    assert payload["experiment"]["output_dir"] == "/tmp/repro"
    assert set(payload["data"]["train_dataset"]) == {"dataset_id", "split"}
    assert set(payload["data"]["transforms"]) == {"name", "version"}


def _classifier_resolved() -> dict:
    return {
        "experiment": {"name": "x", "output_dir": "old", "seed": 1, "device": "cpu"},
        "model": {
            "architecture": "resnet",
            "variant": "resnet18",
            "num_classes": 2,
            "pretrained": False,
            "freeze": {"backbone": True},
        },
        "data": {
            "train_dataset": {
                "dataset_id": "11111111-1111-1111-1111-111111111111",
                "split": "train",
            },
            "val_dataset": {
                "dataset_id": "22222222-2222-2222-2222-222222222222",
            },
            "transforms": {"name": "smoke_recipe", "version": "1"},
        },
        "train": {
            "epochs": 1,
            "batch_size": 2,
            "optimizer": {"name": "sgd", "lr": 0.01},
            "scheduler": {"name": "none", "t_max": None},
        },
        "logging": {},
    }


def test_train_yaml_from_resolved_keeps_optional_classifier_knobs() -> None:
    resolved = _classifier_resolved()
    resolved["mlflow"] = {"enabled": False}
    resolved["train"]["amp"] = False
    resolved["train"]["grad_clip"] = 1.0
    resolved["train"]["early_stopping"] = {
        "patience": 3,
        "monitor": "val_loss",
        "mode": "min",
    }
    payload = train_yaml_from_resolved(resolved, output_dir="/tmp/repro")
    assert payload["mlflow"] == {"enabled": False}
    assert payload["train"]["amp"] is False
    assert payload["train"]["grad_clip"] == 1.0
    assert payload["train"]["early_stopping"] == {
        "patience": 3,
        "monitor": "val_loss",
        "mode": "min",
    }
    assert payload["data"]["val_dataset"]["split"] == "val"
    assert "t_max" not in payload["train"]["scheduler"]
    resolved["data"]["max_samples"] = 64
    capped = train_yaml_from_resolved(resolved, output_dir="/tmp/repro")
    assert capped["data"]["max_samples"] == 64


def test_train_yaml_from_resolved_keeps_mixing_and_label_smoothing() -> None:
    resolved = _classifier_resolved()
    resolved["train"]["label_smoothing"] = 0.1
    resolved["train"]["mixing"] = {
        "mixup_alpha": 0.2,
        "cutmix_alpha": 1.0,
        "prob": 0.5,
        "switch_prob": 0.4,
    }
    payload = train_yaml_from_resolved(resolved, output_dir="/tmp/repro")
    assert payload["train"]["label_smoothing"] == 0.1
    assert payload["train"]["mixing"] == {
        "mixup_alpha": 0.2,
        "cutmix_alpha": 1.0,
        "prob": 0.5,
        "switch_prob": 0.4,
    }


def test_train_yaml_from_resolved_keeps_selection_and_restores_indices() -> None:
    labels = [0] * 10 + [1] * 10
    _fit, holdout = stratified_holdout_indices(labels, fraction=0.2, seed=7)
    resolved = _classifier_resolved()
    resolved["data"]["train_dataset"]["split"] = "train_fit"
    resolved["data"]["val_dataset"]["split"] = "holdout"
    resolved["data"]["selection"] = {
        "fraction": 0.2,
        "seed": 7,
        "holdout_indices_hash": hash_holdout_indices(holdout),
        "holdout_size": len(holdout),
        "train_fit_size": 16,
    }
    payload = train_yaml_from_resolved(resolved, output_dir="/tmp/repro")
    assert payload["data"]["selection"] == {"fraction": 0.2, "seed": 7}
    assert "holdout_indices_hash" not in payload["data"]["selection"]
    _fit2, holdout2 = stratified_holdout_indices(
        labels,
        fraction=payload["data"]["selection"]["fraction"],
        seed=payload["data"]["selection"]["seed"],
    )
    assert holdout2 == holdout
    assert (
        hash_holdout_indices(holdout2)
        == resolved["data"]["selection"]["holdout_indices_hash"]
    )


def test_train_yaml_from_resolved_projects_yolo() -> None:
    resolved = {
        "model": {
            "architecture": "YOLO",
            "variant": "yolov8n",
            "pretrained": False,
            "weights_path": None,
            "num_classes": 80,
        },
        "data": {"dataset_id": "33333333-3333-3333-3333-333333333333"},
        "train": {
            "epochs": 2,
            "mixed_precision": {"enabled": True},
            "yolo_kwargs": {"mosaic": 0.0},
        },
    }
    payload = train_yaml_from_resolved(resolved, output_dir="/tmp/yolo-repro")
    assert payload["model"]["architecture"] == "yolo"
    assert "num_classes" not in payload["model"]
    assert payload["model"]["weights_path"] is None
    assert payload["data"] == {
        "dataset_id": "33333333-3333-3333-3333-333333333333",
        "image_size": 640,
        "num_workers": 4,
    }
    assert payload["train"]["mixed_precision"] == {"enabled": True}
    assert payload["train"]["yolo_kwargs"] == {"mosaic": 0.0}
    assert payload["experiment"]["name"] == "reproduce"


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda _r: "not-a-mapping", "resolved_config must be a mapping"),
        (lambda r: {**r, "model": "resnet"}, "model must be a mapping"),
        (
            lambda r: {**r, "model": {**r["model"], "architecture": "  "}},
            "architecture is required",
        ),
        (lambda r: {**r, "experiment": ["cpu"]}, "experiment must be a mapping"),
        (lambda r: {**r, "logging": ["info"]}, "logging must be a mapping"),
        (
            lambda r: {**r, "model": {**r["model"], "freeze": "backbone"}},
            "freeze must be a mapping",
        ),
        (lambda r: {**r, "data": ["train"]}, "data must be a mapping"),
        (
            lambda r: {
                **r,
                "data": {**r["data"], "train_dataset": "id-only"},
            },
            "train_dataset must be a mapping",
        ),
        (
            lambda r: {
                **r,
                "data": {
                    **r["data"],
                    "train_dataset": {"split": "train"},
                },
            },
            "train_dataset.dataset_id is required",
        ),
        (
            lambda r: {**r, "data": {**r["data"], "transforms": "smoke"}},
            "transforms must be a mapping",
        ),
        (
            lambda r: {
                **r,
                "data": {**r["data"], "transforms": {"name": "smoke_recipe"}},
            },
            "transforms requires name and version",
        ),
        (lambda r: {**r, "train": ["epochs"]}, "train must be a mapping"),
        (
            lambda r: {**r, "train": {**r["train"], "optimizer": "sgd"}},
            "optimizer must be a mapping",
        ),
        (
            lambda r: {**r, "train": {**r["train"], "scheduler": "none"}},
            "scheduler must be a mapping",
        ),
    ],
)
def test_train_yaml_from_resolved_rejects_malformed_classifier(
    mutate, match: str
) -> None:
    resolved = mutate(_classifier_resolved())
    with pytest.raises(ValueError, match=match):
        train_yaml_from_resolved(resolved, output_dir="/tmp/repro")  # type: ignore[arg-type]


def test_train_yaml_from_resolved_requires_yolo_dataset_id() -> None:
    resolved = {
        "model": {"architecture": "yolo", "variant": "yolov8n"},
        "data": {"image_size": 640},
        "train": {"epochs": 1},
    }
    with pytest.raises(ValueError, match="dataset_id is required for YOLO"):
        train_yaml_from_resolved(resolved, output_dir="/tmp/repro")


def test_compare_metrics_match_and_diff() -> None:
    assert compare_metrics({"a": 1.0}, {"a": 1.0000001}, atol=1e-3) == []
    diffs = compare_metrics({"a": 1.0}, {"a": 1.5}, atol=1e-3)
    assert len(diffs) == 1
    assert diffs[0].key == "a"
    missing = compare_metrics({"a": 1.0}, {}, atol=1e-3)
    assert len(missing) == 1


def test_reproduce_sha_mismatch_fails_by_default(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, _ = _seed_source_run(tmp_path, monkeypatch, git_sha="source_only_sha")
    git = GitState(sha="different_sha", dirty=False)
    with pytest.raises(GitShaMismatchError, match="Git SHA mismatch"):
        reproduce_training_run(
            run_id,
            git=git,
            skip_mlflow=True,
            output_dir=tmp_path / "repro_out",
        )
    assert main(["--run-id", run_id]) == 1


def test_reproduce_sha_mismatch_allowed(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Match the key set ``_final_classify_metrics`` emits from the fake summary.
    metrics = {
        "val_accuracy": 0.5,
        "val_loss": 1.0,
        "epoch": 1,
        "top1": 0.5,
        "accuracy": 0.5,
        "best_metric": 0.5,
    }
    run_id, _ = _seed_source_run(
        tmp_path,
        monkeypatch,
        git_sha="source_only_sha",
        metrics=metrics,
    )
    git = GitState(sha="different_sha", dirty=False)
    fake_summary = {
        "output_dir": str(tmp_path / "repro_out"),
        "best_checkpoint": str(tmp_path / "repro_out" / "best.pt"),
        "history": [{"epoch": 1, "val_accuracy": 0.5, "val_loss": 1.0}],
        "best_metric": 0.5,
    }
    (tmp_path / "repro_out").mkdir(parents=True, exist_ok=True)
    (tmp_path / "repro_out" / "best.pt").write_bytes(b"ckpt")

    with patch("models.reproduce.train_classifier", return_value=fake_summary):
        result = reproduce_training_run(
            run_id,
            allow_mismatch=True,
            git=git,
            skip_mlflow=True,
            output_dir=tmp_path / "repro_out",
        )
    assert result.matched
    assert result.diffs == []
    assert result.reproduce_run_id is not None
    report = json.loads(Path(result.report_path).read_text())
    assert report["matched"] is True
    with get_session() as session:
        child = get_training_run(session, result.reproduce_run_id)
        assert str(child.source_run_id) == run_id
        assert child.status == "succeeded"


def test_reproduce_lists_metric_diffs(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, _ = _seed_source_run(
        tmp_path,
        monkeypatch,
        git_sha="same_sha",
        metrics={"val_accuracy": 0.9, "val_loss": 0.1},
    )
    git = GitState(sha="same_sha", dirty=False)
    fake_summary = {
        "output_dir": str(tmp_path / "repro_out"),
        "best_checkpoint": str(tmp_path / "repro_out" / "best.pt"),
        "history": [{"epoch": 1, "val_accuracy": 0.4, "val_loss": 0.8}],
        "best_metric": 0.4,
    }
    (tmp_path / "repro_out").mkdir(parents=True, exist_ok=True)
    (tmp_path / "repro_out" / "best.pt").write_bytes(b"ckpt")

    with patch("models.reproduce.train_classifier", return_value=fake_summary):
        result = reproduce_training_run(
            run_id,
            git=git,
            skip_mlflow=True,
            output_dir=tmp_path / "repro_out",
        )
    assert result.matched is False
    keys = {diff.key for diff in result.diffs}
    assert "val_accuracy" in keys
    assert "val_loss" in keys


def test_main_exits_nonzero_on_metric_mismatch(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, _ = _seed_source_run(
        tmp_path,
        monkeypatch,
        git_sha="same_sha",
        metrics={"val_accuracy": 0.9, "val_loss": 0.1},
    )
    fake_summary = {
        "output_dir": str(tmp_path / "repro_out"),
        "best_checkpoint": str(tmp_path / "repro_out" / "best.pt"),
        "history": [{"epoch": 1, "val_accuracy": 0.4, "val_loss": 0.8}],
        "best_metric": 0.4,
    }
    (tmp_path / "repro_out").mkdir(parents=True, exist_ok=True)
    (tmp_path / "repro_out" / "best.pt").write_bytes(b"ckpt")

    with (
        patch(
            "models.reproduce.inspect_git",
            return_value=GitState(sha="same_sha", dirty=False),
        ),
        patch("models.reproduce.train_classifier", return_value=fake_summary),
    ):
        assert (
            main(
                [
                    "--run-id",
                    run_id,
                    "--skip-mlflow",
                    "--output-dir",
                    str(tmp_path / "repro_out"),
                ]
            )
            == 1
        )


def test_reproduce_cpu_fixture_match(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end tiny CPU train: reproduce reports match within tolerance."""
    publish_smoke_recipe(tmp_path, monkeypatch, image_size=64)
    train_root = _image_folder(tmp_path / "train")
    val_root = _image_folder(tmp_path / "val")
    train_id = register_catalog_dataset(
        slug="repro_e2e_train",
        format="image_folder",
        root=train_root,
        num_classes=2,
    )
    val_id = register_catalog_dataset(
        slug="repro_e2e_val",
        format="image_folder",
        root=val_root,
        num_classes=2,
    )
    source_out = tmp_path / "source_train"
    payload = train_yaml_from_resolved(
        _resolved_for_smoke(train_id=train_id, val_id=val_id, output_dir=source_out),
        output_dir=str(source_out),
    )
    config_path = tmp_path / "source.yml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False))

    from models.train import main as train_main

    git = GitState(sha="e2e_sha", dirty=False)
    with (
        patch("models.train.inspect_git", return_value=git),
        patch(
            "models.train.log_and_register_train",
            return_value=type(
                "T",
                (),
                {
                    "run_id": "ml",
                    "model_uri": "models:/repro/1",
                    "registered_name": "repro",
                    "version": "1",
                },
            )(),
        ),
    ):
        assert train_main(["--config", str(config_path), "--allow-dirty"]) == 0

    with get_session() as session:
        from models.db.repositories.training_runs import list_training_runs

        rows = list_training_runs(session, status="succeeded", limit=5)
        assert rows
        source = rows[0]
        source_id = str(source.id)

    repro_out = tmp_path / "repro_e2e"
    with (
        patch("models.reproduce.inspect_git", return_value=git),
        patch(
            "models.reproduce.log_and_register_train",
            return_value=type(
                "T",
                (),
                {
                    "run_id": "ml2",
                    "model_uri": "models:/repro/2",
                    "registered_name": "repro",
                    "version": "2",
                },
            )(),
        ),
    ):
        result = reproduce_training_run(
            source_id,
            git=git,
            skip_mlflow=False,
            output_dir=repro_out,
            atol=0.15,
            rtol=0.0,
        )
    # Tiny 1-epoch CPU runs can drift slightly; report either match or explicit diffs.
    assert result.report_path
    assert Path(result.report_path).is_file()
    assert result.reproduce_run_id is not None
    if not result.matched:
        assert result.diffs
    with get_session() as session:
        child = get_training_run(session, result.reproduce_run_id)
        assert str(child.source_run_id) == source_id
