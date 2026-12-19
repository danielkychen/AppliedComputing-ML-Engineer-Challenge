"""Integration tests for A/B pipeline + optional promote."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from mlflow import MlflowClient
from PIL import Image

from models.ab_test import main as ab_main
from models.architectures.efficientnet import EfficientNetModel
from models.db.catalog_models import register_trained_model
from models.db.repositories.models import set_alias as catalog_set_alias
from models.db.resolve_model import resolve_model
from models.db.session import get_session
from models.mlflow_tracking.client import configure_mlflow, log_artifact, start_run
from models.mlflow_tracking.lineage import (
    ALIAS_CHALLENGER,
    ALIAS_PRODUCTION_READY,
    CHECKPOINT_ARTIFACT_PATH,
    STAGE_AB_TEST,
)
from models.mlflow_tracking.registry import register_checkpoint
from models.mlflow_tracking.search import search_runs_by_stage
from models.validation.ab import ABDecision
from models.validation.ab_config import load_ab_test_config
from models.validation.ab_pipeline import run_ab_test
from models.validation.metrics import MAP50_95, TOP1
from tests.models.conftest import register_folder_dataset, register_yolo_dataset


def _write_image_folder(root: Path, *, n_per_class: int = 4) -> Path:
    for cls_i, cls in enumerate(("class0", "class1")):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n_per_class):
            color = (20 + cls_i * 90, 30, 40 + i * 5)
            Image.new("RGB", (64, 64), color=color).save(d / f"{i}.png")
    return root


def _register_ckpt(tmp_path: Path, name: str) -> tuple[str, Path]:
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=2,
        pretrained=False,
        device="cpu",
    )
    ckpt = tmp_path / f"{name}.pt"
    model.save(str(ckpt))
    with start_run(run_name=f"train_{name}", tags={"stage": "train"}) as run:
        log_artifact(ckpt, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        run_id = run.info.run_id
    uri = register_checkpoint(name=name, run_id=run_id).model_uri
    return uri, ckpt


@pytest.fixture
def ab_setup(tmp_path: Path, mlflow_env: Path, catalog_db: Path):
    configure_mlflow()
    data_root = _write_image_folder(tmp_path / "images")
    from tests.models.conftest import register_folder_dataset

    dataset_id = register_folder_dataset(data_root, "ab_mlflow_folder")
    # Two versions under the same registered name.
    uri_v1, ckpt1 = _register_ckpt(tmp_path, "ab_demo")
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=2,
        pretrained=False,
        device="cpu",
    )
    ckpt2 = tmp_path / "v2.pt"
    model.save(str(ckpt2))
    with start_run(run_name="train_v2", tags={"stage": "train"}) as run:
        log_artifact(ckpt2, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        run_id = run.info.run_id
    registered_v2 = register_checkpoint(name="ab_demo", run_id=run_id)
    uri_v2 = registered_v2.model_uri

    row1 = register_trained_model(
        name="ab_demo",
        model_type="classification",
        artifact_uri=str(ckpt1),
        architecture="efficientnet",
        variant="efficientnet_b0",
    )
    row2 = register_trained_model(
        name="ab_demo",
        model_type="classification",
        artifact_uri=str(ckpt2),
        architecture="efficientnet",
        variant="efficientnet_b0",
    )
    assert row1 and row2
    from models.db.catalog_models import attach_mlflow_mirror

    attach_mlflow_mirror(
        row1.id,
        mlflow_model_uri=uri_v1,
        registry_version="1",
    )
    attach_mlflow_mirror(
        row2.id,
        mlflow_model_uri=uri_v2,
        registry_version="2",
    )
    with get_session() as session:
        catalog_set_alias(session, row1.id, ALIAS_PRODUCTION_READY)
        catalog_set_alias(session, row2.id, ALIAS_CHALLENGER)

    def write_cfg(*, promote: bool = False) -> Path:
        path = tmp_path / f"ab_{promote}.yml"
        path.write_text(
            yaml.dump(
                {
                    "experiment": {
                        "name": "ab_demo_test",
                        "output_dir": str(tmp_path / f"out_{promote}"),
                        "device": "cpu",
                    },
                    "model": {
                        "architecture": "efficientnet",
                        "variant": "efficientnet_b0",
                        "num_classes": 2,
                    },
                    "baseline": {"mlflow_model_uri": uri_v1},
                    "candidate": {"mlflow_model_uri": uri_v2},
                    "eval": {
                        "dataset": {"dataset_id": dataset_id, "split": "val"},
                        "transforms": {
                            "name": "imagenet_classify",
                            "version": "1",
                        },
                        "image_size": 64,
                        "batch_size": 4,
                        "num_workers": 0,
                        "max_batches": 2,
                    },
                    "gates": {"min_top1": 0.0},
                    "alpha": 0.05,
                    "bootstrap_resamples": 20,
                    "promote": promote,
                }
            )
        )
        return path

    return {
        "write_cfg": write_cfg,
        "uri_v1": uri_v1,
        "uri_v2": uri_v2,
        "row1_id": str(row1.id),
        "row2_id": str(row2.id),
    }


def test_load_ab_config_shared_name(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    from tests.models.conftest import register_folder_dataset

    dataset_id = register_folder_dataset(data_root, "ab_shared")
    path = tmp_path / "ab.yml"
    path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_name": "shared",
                },
                "baseline": {},
                "candidate": {},
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                },
            }
        )
    )
    cfg = load_ab_test_config(path)
    assert cfg.baseline.mlflow_model_name == "shared"
    assert cfg.baseline.mlflow_model_alias == "production_ready"
    assert cfg.candidate.mlflow_model_alias == "challenger"
    assert cfg.promote is False


def test_load_ab_config_shared_name_with_versions(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    from tests.models.conftest import register_folder_dataset

    dataset_id = register_folder_dataset(data_root, "ab_versions")
    path = tmp_path / "ab_versions.yml"
    path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_name": "shared",
                },
                "baseline": {"mlflow_model_version": 1},
                "candidate": {"mlflow_model_version": 2},
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                },
            }
        )
    )
    cfg = load_ab_test_config(path)
    assert cfg.baseline.mlflow_model_name == "shared"
    assert cfg.baseline.mlflow_model_version == "1"
    assert cfg.baseline.mlflow_model_alias is None
    assert cfg.candidate.mlflow_model_version == "2"
    assert cfg.candidate.mlflow_model_alias is None


def test_ab_pipeline_smoke(ab_setup, mlflow_env, catalog_db):
    cfg = load_ab_test_config(ab_setup["write_cfg"](promote=False))
    summary = run_ab_test(cfg)
    assert summary["mlflow_run_id"]
    assert "challenger_wins" in summary
    assert (Path(cfg.experiment.output_dir) / "ab_test_report.json").exists()
    runs = search_runs_by_stage(STAGE_AB_TEST)
    assert runs
    assert runs[0].tags["stage"] == "ab_test"
    assert "baseline_model_uri" in runs[0].tags
    assert "candidate_model_uri" in runs[0].tags


def test_detection_ab_win_no_win_and_promote_requires_evaluation(
    tmp_path: Path, mlflow_env: Path, catalog_db: Path
):
    """Detection A/B uses paired per-image AP@0.5; promote still needs eval."""
    from models.db.repositories.evaluations import EvaluationRequiredError
    from models.validation.metrics import MAP50_95
    from tests.models.conftest import record_passing_evaluation, register_yolo_dataset

    configure_mlflow()
    data_root = tmp_path / "yolo_ds"
    images = data_root / "images"
    labels = data_root / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for i in range(4):
        Image.new("RGB", (64, 64), color=(i * 40, 10, 20)).save(images / f"{i:04d}.jpg")
        # One GT box covering most of the frame.
        labels.joinpath(f"{i:04d}.txt").write_text("0 0.5 0.5 0.8 0.8\n")
    (data_root / "data.yaml").write_text(
        "path: .\ntrain: images\nval: images\nnames: {0: obj}\n"
    )
    dataset_id = register_yolo_dataset(data_root, "ab_det_ds")

    base_ckpt = tmp_path / "base.pt"
    cand_ckpt = tmp_path / "cand.pt"
    base_ckpt.write_bytes(b"base")
    cand_ckpt.write_bytes(b"cand")
    with start_run(run_name="det_base", tags={"stage": "train"}) as run:
        log_artifact(base_ckpt, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        base_run = run.info.run_id
    with start_run(run_name="det_cand", tags={"stage": "train"}) as run:
        log_artifact(cand_ckpt, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        cand_run = run.info.run_id
    uri_base = register_checkpoint(name="ab_det", run_id=base_run).model_uri
    uri_cand = register_checkpoint(name="ab_det", run_id=cand_run).model_uri

    row_base = register_trained_model(
        name="ab_det",
        model_type="object_detection",
        artifact_uri=str(base_ckpt),
        architecture="yolo",
        variant="yolov8n",
    )
    row_cand = register_trained_model(
        name="ab_det",
        model_type="object_detection",
        artifact_uri=str(cand_ckpt),
        architecture="yolo",
        variant="yolov8n",
    )
    assert row_base and row_cand
    from models.db.catalog_models import attach_mlflow_mirror

    attach_mlflow_mirror(row_base.id, mlflow_model_uri=uri_base, registry_version="1")
    attach_mlflow_mirror(row_cand.id, mlflow_model_uri=uri_cand, registry_version="2")
    with get_session() as session:
        catalog_set_alias(session, row_base.id, ALIAS_PRODUCTION_READY)
        catalog_set_alias(session, row_cand.id, ALIAS_CHALLENGER)

    cfg_path = tmp_path / "det_ab.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "ab_det_test",
                    "output_dir": str(tmp_path / "det_out"),
                    "device": "cpu",
                },
                "model": {
                    "architecture": "yolo",
                    "variant": "yolov8n",
                    "mlflow_model_name": "ab_det",
                },
                "baseline": {"mlflow_model_uri": uri_base},
                "candidate": {"mlflow_model_uri": uri_cand},
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "image_size": 64,
                    "batch_size": 2,
                    "num_workers": 0,
                    "max_batches": 2,
                },
                "gates": {"min_map50_95": 0.0},
                "alpha": 0.05,
                "bootstrap_resamples": 50,
                "promote": True,
            }
        )
    )
    cfg = load_ab_test_config(cfg_path)

    base_metrics = {MAP50_95: 0.2, "map50": 0.3, "precision": 0.4, "recall": 0.4}
    cand_metrics = {MAP50_95: 0.55, "map50": 0.6, "precision": 0.5, "recall": 0.5}
    base_scores = np.array([0.1, 0.2, 0.15, 0.25])
    cand_win_scores = np.array([0.8, 0.85, 0.9, 0.95])
    cand_tie_scores = base_scores.copy()

    def _fake_detect_side_effects(*, win: bool):
        def _fake_eval(_config, _weights):
            path = str(_weights)
            return cand_metrics if path.endswith("cand.pt") else base_metrics

        def _fake_scores(weights_path, **_kwargs):
            path = str(weights_path)
            if path.endswith("cand.pt"):
                return cand_win_scores if win else cand_tie_scores
            return base_scores

        return _fake_eval, _fake_scores

    # No-win: identical per-image scores → pvalue 1.0, no promote.
    fake_eval, fake_scores = _fake_detect_side_effects(win=False)
    with (
        patch(
            "models.validation.ab_pipeline.evaluate_pytorch_detector",
            side_effect=fake_eval,
        ),
        patch(
            "models.validation.ab_pipeline.collect_per_image_ap50",
            side_effect=fake_scores,
        ),
    ):
        lose_summary = run_ab_test(cfg)
    assert lose_summary["pvalue_primary"] == 1.0
    assert lose_summary["challenger_wins"] is False
    assert lose_summary["promoted"] is False
    assert lose_summary["per_image_ap50"]["method"] == "paired_bootstrap_per_image_ap50"

    # Win without evaluation → blocked (PR 7 gate).
    fake_eval, fake_scores = _fake_detect_side_effects(win=True)
    with (
        patch(
            "models.validation.ab_pipeline.evaluate_pytorch_detector",
            side_effect=fake_eval,
        ),
        patch(
            "models.validation.ab_pipeline.collect_per_image_ap50",
            side_effect=fake_scores,
        ),
    ):
        with pytest.raises(EvaluationRequiredError, match="passing evaluation"):
            run_ab_test(cfg)

    # Win + passing evaluation → promote.
    record_passing_evaluation(str(row_cand.id), dataset_id=dataset_id)
    with (
        patch(
            "models.validation.ab_pipeline.evaluate_pytorch_detector",
            side_effect=fake_eval,
        ),
        patch(
            "models.validation.ab_pipeline.collect_per_image_ap50",
            side_effect=fake_scores,
        ),
    ):
        win_summary = run_ab_test(cfg)
    assert win_summary["pvalue_primary"] < 0.05
    assert win_summary["challenger_wins"] is True
    assert win_summary["promoted"] is True
    winner = resolve_model(name="ab_det", alias="production_ready")
    assert winner.model_id == str(row_cand.id)


def test_ab_promote_requires_passing_evaluation(ab_setup, mlflow_env, catalog_db):
    from models.db.repositories.evaluations import EvaluationRequiredError

    win = ABDecision(
        challenger_wins=True,
        primary_metric="top1",
        baseline_primary=0.1,
        candidate_primary=0.9,
        delta_primary=0.8,
        pvalue_primary=0.001,
        alpha=0.05,
        gates_passed=True,
    )
    cfg = load_ab_test_config(ab_setup["write_cfg"](promote=True))
    with patch(
        "models.validation.ab_pipeline.decide_winner",
        return_value=win,
    ):
        with pytest.raises(EvaluationRequiredError, match="passing evaluation"):
            run_ab_test(cfg)


def test_ab_promote_moves_production_ready(ab_setup, mlflow_env, catalog_db):
    from tests.models.conftest import record_passing_evaluation

    record_passing_evaluation(ab_setup["row2_id"])
    win = ABDecision(
        challenger_wins=True,
        primary_metric="top1",
        baseline_primary=0.1,
        candidate_primary=0.9,
        delta_primary=0.8,
        pvalue_primary=0.001,
        alpha=0.05,
        gates_passed=True,
    )
    cfg = load_ab_test_config(ab_setup["write_cfg"](promote=True))
    with patch(
        "models.validation.ab_pipeline.decide_winner",
        return_value=win,
    ):
        summary = run_ab_test(cfg)
    assert summary["promoted"] is True
    assert summary["production_ready_uri"] == "catalog:ab_demo/production_ready"
    winner = resolve_model(name="ab_demo", alias="production_ready")
    assert winner.model_id == ab_setup["row2_id"]
    with pytest.raises(FileNotFoundError):
        resolve_model(name="ab_demo", alias="challenger")

    client = MlflowClient()
    run = client.get_run(summary["mlflow_run_id"])
    assert run.data.metrics.get("promoted") == 1.0
    report = json.loads(
        (Path(cfg.experiment.output_dir) / "ab_test_report.json").read_text()
    )
    assert report["promoted"] is True
    assert report["production_ready_uri"] == "catalog:ab_demo/production_ready"


def test_ab_no_promote_when_loses(ab_setup, mlflow_env, catalog_db):
    lose = ABDecision(
        challenger_wins=False,
        primary_metric="top1",
        baseline_primary=0.9,
        candidate_primary=0.1,
        delta_primary=-0.8,
        pvalue_primary=1.0,
        alpha=0.05,
        gates_passed=True,
        reasons=["no improve"],
    )
    with patch(
        "models.validation.ab_pipeline.decide_winner",
        return_value=lose,
    ):
        summary = run_ab_test(load_ab_test_config(ab_setup["write_cfg"](promote=True)))
    assert summary["promoted"] is False
    winner = resolve_model(name="ab_demo", alias="production_ready")
    assert winner.model_id == ab_setup["row1_id"]


def test_ab_cli_exit_codes(ab_setup, mlflow_env, catalog_db):
    lose = ABDecision(
        challenger_wins=False,
        primary_metric="top1",
        baseline_primary=0.5,
        candidate_primary=0.4,
        delta_primary=-0.1,
        pvalue_primary=1.0,
        alpha=0.05,
        gates_passed=True,
        reasons=["x"],
    )
    with patch("models.validation.ab_pipeline.decide_winner", return_value=lose):
        code = ab_main(
            [
                "--config",
                str(ab_setup["write_cfg"](promote=False)),
                "--allow-dirty",
            ]
        )
    assert code == 1


def _write_ab_images(root: Path) -> Path:
    for cls in ("a", "b"):
        d = root / cls
        d.mkdir(parents=True)
        Image.new("RGB", (32, 32), color=(10, 20, 30)).save(d / "0.png")
    return root


def test_num_workers_zero_preserved_in_ab(tmp_path: Path, catalog_db: Path):
    data_root = _write_ab_images(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "workers_folder")
    ab_path = tmp_path / "ab.yml"
    ab_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "a", "output_dir": str(tmp_path / "ao")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                },
                "baseline": {"mlflow_model_uri": "models:/x/1"},
                "candidate": {"mlflow_model_uri": "models:/x/2"},
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "num_workers": 0,
                },
            }
        )
    )
    assert load_ab_test_config(ab_path).eval.num_workers == 0


def test_ab_cli_promoted_and_challenger_wins(tmp_path: Path, catalog_db: Path):
    data_root = _write_ab_images(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "ab_cli_folder")
    cfg = tmp_path / "ab.yml"
    cfg.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                },
                "baseline": {"mlflow_model_uri": "models:/x/1"},
                "candidate": {"mlflow_model_uri": "models:/x/2"},
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "num_workers": 0,
                },
            }
        )
    )
    with patch(
        "models.ab_test.run_ab_test",
        return_value={
            "promoted": True,
            "production_ready_uri": "catalog:x/production_ready",
            "challenger_wins": True,
            "decision": {"reasons": []},
        },
    ):
        assert ab_main(["--config", str(cfg), "--allow-dirty"]) == 0

    with patch(
        "models.ab_test.run_ab_test",
        return_value={
            "promoted": False,
            "challenger_wins": True,
            "decision": {"reasons": []},
        },
    ):
        assert ab_main(["--config", str(cfg), "--allow-dirty"]) == 0


def test_ab_detect_config_and_pipeline_mocked(tmp_path: Path, catalog_db: Path):
    from models.mlflow_tracking.resolve import ResolvedCheckpoint
    from models.validation.ab_pipeline import run_ab_test as run_ab

    yolo_root = tmp_path / "yolo_ds"
    yolo_root.mkdir()
    data_yaml = yolo_root / "data.yaml"
    data_yaml.write_text("names: {0: a}\n")
    dataset_id = register_yolo_dataset(yolo_root, "ab_yolo")
    cfg_path = tmp_path / "ab_det.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "det_ab",
                    "output_dir": str(tmp_path / "out"),
                    "device": "cpu",
                },
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "baseline": {"mlflow_model_uri": "models:/y/1"},
                "candidate": {"mlflow_model_uri": "models:/y/2"},
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "num_workers": 0,
                },
                "promote": False,
            }
        )
    )
    config = load_ab_test_config(cfg_path)
    assert config.is_detection
    assert config.eval.num_workers == 0

    base = ResolvedCheckpoint(
        weights_path=str(tmp_path / "b.pt"),
        source="mlflow",
        model_uri="models:/y/1",
        registered_name="y",
        version="1",
        source_run_id="s1",
    )
    cand = ResolvedCheckpoint(
        weights_path=str(tmp_path / "c.pt"),
        source="mlflow",
        model_uri="models:/y/2",
        registered_name="y",
        version="2",
        source_run_id="s2",
    )
    (tmp_path / "b.pt").write_bytes(b"b")
    (tmp_path / "c.pt").write_bytes(b"c")

    metrics = {
        MAP50_95: 0.4,
        "map50": 0.5,
        "precision": 0.5,
        "recall": 0.5,
    }
    # Identical per-image scores → paired bootstrap p-value is 1.0 (no win).
    tie_scores = np.array([0.2, 0.3, 0.25, 0.35])
    with (
        patch(
            "models.validation.ab_pipeline.resolve_optimize_checkpoint",
            side_effect=[base, cand],
        ),
        patch(
            "models.validation.ab_pipeline.evaluate_pytorch_detector",
            return_value=metrics,
        ),
        patch(
            "models.validation.ab_pipeline.collect_per_image_ap50",
            return_value=tie_scores,
        ),
        patch(
            "models.validation.ab_pipeline.log_ab_test_run",
            return_value=SimpleNamespace(run_id="ab1"),
        ),
    ):
        summary = run_ab(config)

    assert summary["mlflow_run_id"] == "ab1"
    assert summary["challenger_wins"] is False
    assert summary["pvalue_primary"] == 1.0
    assert summary["per_image_ap50"]["method"] == "paired_bootstrap_per_image_ap50"


def test_ab_promotes_with_model_id_only(
    tmp_path: Path, mlflow_env: Path, catalog_db: Path
):
    from models.db.catalog_models import PromoteResult
    from models.mlflow_tracking.resolve import ResolvedCheckpoint
    from models.validation.ab import ABDecision
    from models.validation.ab_pipeline import run_ab_test as run_ab

    data_root = _write_ab_images(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "ab_promote_folder")
    cfg_path = tmp_path / "ab_mid.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "cls_ab",
                    "output_dir": str(tmp_path / "out"),
                    "device": "cpu",
                },
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                },
                "baseline": {"mlflow_model_uri": "models:/y/1"},
                "candidate": {"model_id": "33333333-3333-3333-3333-333333333333"},
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "num_workers": 0,
                },
                "promote": True,
            }
        )
    )
    config = load_ab_test_config(cfg_path)
    model_id = "33333333-3333-3333-3333-333333333333"
    base = ResolvedCheckpoint(
        weights_path=str(tmp_path / "b.pt"),
        source="mlflow",
        model_uri="models:/y/1",
        registered_name="y",
        version="1",
        source_run_id="s1",
    )
    cand = ResolvedCheckpoint(
        weights_path=str(tmp_path / "c.pt"),
        source="catalog",
        model_uri="catalog:y/33333333",
        registered_name="y",
        version=None,
        source_run_id=None,
        model_id=model_id,
    )
    (tmp_path / "b.pt").write_bytes(b"b")
    (tmp_path / "c.pt").write_bytes(b"c")
    decision = ABDecision(
        challenger_wins=True,
        primary_metric=TOP1,
        baseline_primary=0.3,
        candidate_primary=0.9,
        delta_primary=0.6,
        pvalue_primary=0.01,
        alpha=0.05,
        gates_passed=True,
        gate_failures=[],
        reasons=["ok"],
    )
    scored = {
        "baseline_metrics": {TOP1: 0.3, "top5": 0.5, "macro_f1": 0.3},
        "candidate_metrics": {TOP1: 0.9, "top5": 0.95, "macro_f1": 0.9},
        "mcnemar": None,
        "macro_f1_bootstrap": None,
        "decision": decision,
        "pvalue_primary": 0.01,
        "primary_metric": TOP1,
    }
    promoted = PromoteResult(model_id=model_id, name="y", alias="production_ready")

    with (
        patch(
            "models.validation.ab_pipeline.resolve_optimize_checkpoint",
            side_effect=[base, cand],
        ),
        patch(
            "models.validation.ab_pipeline._run_classify_ab",
            return_value=scored,
        ),
        patch(
            "models.validation.ab_pipeline.log_ab_test_run",
            return_value=SimpleNamespace(run_id="ab2"),
        ),
        patch(
            "models.db.catalog_models.promote_production_ready",
            return_value=promoted,
        ) as promote_mock,
    ):
        summary = run_ab(config)

    assert summary["promoted"] is True
    assert summary["model_id"] == model_id
    promote_mock.assert_called_once()
    assert promote_mock.call_args.kwargs["model_id"] == model_id
