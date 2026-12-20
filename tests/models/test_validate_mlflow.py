"""Integration tests for validate release gate + Postgres production_ready."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from PIL import Image

from models.architectures.efficientnet import EfficientNetModel
from models.db.catalog_models import register_trained_model
from models.db.repositories.models import ModelNotFoundError, get_model_by_name_alias
from models.db.resolve_model import resolve_model
from models.db.session import get_session
from models.mlflow_tracking.client import configure_mlflow, log_artifact, start_run
from models.mlflow_tracking.lineage import (
    CHECKPOINT_ARTIFACT_PATH,
    STAGE_VALIDATE,
)
from models.mlflow_tracking.registry import register_checkpoint
from models.mlflow_tracking.search import search_runs_by_stage
from models.training.config import DatasetSpec
from models.validate import main as validate_main
from models.validation.config import (
    ClassifyValidateConfig,
    DetectValidateConfig,
    ValidateEvalConfig,
    ValidateExperimentConfig,
    ValidateModelConfig,
    load_validate_config,
)
from models.validation.gates import GateThresholds
from models.validation.metrics import MAP50_95, SIZE_MB, TOP1
from models.validation.pipeline import _run_classify, run_validate
from tests.models.conftest import register_folder_dataset


def _write_image_folder(root: Path, *, n_per_class: int = 4) -> Path:
    for cls_i, cls in enumerate(("class0", "class1")):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n_per_class):
            color = (30 + cls_i * 80, 40, 50 + i * 10)
            Image.new("RGB", (64, 64), color=color).save(d / f"{i}.png")
    return root


@pytest.fixture
def tiny_validate_setup(tmp_path: Path, mlflow_env: Path, catalog_db: Path):
    """Register a tiny EfficientNet in MLflow + Postgres catalog."""
    configure_mlflow()
    data_root = _write_image_folder(tmp_path / "images")
    from tests.models.conftest import register_folder_dataset

    dataset_id = register_folder_dataset(data_root, "val_mlflow_folder")
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=2,
        pretrained=False,
        device="cpu",
    )
    ckpt = tmp_path / "best.pt"
    model.save(str(ckpt))

    with start_run(run_name="val_src", tags={"stage": "train"}) as run:
        log_artifact(ckpt, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        run_id = run.info.run_id
    registered = register_checkpoint(name="val_eff_demo", run_id=run_id)
    row = register_trained_model(
        name="val_eff_demo",
        model_type="classification",
        artifact_uri=str(ckpt),
        architecture="efficientnet",
        variant="efficientnet_b0",
        metrics={"val_accuracy": 0.5},
    )
    assert row is not None
    from models.db.catalog_models import attach_mlflow_mirror

    attach_mlflow_mirror(
        row.id,
        mlflow_run_id=run_id,
        mlflow_model_uri=registered.model_uri,
        registry_version=registered.version,
    )

    def _write_cfg(*, min_top1: float, promote: bool = True) -> Path:
        path = tmp_path / f"validate_{min_top1}.yml"
        path.write_text(
            yaml.dump(
                {
                    "experiment": {
                        "name": "val_eff_demo_validate",
                        "output_dir": str(tmp_path / f"out_{min_top1}"),
                        "device": "cpu",
                    },
                    "model": {
                        "architecture": "efficientnet",
                        "variant": "efficientnet_b0",
                        "num_classes": 2,
                        "mlflow_model_uri": registered.model_uri,
                    },
                    "artifacts": ["pytorch"],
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
                    "gates": {"min_top1": min_top1},
                    "promote_production_ready": promote,
                }
            )
        )
        return path

    return {
        "model_uri": registered.model_uri,
        "write_cfg": _write_cfg,
        "name": "val_eff_demo",
        "ckpt": ckpt,
    }


def test_validate_pass_sets_production_ready(
    tiny_validate_setup, mlflow_env, catalog_db
):
    cfg_path = tiny_validate_setup["write_cfg"](min_top1=0.0)
    config = load_validate_config(cfg_path)
    summary = run_validate(config)
    assert summary["validation_passed"] == 1
    assert summary["evaluation_id"]
    assert summary["production_ready_uri"] == "catalog:val_eff_demo/production_ready"
    assert summary["alias"] == "production_ready"
    out = Path(config.experiment.output_dir)
    assert (out / "validation_metrics.json").exists()
    assert (out / "score_histogram.json").exists()
    assert (out / "pca.npz").exists()
    assert (out / "reference_embeddings.npy").exists()
    assert (out / "embedding_psi_bins.json").exists()
    assert (out / "cluster_centers.npy").exists()

    resolved = resolve_model(name="val_eff_demo", alias="production_ready")
    assert resolved.model_id == summary["model_id"]

    runs = search_runs_by_stage(STAGE_VALIDATE)
    assert runs
    assert runs[0].metrics.get("validation_passed") == 1.0
    assert "top1" in runs[0].metrics
    assert runs[0].params.get("max_batches") == "2"


def test_validate_fail_does_not_set_production_ready(
    tiny_validate_setup, mlflow_env, catalog_db
):
    cfg_path = tiny_validate_setup["write_cfg"](min_top1=0.999)
    config = load_validate_config(cfg_path)
    summary = run_validate(config)
    assert summary["validation_passed"] == 0
    assert summary["evaluation_id"]
    assert "production_ready_uri" not in summary
    assert summary["gates"]["failures"]

    with get_session() as session:
        with pytest.raises(ModelNotFoundError):
            get_model_by_name_alias(session, "val_eff_demo", "production_ready")

    runs = search_runs_by_stage(STAGE_VALIDATE)
    assert runs[0].metrics.get("validation_passed") == 0.0


def test_validate_cli_exit_codes(tiny_validate_setup, mlflow_env, catalog_db):
    pass_cfg = tiny_validate_setup["write_cfg"](min_top1=0.0)
    fail_cfg = tiny_validate_setup["write_cfg"](min_top1=0.999)
    assert validate_main(["--config", str(pass_cfg), "--allow-dirty"]) == 0
    assert validate_main(["--config", str(fail_cfg), "--allow-dirty"]) == 1


def test_validate_promote_disabled_skips_alias(
    tiny_validate_setup, mlflow_env, catalog_db
):
    cfg_path = tiny_validate_setup["write_cfg"](min_top1=0.0, promote=False)
    summary = run_validate(load_validate_config(cfg_path))
    assert summary["validation_passed"] == 1
    assert "production_ready_uri" not in summary
    with pytest.raises(FileNotFoundError):
        resolve_model(name="val_eff_demo", alias="production_ready")


def test_run_classify_export_scoring(tmp_path: Path):
    config = ClassifyValidateConfig(
        experiment=ValidateExperimentConfig(
            name="c", output_dir=str(tmp_path), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=2,
            mlflow_model_uri="models:/c/1",
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=str(tmp_path), split="val"),
            num_workers=0,
        ),
        artifacts=["pytorch", "onnx"],
    )
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"pt")
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"onnx")
    optimize_run = SimpleNamespace(
        run_id="opt1",
        metrics={f"model_onnx__{SIZE_MB}": 2.0, "model_onnx__latency_ms_cpu": 5.0},
    )

    with (
        patch(
            "models.validation.pipeline.build_eval_loader",
            return_value=MagicMock(),
        ),
        patch(
            "models.validation.pipeline.load_classifier_from_checkpoint",
            return_value=MagicMock(),
        ),
        patch(
            "models.validation.pipeline.collect_pytorch_logits_and_embeddings",
            return_value=(MagicMock(), MagicMock(), None),
        ),
        patch(
            "models.validation.pipeline.compute_classification_metrics",
            return_value={TOP1: 0.8, "macro_f1": 0.7},
        ),
        patch(
            "models.validation.pipeline.evaluate_onnx_classifier",
            return_value={TOP1: 0.75, "macro_f1": 0.65},
        ),
        patch(
            "models.validation.pipeline.find_optimize_run_for_model",
            return_value=optimize_run,
        ),
        patch(
            "models.validation.pipeline.download_export_artifact",
            return_value=onnx_file,
        ),
    ):
        metrics, drops, runtime, _embeddings = _run_classify(
            config,
            weights,
            model_uri="models:/c/1",
            settings=None,
            work_dir=tmp_path / "work",
        )

    assert set(metrics) == {"pytorch", "onnx"}
    assert drops["top1_drop"] == pytest.approx(0.05)
    assert runtime[SIZE_MB] == 2.0

    with (
        patch(
            "models.validation.pipeline.build_eval_loader",
            return_value=MagicMock(),
        ),
        patch(
            "models.validation.pipeline.load_classifier_from_checkpoint",
            return_value=MagicMock(),
        ),
        patch(
            "models.validation.pipeline.collect_pytorch_logits_and_embeddings",
            return_value=(MagicMock(), MagicMock(), None),
        ),
        patch(
            "models.validation.pipeline.compute_classification_metrics",
            return_value={TOP1: 0.8, "macro_f1": 0.7},
        ),
        pytest.raises(FileNotFoundError, match="model_uri"),
    ):
        _run_classify(
            config,
            weights,
            model_uri=None,
            settings=None,
            work_dir=tmp_path / "work2",
        )

    with (
        patch(
            "models.validation.pipeline.build_eval_loader",
            return_value=MagicMock(),
        ),
        patch(
            "models.validation.pipeline.load_classifier_from_checkpoint",
            return_value=MagicMock(),
        ),
        patch(
            "models.validation.pipeline.collect_pytorch_logits_and_embeddings",
            return_value=(MagicMock(), MagicMock(), None),
        ),
        patch(
            "models.validation.pipeline.compute_classification_metrics",
            return_value={TOP1: 0.8, "macro_f1": 0.7},
        ),
        patch(
            "models.validation.pipeline.find_optimize_run_for_model",
            return_value=None,
        ),
        pytest.raises(FileNotFoundError, match="No optimize run"),
    ):
        _run_classify(
            config,
            weights,
            model_uri="models:/c/1",
            settings=None,
            work_dir=tmp_path / "work3",
        )


def test_run_validate_detection_branch(tmp_path: Path, mlflow_env: Path):
    from models.mlflow_tracking.resolve import ResolvedCheckpoint

    config = DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="det", output_dir=str(tmp_path / "out"), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="yolo",
            variant="yolov8n",
            mlflow_model_uri="models:/yolo/1",
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            yolo_data_yaml=str(tmp_path / "data.yaml"),
            num_workers=0,
        ),
        artifacts=["pytorch"],
        gates=GateThresholds(min_map50_95=0.0),
        promote_production_ready=False,
        source_path=None,
    )
    (tmp_path / "data.yaml").write_text("names: {0: a}\n")
    resolved = ResolvedCheckpoint(
        weights_path=str(tmp_path / "best.pt"),
        source="mlflow",
        model_uri="models:/yolo/1",
        registered_name="yolo",
        version="1",
        source_run_id="src",
    )
    (tmp_path / "best.pt").write_bytes(b"pt")

    with (
        patch(
            "models.validation.pipeline.resolve_optimize_checkpoint",
            return_value=resolved,
        ),
        patch(
            "models.validation.pipeline.evaluate_pytorch_detector",
            return_value={
                MAP50_95: 0.5,
                "map50": 0.6,
                "precision": 0.5,
                "recall": 0.5,
            },
        ),
        patch(
            "models.validation.pipeline.log_validate_run",
            return_value=SimpleNamespace(run_id="vr1"),
        ),
    ):
        summary = run_validate(config)

    assert summary["validation_passed"] == 1
    assert summary["mlflow_run_id"] == "vr1"
    assert "pytorch" in summary["artifacts_scored"]


def test_run_validate_promote_fails_hard_when_catalog_misses(
    tmp_path: Path, mlflow_env: Path
):
    from models.mlflow_tracking.resolve import ResolvedCheckpoint

    config = DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="det", output_dir=str(tmp_path / "out"), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="yolo",
            variant="yolov8n",
            mlflow_model_uri="models:/yolo/1",
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            yolo_data_yaml=str(tmp_path / "data.yaml"),
            num_workers=0,
        ),
        artifacts=["pytorch"],
        gates=GateThresholds(min_map50_95=0.0),
        promote_production_ready=True,
        source_path=None,
    )
    (tmp_path / "data.yaml").write_text("names: {0: a}\n")
    resolved = ResolvedCheckpoint(
        weights_path=str(tmp_path / "best.pt"),
        source="mlflow",
        model_uri="models:/yolo/1",
        registered_name="yolo",
        version="1",
        source_run_id="src",
        model_id="11111111-1111-1111-1111-111111111111",
    )
    (tmp_path / "best.pt").write_bytes(b"pt")

    with (
        patch(
            "models.validation.pipeline.resolve_optimize_checkpoint",
            return_value=resolved,
        ),
        patch(
            "models.validation.pipeline.evaluate_pytorch_detector",
            return_value={
                MAP50_95: 0.5,
                "map50": 0.6,
                "precision": 0.5,
                "recall": 0.5,
            },
        ),
        patch(
            "models.validation.pipeline.log_validate_run",
            return_value=SimpleNamespace(run_id="vr1"),
        ),
        patch(
            "models.db.catalog_models.promote_production_ready",
            return_value=None,
        ),
    ):
        with pytest.raises(RuntimeError, match="catalog DB disabled"):
            run_validate(config)


def test_run_validate_promotes_with_model_id_only(tmp_path: Path, mlflow_env: Path):
    from models.db.catalog_models import PromoteResult
    from models.mlflow_tracking.resolve import ResolvedCheckpoint

    config = DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="det", output_dir=str(tmp_path / "out"), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="yolo",
            variant="yolov8n",
            mlflow_model_uri="models:/yolo/1",
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            yolo_data_yaml=str(tmp_path / "data.yaml"),
            num_workers=0,
        ),
        artifacts=["pytorch"],
        gates=GateThresholds(min_map50_95=0.0),
        promote_production_ready=True,
        source_path=None,
    )
    (tmp_path / "data.yaml").write_text("names: {0: a}\n")
    model_id = "22222222-2222-2222-2222-222222222222"
    resolved = ResolvedCheckpoint(
        weights_path=str(tmp_path / "best.pt"),
        source="catalog",
        model_uri="catalog:yolo/22222222",
        registered_name="yolo",
        version=None,
        source_run_id=None,
        model_id=model_id,
    )
    (tmp_path / "best.pt").write_bytes(b"pt")
    promoted = PromoteResult(model_id=model_id, name="yolo", alias="production_ready")

    with (
        patch(
            "models.validation.pipeline.resolve_optimize_checkpoint",
            return_value=resolved,
        ),
        patch(
            "models.validation.pipeline.evaluate_pytorch_detector",
            return_value={
                MAP50_95: 0.5,
                "map50": 0.6,
                "precision": 0.5,
                "recall": 0.5,
            },
        ),
        patch(
            "models.validation.pipeline.log_validate_run",
            return_value=SimpleNamespace(run_id="vr1"),
        ),
        patch(
            "models.db.catalog_models.promote_production_ready",
            return_value=promoted,
        ) as promote_mock,
    ):
        summary = run_validate(config)

    assert summary["production_ready_uri"] == "catalog:yolo/production_ready"
    assert summary["model_id"] == model_id
    promote_mock.assert_called_once()
    assert promote_mock.call_args.kwargs["model_id"] == model_id


def test_validate_cli_promote_disabled_message(tmp_path: Path, catalog_db: Path):
    data_root = tmp_path / "images"
    for cls in ("a", "b"):
        d = data_root / cls
        d.mkdir(parents=True)
        Image.new("RGB", (32, 32), color=(10, 20, 30)).save(d / "0.png")
    dataset_id = register_folder_dataset(data_root, "val_cli_folder")
    cfg = tmp_path / "v.yml"
    cfg.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_uri": "models:/x/1",
                },
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "num_workers": 0,
                },
                "promote_production_ready": False,
            }
        )
    )
    with patch(
        "models.validate.run_validate",
        return_value={
            "validation_passed": 1,
            "gates": {"failures": []},
        },
    ):
        assert validate_main(["--config", str(cfg), "--allow-dirty"]) == 0
