"""Detection validate must score ONNX exports and populate map50_95_drop."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from models.training.config import DatasetSpec
from models.validation.config import (
    DetectValidateConfig,
    ValidateEvalConfig,
    ValidateExperimentConfig,
    ValidateModelConfig,
)
from models.validation.detect_eval import (
    _metric_from_results,
    evaluate_detector,
    evaluate_onnx_detector,
    evaluate_pytorch_detector,
    materialize_yolo_eval_subset,
    yolo_eval_max_images,
)
from models.validation.gates import GateThresholds, evaluate_gates
from models.validation.metrics import (
    MAP50_95,
    MAP50_95_DROP,
    MIN_PER_CLASS_AP50,
    SIZE_MB,
)
from models.validation.pipeline import _run_detect


def _detect_config(
    *,
    artifacts: list[str],
    gates: GateThresholds | None = None,
) -> DetectValidateConfig:
    return DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="det_val",
            output_dir="/tmp/det_val",
            device="cpu",
        ),
        model=ValidateModelConfig(
            architecture="yolo",
            variant="yolov8n",
            mlflow_model_name="yolo_demo",
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            image_size=640,
            batch_size=2,
            num_workers=0,
            yolo_data_yaml="datasets/coco_sample/data.yaml",
        ),
        artifacts=artifacts,
        gates=gates or GateThresholds(),
    )


def test_run_detect_scores_onnx_and_computes_drop(tmp_path: Path):
    config = _detect_config(artifacts=["pytorch", "onnx"])
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"pt")
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"onnx")

    optimize_run = SimpleNamespace(
        run_id="opt123",
        metrics={f"model_onnx__{SIZE_MB}": 1.5},
    )

    def fake_eval(_config, path):
        path = Path(path)
        if path.suffix == ".pt":
            return {MAP50_95: 0.50, "map50": 0.6, "precision": 0.5, "recall": 0.4}
        return {MAP50_95: 0.45, "map50": 0.55, "precision": 0.5, "recall": 0.4}

    with (
        patch(
            "models.validation.pipeline.evaluate_pytorch_detector",
            side_effect=fake_eval,
        ),
        patch(
            "models.validation.pipeline.evaluate_onnx_detector",
            side_effect=fake_eval,
        ),
        patch(
            "models.validation.pipeline.find_optimize_run_for_model",
            return_value=optimize_run,
        ),
        patch(
            "models.validation.pipeline.download_export_artifact",
            return_value=onnx_file,
        ) as download,
    ):
        metrics, drops, runtime = _run_detect(
            config,
            weights,
            model_uri="models:/yolo_demo/2",
            settings=None,
            work_dir=tmp_path / "work",
        )

    download.assert_called_once()
    assert set(metrics) == {"pytorch", "onnx"}
    assert drops[MAP50_95_DROP] == pytest.approx(0.05)
    assert drops[f"onnx_{MAP50_95_DROP}"] == pytest.approx(0.05)
    assert runtime[SIZE_MB] == 1.5


def test_run_detect_pytorch_only_skips_exports(tmp_path: Path):
    config = _detect_config(artifacts=["pytorch"])
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"pt")

    with (
        patch(
            "models.validation.pipeline.evaluate_pytorch_detector",
            return_value={MAP50_95: 0.4},
        ) as pytorch,
        patch("models.validation.pipeline.find_optimize_run_for_model") as find_opt,
    ):
        metrics, drops, runtime = _run_detect(
            config,
            weights,
            model_uri="models:/yolo_demo/1",
            settings=None,
            work_dir=tmp_path / "work",
        )

    pytorch.assert_called_once()
    find_opt.assert_not_called()
    assert list(metrics) == ["pytorch"]
    assert drops == {}
    assert runtime == {}


def test_run_detect_scores_onnx_int8_and_computes_drop(tmp_path: Path):
    """Score FP32 and INT8 YOLO exports and take the worse mAP drop."""
    config = _detect_config(artifacts=["pytorch", "onnx", "onnx_int8"])
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"pt")
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"onnx")
    int8_file = tmp_path / "model_int8.onnx"
    int8_file.write_bytes(b"int8")

    optimize_run = SimpleNamespace(
        run_id="opt123",
        metrics={
            f"model_onnx__{SIZE_MB}": 1.5,
            f"model_int8_onnx__{SIZE_MB}": 0.4,
        },
    )

    def fake_eval(_config, path):
        name = Path(path).name
        if name == "best.pt":
            return {MAP50_95: 0.50, "map50": 0.6, "precision": 0.5, "recall": 0.4}
        if name == "model_int8.onnx":
            return {MAP50_95: 0.42, "map50": 0.50, "precision": 0.4, "recall": 0.3}
        return {MAP50_95: 0.47, "map50": 0.55, "precision": 0.5, "recall": 0.4}

    def fake_download(_run_id, filename, **_kwargs):
        return int8_file if filename == "model_int8.onnx" else onnx_file

    with (
        patch(
            "models.validation.pipeline.evaluate_pytorch_detector",
            side_effect=fake_eval,
        ),
        patch(
            "models.validation.pipeline.evaluate_onnx_detector",
            side_effect=fake_eval,
        ),
        patch(
            "models.validation.pipeline.find_optimize_run_for_model",
            return_value=optimize_run,
        ),
        patch(
            "models.validation.pipeline.download_export_artifact",
            side_effect=fake_download,
        ) as download,
    ):
        metrics, drops, runtime = _run_detect(
            config,
            weights,
            model_uri="models:/yolo_demo/2",
            settings=None,
            work_dir=tmp_path / "work",
        )

    downloaded = [call.args[1] for call in download.call_args_list]
    assert downloaded == ["model.onnx", "model_int8.onnx"]
    assert set(metrics) == {"pytorch", "onnx", "onnx_int8"}
    assert metrics["pytorch"][MAP50_95] == pytest.approx(0.50)
    assert metrics["onnx"][MAP50_95] == pytest.approx(0.47)
    assert metrics["onnx_int8"][MAP50_95] == pytest.approx(0.42)
    assert drops[f"onnx_{MAP50_95_DROP}"] == pytest.approx(0.03)
    assert drops[f"onnx_int8_{MAP50_95_DROP}"] == pytest.approx(0.08)
    assert drops[MAP50_95_DROP] == pytest.approx(0.08)
    assert runtime[SIZE_MB] == 1.5
    assert runtime[f"model_int8_onnx__{SIZE_MB}"] == 0.4


def _score_int8_exports(tmp_path: Path, *, int8_map: float) -> tuple[dict, dict]:
    """Run detect scoring with a controllable INT8 mAP."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    config = _detect_config(artifacts=["pytorch", "onnx", "onnx_int8"])
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"pt")
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"onnx")
    int8_file = tmp_path / "model_int8.onnx"
    int8_file.write_bytes(b"int8")
    optimize_run = SimpleNamespace(run_id="opt123", metrics={})

    def fake_eval(_config, path):
        name = Path(path).name
        if name == "best.pt":
            return {MAP50_95: 0.50, "map50": 0.6, "precision": 0.5, "recall": 0.4}
        if name == "model_int8.onnx":
            return {
                MAP50_95: int8_map,
                "map50": 0.50,
                "precision": 0.4,
                "recall": 0.3,
            }
        return {MAP50_95: 0.47, "map50": 0.55, "precision": 0.5, "recall": 0.4}

    def fake_download(_run_id, filename, **_kwargs):
        return int8_file if filename == "model_int8.onnx" else onnx_file

    with (
        patch(
            "models.validation.pipeline.evaluate_pytorch_detector",
            side_effect=fake_eval,
        ),
        patch(
            "models.validation.pipeline.evaluate_onnx_detector",
            side_effect=fake_eval,
        ),
        patch(
            "models.validation.pipeline.find_optimize_run_for_model",
            return_value=optimize_run,
        ),
        patch(
            "models.validation.pipeline.download_export_artifact",
            side_effect=fake_download,
        ),
    ):
        metrics, drops, _runtime = _run_detect(
            config,
            weights,
            model_uri="models:/yolo_demo/2",
            settings=None,
            work_dir=tmp_path / "work",
        )
    return metrics, drops


def test_map50_95_drop_gate_fails_when_int8_drop_exceeds_budget(tmp_path: Path):
    """Release gate fails when the INT8 mAP drop exceeds max_map50_95_drop."""
    gates = GateThresholds(min_map50_95=0.05, max_map50_95_drop=0.05)

    pass_metrics, pass_drops = _score_int8_exports(tmp_path / "pass", int8_map=0.46)
    ok = evaluate_gates(
        {MAP50_95: pass_metrics["pytorch"][MAP50_95], **pass_drops},
        gates,
    )
    assert ok.passed
    assert "map50_95_drop" in ok.checked

    fail_metrics, fail_drops = _score_int8_exports(tmp_path / "fail", int8_map=0.42)
    assert fail_drops[MAP50_95_DROP] == pytest.approx(0.08)
    bad = evaluate_gates(
        {MAP50_95: fail_metrics["pytorch"][MAP50_95], **fail_drops},
        gates,
    )
    assert not bad.passed
    assert any("map50_95_drop" in failure for failure in bad.failures)


def test_metric_from_results_helpers():
    assert _metric_from_results(SimpleNamespace(box=None), "map") is None
    box = SimpleNamespace(map50="bad", map=0.42, mp=None, precision="x")
    results = SimpleNamespace(box=box)
    assert _metric_from_results(results, "map50") is None
    assert _metric_from_results(results, "map") == pytest.approx(0.42)
    assert _metric_from_results(results, "mp", "precision") is None


def test_evaluate_detector_mocked(tmp_path: Path):
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text("path: .\ntrain: images\nval: images\nnames: {0: a}\n")
    config = DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="d", output_dir=str(tmp_path / "o"), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="yolo",
            variant="yolov8n",
            mlflow_model_uri="models:/y/1",
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            image_size=64,
            batch_size=1,
            num_workers=0,
            yolo_data_yaml=str(yaml_path),
        ),
    )
    box = SimpleNamespace(
        map50=0.5,
        map=0.4,
        mp=0.6,
        mr=0.7,
        ap50=[0.3, 0.8],
    )
    fake_model = MagicMock()
    fake_model.val.return_value = SimpleNamespace(box=box)

    with (
        patch(
            "models.validation.detect_eval.resolve_yolo_device",
            return_value="cpu",
        ),
        patch(
            "models.validation.detect_eval.YoloModel",
            return_value=fake_model,
        ),
    ):
        metrics = evaluate_detector(config, tmp_path / "best.pt")
        assert evaluate_pytorch_detector(config, tmp_path / "best.pt")[MAP50_95] == 0.4
        assert evaluate_onnx_detector(config, tmp_path / "model.onnx")["map50"] == 0.5

    assert metrics[MAP50_95] == pytest.approx(0.4)
    assert metrics[MIN_PER_CLASS_AP50] == pytest.approx(0.3)

    with pytest.raises(ValueError, match="yolo_data_yaml"):
        bad = DetectValidateConfig(
            experiment=config.experiment,
            model=config.model,
            eval=ValidateEvalConfig(
                dataset=config.eval.dataset,
                yolo_data_yaml=None,
            ),
        )
        evaluate_detector(bad, tmp_path / "best.pt")


def test_evaluate_detector_handles_bad_ap50(tmp_path: Path):
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text("names: {0: a}\n")
    config = DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="d", output_dir=str(tmp_path), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="yolo", variant="yolov8n", mlflow_model_uri="models:/y/1"
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            yolo_data_yaml=str(yaml_path),
        ),
    )
    box = SimpleNamespace(map50=None, map=None, mp=None, mr=None, ap50=object())
    fake_model = MagicMock()
    fake_model.val.return_value = SimpleNamespace(box=box)
    with (
        patch(
            "models.validation.detect_eval.resolve_yolo_device",
            return_value="cpu",
        ),
        patch(
            "models.validation.detect_eval.YoloModel",
            return_value=fake_model,
        ),
    ):
        metrics = evaluate_detector(config, tmp_path / "w.pt")
    assert metrics[MAP50_95] == 0.0
    assert MIN_PER_CLASS_AP50 not in metrics


def _write_yolo_tree(root: Path, n_images: int = 5) -> Path:
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for index in range(n_images):
        name = f"img{index}.jpg"
        Image.new("RGB", (16, 16), color=(index * 20, 0, 0)).save(images / name)
        (labels / f"img{index}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    yaml_path = root / "data.yaml"
    yaml_path.write_text("path: .\ntrain: images\nval: images\nnames: {0: obj}\n")
    return yaml_path


def test_materialize_yolo_eval_subset_caps_images(tmp_path: Path) -> None:
    source = _write_yolo_tree(tmp_path / "src", n_images=5)
    dest = tmp_path / "subset"
    subset_yaml = materialize_yolo_eval_subset(source, dest, max_images=2)
    assert subset_yaml.is_file()
    copied = list((dest / "images").glob("*.jpg"))
    assert len(copied) == 2
    config = _detect_config(artifacts=["pytorch"])
    config.eval.max_batches = 2
    config.eval.batch_size = 4
    assert yolo_eval_max_images(config) == 8
    config.eval.max_batches = None
    assert yolo_eval_max_images(config) is None


def test_evaluate_detector_uses_max_batches_subset(tmp_path: Path) -> None:
    yaml_path = _write_yolo_tree(tmp_path / "src", n_images=5)
    config = DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="d", output_dir=str(tmp_path), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="yolo", variant="yolov8n", mlflow_model_uri="models:/y/1"
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            image_size=320,
            batch_size=2,
            num_workers=0,
            max_batches=1,
            yolo_data_yaml=str(yaml_path),
        ),
    )
    fake_model = MagicMock()
    fake_model.val.return_value = SimpleNamespace(
        box=SimpleNamespace(map50=0.2, map=0.1, mp=0.2, mr=0.2, ap50=[0.2])
    )
    with (
        patch(
            "models.validation.detect_eval.resolve_yolo_device",
            return_value="cpu",
        ),
        patch(
            "models.validation.detect_eval.YoloModel",
            return_value=fake_model,
        ),
    ):
        evaluate_detector(config, tmp_path / "w.pt")
    called_yaml = Path(fake_model.val.call_args.kwargs["data"])
    assert called_yaml.name == "data.yaml"
    assert called_yaml != yaml_path.resolve()
