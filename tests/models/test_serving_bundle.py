"""Serving-bundle export from tiny ONNX graphs and a SQLite catalog."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from models.db.repositories.evaluations import create_evaluation
from models.db.repositories.files import store_file
from models.db.repositories.job_runs import (
    create_job_run,
    job_matches_model,
    mark_job_run_succeeded,
)
from models.db.repositories.models import create_model_record, set_alias
from models.db.repositories.training_runs import (
    create_training_run,
    mark_training_run_succeeded,
)
from models.db.session import get_session
from models.db.tables.models import ModelRecordCreate
from models.serving_bundle import (
    BUNDLE_FP32_NAME,
    BUNDLE_INT8_NAME,
    METADATA_NAME,
    ServingBundleError,
    export_serving_bundle,
    main,
    validate_metadata,
)
from tests.models.conftest import publish_transform_recipe, register_catalog_dataset


class _TinyNet(nn.Module):
    def __init__(self, outputs: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


def _export_external_data_onnx(path: Path) -> Path:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    path.parent.mkdir(parents=True, exist_ok=True)
    weight = numpy_helper.from_array(np.ones((1,), dtype=np.float32), name="w")
    graph = helper.make_graph(
        [helper.make_node("Identity", ["w"], ["y"])],
        "ext",
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        [weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save_model(
        model,
        str(path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=f"{path.name}.data",
        size_threshold=0,
    )
    return path


def _export_tiny_onnx(path: Path, *, image_size: int, outputs: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    model = _TinyNet(outputs=outputs).eval()
    dummy = torch.randn(1, 3, image_size, image_size)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        input_names=["input"],
        output_names=["output"],
        opset_version=18,
    )
    return path


def _write_job_config(path: Path) -> Path:
    path.write_text("stage: test\n")
    return path


def _seed_training_run(
    *,
    tmp_path: Path,
    model_id: str,
    dataset_id: str,
    recipe_path: Path | None,
    resolved_config: dict,
) -> str:
    config_path = _write_job_config(tmp_path / "train.yml")
    with get_session() as session:
        config_file = store_file(session, config_path, "training_config")
        recipe_file_id = None
        recipe_hash = None
        if recipe_path is not None:
            stored = store_file(session, recipe_path, "recipe")
            recipe_file_id = stored.id
            recipe_hash = stored.sha256
        run = create_training_run(
            session,
            config_file_id=config_file.id,
            config_hash=config_file.sha256,
            resolved_config=resolved_config,
            train_dataset_id=dataset_id,
            val_dataset_id=dataset_id,
            recipe_file_id=recipe_file_id,
            recipe_hash=recipe_hash,
        )
        mark_training_run_succeeded(session, run.id, model_id=model_id)
        return str(run.id)


def _seed_job_run(
    *,
    tmp_path: Path,
    stage: str,
    model_id: str,
    resolved_config: dict,
    artifact_paths: list[Path] | None = None,
    recipe_path: Path | None = None,
    metrics: dict | None = None,
) -> str:
    config_path = _write_job_config(tmp_path / f"{stage}.yml")
    artifact_hashes = []
    with get_session() as session:
        config_file = store_file(session, config_path, "job_config")
        recipe_file_id = None
        recipe_hash = None
        if recipe_path is not None:
            stored = store_file(session, recipe_path, "recipe")
            recipe_file_id = stored.id
            recipe_hash = stored.sha256
        run = create_job_run(
            session,
            stage=stage,
            config_file_id=config_file.id,
            config_hash=config_file.sha256,
            resolved_config=resolved_config,
            recipe_file_id=recipe_file_id,
            recipe_hash=recipe_hash,
        )
        for artifact in artifact_paths or []:
            stored = store_file(session, artifact, "export")
            artifact_hashes.append(
                {
                    "kind": "export",
                    "sha256": stored.sha256,
                    "uri": stored.uri,
                    "file_id": str(stored.id),
                }
            )
        mark_job_run_succeeded(
            session,
            run.id,
            metrics=metrics,
            model_id=model_id,
            artifact_hashes=artifact_hashes or None,
            resolved_config=resolved_config,
        )
        return str(run.id)


def _register_model(
    *,
    name: str,
    model_type: str,
    weights: Path,
    dataset_id: str,
    version: str = "1",
    alias: str | None = "production_ready",
) -> str:
    with get_session() as session:
        row = create_model_record(
            session,
            ModelRecordCreate(
                name=name,
                model_type=model_type,
                artifact_uri=str(weights),
                dataset_id=dataset_id,
                registry_version=version,
            ),
        )
        if alias:
            set_alias(session, row.id, alias)
        return str(row.id)


def _classifier_recipe() -> dict:
    return {
        "name": "tiny_classify",
        "version": "1",
        "image_size": 32,
        "normalize": {"mean": [0.1, 0.2, 0.3], "std": [0.4, 0.5, 0.6]},
        "train": [
            {"Resize": {"height": "$IMAGE_SIZE", "width": "$IMAGE_SIZE"}},
            {"Normalize": {"mean": [0.1, 0.2, 0.3], "std": [0.4, 0.5, 0.6]}},
            {"ToTensorV2": {}},
        ],
        "val": [
            {"Resize": {"height": "$IMAGE_SIZE", "width": "$IMAGE_SIZE"}},
            {"Normalize": {"mean": [0.1, 0.2, 0.3], "std": [0.4, 0.5, 0.6]}},
            {"ToTensorV2": {}},
        ],
    }


def _make_image_folder(root: Path) -> Path:
    for label in ("cat", "dog"):
        class_dir = root / label
        class_dir.mkdir(parents=True)
        (class_dir / "x.jpg").write_bytes(b"not-an-image")
    return root


def _seed_classifier_bundle_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_external_data: bool = False,
) -> dict[str, str]:
    data_root = _make_image_folder(tmp_path / "images")
    dataset_id = register_catalog_dataset(
        slug="tiny_cls",
        format="image_folder",
        root=data_root,
        num_classes=2,
    )
    recipe_path = publish_transform_recipe(tmp_path, monkeypatch, _classifier_recipe())
    export_dir = tmp_path / "optimize" / "export"
    if with_external_data:
        fp32 = _export_external_data_onnx(export_dir / "model.onnx")
        artifacts = [fp32, export_dir / "model.onnx.data"]
    else:
        fp32 = _export_tiny_onnx(export_dir / "model.onnx", image_size=32, outputs=2)
        artifacts = [fp32]
    int8 = _export_tiny_onnx(export_dir / "model_int8.onnx", image_size=32, outputs=2)
    artifacts.append(int8)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    model_id = _register_model(
        name="tiny_classifier",
        model_type="classification",
        weights=weights,
        dataset_id=dataset_id,
    )
    train_id = _seed_training_run(
        tmp_path=tmp_path,
        model_id=model_id,
        dataset_id=dataset_id,
        recipe_path=recipe_path,
        resolved_config={
            "data": {
                "image_size": 32,
                "transforms": {
                    "name": "tiny_classify",
                    "version": "1",
                    "recipe_path": str(recipe_path),
                },
            }
        },
    )
    optimize_id = _seed_job_run(
        tmp_path=tmp_path,
        stage="optimize",
        model_id=model_id,
        resolved_config={
            "experiment": {"output_dir": str(tmp_path / "optimize")},
            "export": {"image_size": 32},
            "weights_resolution": {"model_id": model_id},
        },
        artifact_paths=artifacts,
    )
    validate_id = _seed_job_run(
        tmp_path=tmp_path,
        stage="validate",
        model_id=model_id,
        resolved_config={
            "eval": {
                "image_size": 32,
                "transforms_name": "tiny_classify",
                "transforms_version": "1",
                "transforms_recipe": str(recipe_path),
            }
        },
        recipe_path=recipe_path,
        metrics={"metrics": {"top1": 0.91}},
    )
    with get_session() as session:
        create_evaluation(
            session,
            model_id=model_id,
            dataset_id=dataset_id,
            passed=True,
            metrics={"top1": 0.91, "top5": 1.0},
            stage="validate",
            job_run_id=validate_id,
        )
    return {
        "model_id": model_id,
        "training_run_id": train_id,
        "optimize_run_id": optimize_id,
        "recipe_path": str(recipe_path),
    }


def _seed_yolo_bundle_inputs(tmp_path: Path) -> dict[str, str]:
    data_root = tmp_path / "yolo"
    data_root.mkdir()
    (data_root / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "images",
                "val": "images",
                "names": {0: "cone", 1: "sign"},
            }
        )
    )
    dataset_id = register_catalog_dataset(
        slug="tiny_yolo",
        format="yolo",
        root=data_root,
        num_classes=2,
    )
    export_dir = tmp_path / "yolo_optimize" / "export"
    fp32 = _export_tiny_onnx(export_dir / "model.onnx", image_size=32, outputs=6)
    int8 = _export_tiny_onnx(export_dir / "model_int8.onnx", image_size=32, outputs=6)
    weights = tmp_path / "yolo.pt"
    weights.write_bytes(b"weights")
    model_id = _register_model(
        name="tiny_yolo",
        model_type="object_detection",
        weights=weights,
        dataset_id=dataset_id,
    )
    train_id = _seed_training_run(
        tmp_path=tmp_path,
        model_id=model_id,
        dataset_id=dataset_id,
        recipe_path=None,
        resolved_config={
            "data": {
                "image_size": 32,
                "yolo_data_yaml": str(data_root / "data.yaml"),
            }
        },
    )
    optimize_id = _seed_job_run(
        tmp_path=tmp_path,
        stage="optimize",
        model_id=model_id,
        resolved_config={
            "experiment": {"output_dir": str(tmp_path / "yolo_optimize")},
            "export": {"image_size": 32},
            "weights_resolution": {"model_id": model_id},
        },
        artifact_paths=[fp32, int8],
    )
    _seed_job_run(
        tmp_path=tmp_path,
        stage="validate",
        model_id=model_id,
        resolved_config={"eval": {"image_size": 32}},
        metrics={"metrics": {"map50_95": 0.42}},
    )
    with get_session() as session:
        create_evaluation(
            session,
            model_id=model_id,
            dataset_id=dataset_id,
            passed=True,
            metrics={"map50_95": 0.42, "map50": 0.7},
            stage="validate",
        )
    return {
        "model_id": model_id,
        "training_run_id": train_id,
        "optimize_run_id": optimize_id,
    }


def _assert_bundle(bundle_dir: Path) -> dict:
    assert (bundle_dir / BUNDLE_FP32_NAME).is_file()
    assert (bundle_dir / BUNDLE_INT8_NAME).is_file()
    metadata_path = bundle_dir / METADATA_NAME
    assert metadata_path.is_file()
    payload = json.loads(metadata_path.read_text())
    validate_metadata(payload)
    return payload


def test_classifier_bundle_matches_eval_recipe(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
):
    ids = _seed_classifier_bundle_inputs(tmp_path, monkeypatch)
    bundle_dir = export_serving_bundle(
        "tiny_classifier", output_dir=tmp_path / "serving" / "models"
    )
    payload = _assert_bundle(bundle_dir)
    recipe = yaml.safe_load(Path(ids["recipe_path"]).read_text())
    val_resize = recipe["val"][0]["Resize"]
    val_norm = recipe["val"][1]["Normalize"]
    assert payload["task"] == "classification"
    assert payload["class_labels"] == ["cat", "dog"]
    assert payload["input_size"] == 32
    assert payload["resize"]["height"] == 32
    assert payload["resize"]["width"] == 32
    assert payload["normalize"]["mean"] == val_norm["mean"]
    assert payload["normalize"]["std"] == val_norm["std"]
    assert val_resize["height"] == "$IMAGE_SIZE"
    assert payload["default_format"] == "fp32"
    assert payload["model_id"] == ids["model_id"]
    assert payload["training_run_id"] == ids["training_run_id"]
    assert payload["optimize_run_id"] == ids["optimize_run_id"]
    assert payload["validate_metrics"]["top1"] == 0.91


def test_yolo_bundle_has_onnx_and_schema(tmp_path: Path, catalog_db: Path):
    ids = _seed_yolo_bundle_inputs(tmp_path)
    bundle_dir = export_serving_bundle(
        "tiny_yolo", output_dir=tmp_path / "serving" / "models"
    )
    payload = _assert_bundle(bundle_dir)
    assert payload["task"] == "object_detection"
    assert payload["class_labels"] == ["cone", "sign"]
    assert payload["input_size"] == 32
    assert payload["resize"]["mode"] == "letterbox"
    assert payload["resize"]["height"] == 32
    assert payload["normalize"]["mean"] == [0.0, 0.0, 0.0]
    assert payload["normalize"]["std"] == [1.0, 1.0, 1.0]
    assert payload["normalize"]["max_pixel_value"] == 255.0
    assert payload["model_id"] == ids["model_id"]
    assert payload["validate_metrics"]["map50_95"] == 0.42


def test_bundle_copies_onnx_external_data(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
):
    _seed_classifier_bundle_inputs(tmp_path, monkeypatch, with_external_data=True)
    bundle_dir = export_serving_bundle(
        "tiny_classifier", output_dir=tmp_path / "serving" / "models"
    )
    _assert_bundle(bundle_dir)
    assert (bundle_dir / "model.onnx.data").is_file()


def test_version_pin_selects_registry_row(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
):
    ids = _seed_classifier_bundle_inputs(tmp_path, monkeypatch)
    bundle_dir = export_serving_bundle(
        "tiny_classifier",
        version="1",
        output_dir=tmp_path / "serving" / "models",
    )
    payload = _assert_bundle(bundle_dir)
    assert payload["version"] == "1"
    assert payload["model_id"] == ids["model_id"]


def test_cli_writes_bundle(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    _seed_classifier_bundle_inputs(tmp_path, monkeypatch)
    code = main(
        [
            "--model",
            "tiny_classifier",
            "--output-dir",
            str(tmp_path / "serving" / "models"),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Wrote serving bundle" in out
    bundle_dir = tmp_path / "serving" / "models" / "tiny_classifier" / "1"
    _assert_bundle(bundle_dir)


def test_cli_reports_missing_model(catalog_db: Path, capsys):
    code = main(["--model", "missing_model"])
    assert code == 1
    assert "Serving bundle failed" in capsys.readouterr().out


def test_export_requires_catalog(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_ENABLED", "false")
    with pytest.raises(RuntimeError, match="database.enabled"):
        export_serving_bundle("tiny_classifier")


def test_validate_metadata_rejects_incomplete_payload():
    with pytest.raises(ServingBundleError, match="missing required"):
        validate_metadata({"task": "classification"})


def test_tiny_imagenet_and_cifar_labels(tmp_path: Path):
    from models.serving_bundle import _cifar100_labels, _tiny_imagenet_labels

    tiny_root = tmp_path / "tiny"
    (tiny_root / "train" / "n0002").mkdir(parents=True)
    (tiny_root / "train" / "n0001").mkdir(parents=True)
    assert _tiny_imagenet_labels(tiny_root) == ["n0001", "n0002"]

    cifar_root = tmp_path / "cifar"
    cifar_root.mkdir()
    with (cifar_root / "meta").open("wb") as handle:
        pickle.dump({"fine_label_names": ["apple", "beaver"]}, handle)
    assert _cifar100_labels(cifar_root) == ["apple", "beaver"]


def _valid_metadata() -> dict:
    return {
        "task": "classification",
        "class_labels": ["cat"],
        "input_size": 32,
        "resize": {"height": 32, "width": 32},
        "normalize": {"mean": [0.1, 0.2, 0.3], "std": [0.4, 0.5, 0.6]},
        "default_format": "fp32",
        "model_id": "m",
        "training_run_id": "t",
        "optimize_run_id": "o",
        "validate_metrics": {},
    }


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ("nope", "JSON object"),
        ({**_valid_metadata(), "task": "embed"}, "task"),
        ({**_valid_metadata(), "class_labels": []}, "class_labels"),
        ({**_valid_metadata(), "class_labels": [""]}, "non-empty strings"),
        ({**_valid_metadata(), "input_size": 0}, "input_size"),
        ({**_valid_metadata(), "resize": []}, "resize"),
        ({**_valid_metadata(), "resize": {"height": 0, "width": 32}}, "resize.height"),
        ({**_valid_metadata(), "normalize": []}, "normalize must be"),
        (
            {**_valid_metadata(), "normalize": {"mean": [0.1], "std": [0.1, 0.2, 0.3]}},
            "normalize.mean",
        ),
        (
            {
                **_valid_metadata(),
                "normalize": {"mean": [0.1, 0.2, "x"], "std": [0.1, 0.2, 0.3]},
            },
            "numbers",
        ),
        ({**_valid_metadata(), "default_format": "fp16"}, "default_format"),
        ({**_valid_metadata(), "model_id": ""}, "model_id"),
        ({**_valid_metadata(), "validate_metrics": []}, "validate_metrics"),
    ],
)
def test_validate_metadata_rejects_bad_fields(payload, match):
    with pytest.raises(ServingBundleError, match=match):
        validate_metadata(payload)


def test_helper_error_paths(tmp_path: Path):
    from types import SimpleNamespace

    from models.serving_bundle import (
        _bundle_version,
        _cifar100_labels,
        _class_labels,
        _download_export_if_possible,
        _eval_image_size,
        _find_export_file,
        _image_folder_labels,
        _image_size_from_resolved,
        _locate_optimize_exports,
        _optimize_search_dirs,
        _recipe_int,
        _tiny_imagenet_labels,
        _validate_metrics,
        _yolo_class_labels,
        _yolo_data_yaml,
        copy_onnx_bundle_file,
        preprocess_from_recipe,
    )

    with pytest.raises(ServingBundleError, match="model name is required"):
        from models.serving_bundle import _resolve_model

        _resolve_model(None, "  ", None)

    model = SimpleNamespace(
        id="mid",
        name="tiny",
        registry_version=None,
        mlflow_model_uri="models:/tiny/1",
        metrics_json={"from_model": 1},
        model_type="classification",
        dataset_id=None,
    )
    assert _bundle_version(model, None) == "1"
    assert _bundle_version(model, " 2 ") == "2"

    run = SimpleNamespace(
        model_id=None,
        resolved_config={
            "weights_resolution": {
                "model_id": "mid",
                "model_uri": "models:/tiny/1",
            },
            "model": {
                "mlflow_model_uri": "models:/tiny/1",
                "mlflow_model_name": "tiny",
                "mlflow_model_version": "1",
            },
        },
        artifact_hashes=[{"uri": ""}],
        mlflow_run_id=None,
        metrics_json={"top1": 0.5},
        recipe_file_id=None,
    )
    assert job_matches_model(run, model)
    named = SimpleNamespace(
        id="other",
        name="tiny",
        registry_version="1",
        mlflow_model_uri=None,
    )
    assert job_matches_model(run, named)
    unmatched = SimpleNamespace(
        id="zzz",
        name="other",
        registry_version="9",
        mlflow_model_uri=None,
    )
    assert not job_matches_model(run, unmatched)
    name_only = SimpleNamespace(
        model_id=None,
        resolved_config={"model": {"mlflow_model_name": "tiny"}},
    )
    versioned = SimpleNamespace(
        id="v1",
        name="tiny",
        registry_version="1",
        mlflow_model_uri=None,
    )
    assert not job_matches_model(name_only, versioned)
    resolved_name_only = SimpleNamespace(
        model_id=None,
        resolved_config={
            "model": {"mlflow_model_name": "tiny"},
            "weights_resolution": {"model_id": "v1"},
        },
    )
    assert job_matches_model(resolved_name_only, versioned)

    class _Session:
        pass

    from unittest.mock import patch

    with patch(
        "models.serving_bundle.get_latest_evaluation",
        return_value=SimpleNamespace(metrics_json=None),
    ):
        metrics = _validate_metrics(_Session(), model, run)
    assert metrics == {"top1": 0.5}
    run.metrics_json = {"metrics": {"map50": 0.2}}
    with patch("models.serving_bundle.get_latest_evaluation", return_value=None):
        assert _validate_metrics(_Session(), model, run) == {"map50": 0.2}
        run.metrics_json = None
        assert _validate_metrics(_Session(), model, None) == {"from_model": 1}
        model.metrics_json = None
        assert _validate_metrics(_Session(), model, None) == {}

    dataset = SimpleNamespace(format="unknown", root_uri=str(tmp_path), slug="x")
    with pytest.raises(ServingBundleError, match="Unsupported dataset format"):
        _class_labels(dataset, SimpleNamespace(resolved_config={}), None)

    missing_yaml = SimpleNamespace(
        format="yolo", root_uri=str(tmp_path / "missing"), slug="yolo"
    )
    with pytest.raises(ServingBundleError, match="YOLO data YAML not found"):
        _yolo_data_yaml(
            missing_yaml,
            SimpleNamespace(resolved_config={}),
            None,
        )

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- not a mapping\n")
    with pytest.raises(ServingBundleError, match="must be a mapping"):
        _yolo_class_labels(bad_yaml)
    bad_yaml.write_text("names: {a: cone}\n")
    with pytest.raises(ServingBundleError, match="integers"):
        _yolo_class_labels(bad_yaml)
    bad_yaml.write_text("names: cone\n")
    with pytest.raises(ServingBundleError, match="missing names"):
        _yolo_class_labels(bad_yaml)
    bad_yaml.write_text("names: []\n")
    with pytest.raises(ServingBundleError, match="no class names"):
        _yolo_class_labels(bad_yaml)
    bad_yaml.write_text("names: [cone, sign]\n")
    assert _yolo_class_labels(bad_yaml) == ["cone", "sign"]

    with pytest.raises(ServingBundleError, match="root not found"):
        _image_folder_labels(tmp_path / "nope")
    empty = tmp_path / "empty_folder"
    empty.mkdir()
    with pytest.raises(ServingBundleError, match="No class folders"):
        _image_folder_labels(empty)

    wnids_root = tmp_path / "wnids_only"
    wnids_root.mkdir()
    (wnids_root / "wnids.txt").write_text("n2\n\nn1\n")
    assert _tiny_imagenet_labels(wnids_root) == ["n1", "n2"]
    empty_wnids = tmp_path / "empty_wnids"
    empty_wnids.mkdir()
    (empty_wnids / "wnids.txt").write_text("\n")
    with pytest.raises(ServingBundleError, match="empty"):
        _tiny_imagenet_labels(empty_wnids)
    with pytest.raises(ServingBundleError, match="not found"):
        _tiny_imagenet_labels(tmp_path / "no_tiny")

    nested = tmp_path / "cifar_nested" / "cifar-100-python"
    nested.mkdir(parents=True)
    with (nested / "meta").open("wb") as handle:
        pickle.dump(["not-a-dict"], handle)
    with pytest.raises(ServingBundleError, match="CIFAR-100"):
        _cifar100_labels(tmp_path / "cifar_nested")

    assert _image_size_from_resolved(None) is None
    assert _image_size_from_resolved({"eval": {"image_size": "nope"}}) is None
    assert _image_size_from_resolved({"data": {"image_size": 16}}) == 16
    with pytest.raises(ServingBundleError, match="eval input size"):
        _eval_image_size(
            SimpleNamespace(resolved_config={}),
            None,
            SimpleNamespace(resolved_config={}),
        )

    with pytest.raises(ServingBundleError, match="val pipeline"):
        preprocess_from_recipe({}, image_size=8)
    resize, normalize = preprocess_from_recipe(
        {
            "normalize": {"mean": [0.1, 0.2, 0.3], "std": [0.4, 0.5, 0.6]},
            "val": ["skip", {"ToTensorV2": {}}, {"CenterCrop": None}],
        },
        image_size=8,
    )
    assert resize["height"] == 8
    assert normalize["mean"] == [0.1, 0.2, 0.3]
    with pytest.raises(ServingBundleError, match="Normalize"):
        preprocess_from_recipe(
            {"val": [{"Resize": {"height": 4, "width": 4}}]}, image_size=8
        )
    assert _recipe_int(12, 8) == 12

    missing_run = SimpleNamespace(
        id="opt",
        resolved_config={"experiment": {"output_dir": str(tmp_path / "absent")}},
        artifact_hashes=[{"uri": str(tmp_path / "gone.onnx")}],
        mlflow_run_id=None,
    )
    dirs = _optimize_search_dirs(missing_run)
    assert dirs
    assert _find_export_file(missing_run, "model.onnx", dirs) is None
    with pytest.raises(ServingBundleError, match="missing model.onnx"):
        _locate_optimize_exports(missing_run)
    assert _download_export_if_possible(missing_run, "model.onnx") is None

    mlflow_run = SimpleNamespace(mlflow_run_id="abc")
    with patch(
        "models.validation.artifacts.download_export_artifact",
        side_effect=RuntimeError("no mlflow"),
    ):
        assert _download_export_if_possible(mlflow_run, "model.onnx") is None

    graph = tmp_path / "broken.onnx"
    _export_tiny_onnx(graph, image_size=16, outputs=2)
    sidecar_src = tmp_path / "ext"
    sidecar_src.mkdir()
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    weight = numpy_helper.from_array(np.ones((1,), dtype=np.float32), name="w")
    onnx_graph = helper.make_graph(
        [helper.make_node("Identity", ["w"], ["y"])],
        "ext",
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        [weight],
    )
    onnx_model = helper.make_model(
        onnx_graph, opset_imports=[helper.make_opsetid("", 18)]
    )
    onnx_path = sidecar_src / "model.onnx"
    onnx.save_model(
        onnx_model,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx.data",
        size_threshold=0,
    )
    (sidecar_src / "model.onnx.data").unlink()
    with pytest.raises(ServingBundleError, match="external data"):
        copy_onnx_bundle_file(onnx_path, tmp_path / "out" / "model_fp32.onnx")


def test_export_missing_training_run(tmp_path: Path, catalog_db: Path):
    data_root = _make_image_folder(tmp_path / "images")
    dataset_id = register_catalog_dataset(
        slug="tiny_cls_missing",
        format="image_folder",
        root=data_root,
        num_classes=2,
    )
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    _register_model(
        name="no_runs",
        model_type="classification",
        weights=weights,
        dataset_id=dataset_id,
    )
    with pytest.raises(ServingBundleError, match="training run"):
        export_serving_bundle("no_runs", output_dir=tmp_path / "out")


def test_export_missing_int8(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
):
    _seed_classifier_bundle_inputs(tmp_path, monkeypatch)
    (tmp_path / "optimize" / "export" / "model_int8.onnx").unlink()
    with pytest.raises(ServingBundleError, match="model_int8.onnx"):
        export_serving_bundle(
            "tiny_classifier", output_dir=tmp_path / "serving" / "models"
        )


def test_module_main_invokes_cli():
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "-m", "models.serving_bundle"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0


def test_export_missing_optimize_run(tmp_path: Path, catalog_db: Path):
    data_root = _make_image_folder(tmp_path / "images")
    dataset_id = register_catalog_dataset(
        slug="tiny_cls_no_opt",
        format="image_folder",
        root=data_root,
        num_classes=2,
    )
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    model_id = _register_model(
        name="no_optimize",
        model_type="classification",
        weights=weights,
        dataset_id=dataset_id,
    )
    _seed_training_run(
        tmp_path=tmp_path,
        model_id=model_id,
        dataset_id=dataset_id,
        recipe_path=None,
        resolved_config={"data": {"image_size": 32}},
    )
    with pytest.raises(ServingBundleError, match="optimize job run"):
        export_serving_bundle("no_optimize", output_dir=tmp_path / "out")


def test_nested_evaluation_metrics_are_unwrapped(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
):
    ids = _seed_classifier_bundle_inputs(tmp_path, monkeypatch)
    with get_session() as session:
        create_evaluation(
            session,
            model_id=ids["model_id"],
            dataset_id=None,
            passed=True,
            metrics={
                "validation_passed": 1,
                "metrics": {"onnx": {"top1": 0.88}},
                "drops": {"top1_drop": 0.01},
            },
            stage="validate",
        )
    payload = _assert_bundle(
        export_serving_bundle(
            "tiny_classifier", output_dir=tmp_path / "serving" / "models"
        )
    )
    assert payload["validate_metrics"] == {"onnx": {"top1": 0.88}}


def test_hash_matching_local_export_used_when_cataloged_uri_missing(
    tmp_path: Path,
):
    from types import SimpleNamespace

    from models.db.hashing import hash_local_file
    from models.serving_bundle import _find_export_file, _resolve_export_file

    export_dir = tmp_path / "optimize" / "export"
    local = _export_tiny_onnx(export_dir / "model.onnx", image_size=16, outputs=2)
    digest = hash_local_file(local)
    run = SimpleNamespace(
        id="opt",
        resolved_config={"experiment": {"output_dir": str(tmp_path / "optimize")}},
        artifact_hashes=[
            {
                "kind": "export",
                "uri": str(tmp_path / "catalog" / "model.onnx"),
                "sha256": digest.sha256,
            }
        ],
        mlflow_run_id=None,
    )
    search_dirs = [export_dir, tmp_path / "optimize"]
    assert _find_export_file(run, "model.onnx", search_dirs) == local
    assert _resolve_export_file(run, "model.onnx", search_dirs) == local


def test_overwritten_export_hash_mismatch_fails(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
):
    _seed_classifier_bundle_inputs(tmp_path, monkeypatch)
    (tmp_path / "optimize" / "export" / "model.onnx").write_bytes(b"newer-run")
    with pytest.raises(ServingBundleError, match="does not match cataloged"):
        export_serving_bundle(
            "tiny_classifier", output_dir=tmp_path / "serving" / "models"
        )


def test_overwritten_external_data_hash_mismatch_fails(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
):
    _seed_classifier_bundle_inputs(tmp_path, monkeypatch, with_external_data=True)
    sidecar = tmp_path / "optimize" / "export" / "model.onnx.data"
    sidecar.write_bytes(b"newer-run-weights")
    with pytest.raises(ServingBundleError, match="does not match cataloged"):
        export_serving_bundle(
            "tiny_classifier", output_dir=tmp_path / "serving" / "models"
        )


def test_failed_rebuild_keeps_previous_bundle(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
):
    _seed_classifier_bundle_inputs(tmp_path, monkeypatch)
    bundle_dir = export_serving_bundle(
        "tiny_classifier", output_dir=tmp_path / "serving" / "models"
    )
    previous_meta = (bundle_dir / "metadata.json").read_text()
    previous_fp32 = (bundle_dir / BUNDLE_FP32_NAME).read_bytes()

    def _boom(*_args, **_kwargs):
        raise RuntimeError("write failed")

    monkeypatch.setattr("models.serving_bundle.write_json", _boom)
    with pytest.raises(RuntimeError, match="write failed"):
        export_serving_bundle(
            "tiny_classifier", output_dir=tmp_path / "serving" / "models"
        )
    assert (bundle_dir / "metadata.json").read_text() == previous_meta
    assert (bundle_dir / BUNDLE_FP32_NAME).read_bytes() == previous_fp32


def test_interrupted_swap_restores_backup_bundle(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
):
    _seed_classifier_bundle_inputs(tmp_path, monkeypatch)
    output_dir = tmp_path / "serving" / "models"
    bundle_dir = export_serving_bundle("tiny_classifier", output_dir=output_dir)
    previous_meta = (bundle_dir / "metadata.json").read_text()
    previous_fp32 = (bundle_dir / BUNDLE_FP32_NAME).read_bytes()
    backup = bundle_dir.parent / f".{bundle_dir.name}.bak"
    bundle_dir.rename(backup)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("write failed")

    monkeypatch.setattr("models.serving_bundle.write_json", _boom)
    with pytest.raises(RuntimeError, match="write failed"):
        export_serving_bundle("tiny_classifier", output_dir=output_dir)
    assert bundle_dir.is_dir()
    assert not backup.exists()
    assert (bundle_dir / "metadata.json").read_text() == previous_meta
    assert (bundle_dir / BUNDLE_FP32_NAME).read_bytes() == previous_fp32


def test_export_unknown_version(tmp_path: Path, catalog_db: Path, monkeypatch):
    _seed_classifier_bundle_inputs(tmp_path, monkeypatch)
    with pytest.raises(ServingBundleError, match="not found"):
        export_serving_bundle(
            "tiny_classifier",
            version="99",
            output_dir=tmp_path / "out",
        )


def test_find_job_run_skips_embedder_optimize_rows(monkeypatch):
    """A newer similarity embedder export must not become the classifier bundle."""
    from types import SimpleNamespace

    from models import serving_bundle

    model = SimpleNamespace(
        id="mid", name="tiny", registry_version="1", mlflow_model_uri=None
    )

    def job(output: str | None, run_id: str) -> SimpleNamespace:
        resolved = {"weights_resolution": {"model_id": "mid"}}
        if output is not None:
            resolved["export"] = {"output": output}
        return SimpleNamespace(id=run_id, model_id=None, resolved_config=resolved)

    rows = [job("embeddings", "emb"), job("logits", "cls"), job(None, "old")]
    monkeypatch.setattr(serving_bundle, "list_job_runs", lambda *a, **k: rows)
    assert serving_bundle._find_job_run(None, model, stage="optimize").id == "cls"
    # Other stages are not filtered on export output.
    assert serving_bundle._find_job_run(None, model, stage="validate").id == "emb"
    monkeypatch.setattr(serving_bundle, "list_job_runs", lambda *a, **k: rows[:1])
    assert serving_bundle._find_job_run(None, model, stage="optimize") is None
