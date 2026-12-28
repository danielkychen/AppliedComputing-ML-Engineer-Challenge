"""Model cards: catalog rendering, missing evaluation, shipped starters."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from models.db.catalog_models import register_trained_model
from models.db.repositories.evaluations import (
    create_evaluation,
    get_latest_evaluation,
)
from models.db.repositories.files import store_file
from models.db.repositories.training_runs import (
    create_training_run,
    mark_training_run_succeeded,
)
from models.db.session import get_session
from models.db.tables.datasets import Dataset
from models.db.tables.evaluations import Evaluation
from models.db.tables.job_runs import JobRun
from models.db.tables.models import ModelRecord
from models.db.tables.training_runs import TrainingRun
from models.model_cards import (
    GENERATED_MODEL_CARDS_DIR,
    SHIPPED_DRIFT_CONFIGS,
    SHIPPED_MODEL_CARDS_DIR,
    SHIPPED_SIMILARITY_CONFIGS,
    SHIPPED_TRAIN_CONFIGS,
    card_filename,
    maybe_write_model_card,
    render_model_card,
    render_similarity_card,
    similarity_card_payload_from_config,
    write_model_card,
    write_shipped_model_cards,
)
from models.model_cli import main as model_cli_main
from tests.models.conftest import (
    SMOKE_RECIPE_NAME,
    SMOKE_RECIPE_VERSION,
    publish_smoke_recipe,
    register_catalog_dataset,
)


def _tiny_weights(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-weights")
    return path


def _register_card_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_evaluation: bool,
    freeze_backbone: bool = True,
) -> str:
    publish_smoke_recipe(tmp_path, monkeypatch)
    root = tmp_path / "ds"
    root.mkdir()
    dataset_id = register_catalog_dataset(
        slug="card_ds",
        format="image_folder",
        root=root,
        num_classes=2,
    )
    weights = _tiny_weights(tmp_path / "best.pt")
    row = register_trained_model(
        name="card_demo",
        model_type="classification",
        artifact_uri=weights,
        architecture="resnet",
        variant="resnet18",
        dataset_id=dataset_id,
        metrics={
            "val_accuracy": 0.75,
            "amp_effective": True,
            "amp_dtype_effective": "bfloat16",
        },
    )
    assert row is not None
    resolved = {
        "model": {
            "architecture": "resnet",
            "variant": "resnet18",
            "freeze": {"backbone": freeze_backbone},
        },
        "data": {
            "train_dataset": {"dataset_id": dataset_id, "split": "train"},
            "val_dataset": {"dataset_id": dataset_id, "split": "val"},
            "transforms": {
                "name": SMOKE_RECIPE_NAME,
                "version": SMOKE_RECIPE_VERSION,
            },
        },
    }
    cfg = tmp_path / "cfg.yml"
    cfg.write_text("experiment:\n  name: card_demo\n")
    with get_session() as session:
        config_file = store_file(session, cfg, "training_config")
        run = create_training_run(
            session,
            config_file_id=config_file.id,
            config_hash=config_file.sha256,
            resolved_config=resolved,
            train_dataset_id=dataset_id,
            val_dataset_id=dataset_id,
            git_sha="abc",
            git_dirty=False,
            reproducible=True,
        )
        mark_training_run_succeeded(
            session,
            run.id,
            metrics={
                "val_accuracy": 0.75,
                "amp_effective": True,
                "amp_dtype_effective": "bfloat16",
            },
            model_id=row.id,
        )
        if with_evaluation:
            create_evaluation(
                session,
                model_id=row.id,
                dataset_id=dataset_id,
                passed=True,
                metrics={"top1": 0.8, "validation_passed": 1},
                stage="validate",
            )
    return str(row.id)


def test_card_filename_sanitizes() -> None:
    assert card_filename("resnet50_cifar100_head_only") == (
        "resnet50_cifar100_head_only.md"
    )
    assert card_filename("weird name/../x") == "weird_name_x.md"
    assert ".." not in card_filename("a/../../b")


def test_write_model_card_without_evaluation_is_explicit(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_id = _register_card_fixture(tmp_path, monkeypatch, with_evaluation=False)
    out = tmp_path / "cards"
    paths = write_model_card(model_id, output_dir=out)
    text = paths.path.read_text()
    assert paths.path.name == "card_demo.md"
    assert "No evaluation recorded" in text
    assert "Missing evaluation" in text
    assert f"{SMOKE_RECIPE_NAME}@{SMOKE_RECIPE_VERSION}" in text
    # Must be a Markdown list item, not a bare paragraph.
    assert "\n- Head-only fine-tune" in text
    assert "CPU INT8" in text
    assert "TensorRT" in text
    assert "amp_effective" in text
    assert "bfloat16" in text


def test_write_model_card_with_evaluation(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_id = _register_card_fixture(tmp_path, monkeypatch, with_evaluation=True)
    paths = write_model_card(model_id, output_dir=tmp_path / "cards")
    text = paths.path.read_text()
    assert "evaluation_id" in text
    assert "top1" in text
    assert "Missing evaluation" not in text


def test_shipped_model_cards_cover_three_architectures(tmp_path: Path) -> None:
    assert set(SHIPPED_TRAIN_CONFIGS) == {
        "resnet50_cifar100_head_only",
        "efficientnet_b0_tiny_imagenet",
        "yolov8n_detection",
    }
    written = write_shipped_model_cards(output_dir=tmp_path / "cards")
    # Three train starter cards plus the F5 similarity card.
    assert [item.name for item in written] == [
        *SHIPPED_TRAIN_CONFIGS,
        *SHIPPED_SIMILARITY_CONFIGS,
    ]
    by_name = {
        item.name: item.path.read_text()
        for item in written
        if item.name in SHIPPED_TRAIN_CONFIGS
    }
    assert "resnet" in by_name["resnet50_cifar100_head_only"]
    assert "efficientnet" in by_name["efficientnet_b0_tiny_imagenet"]
    assert "yolo" in by_name["yolov8n_detection"].lower()
    for text in by_name.values():
        assert "No evaluation recorded" in text
        assert "CPU INT8" in text
        # Every production recipe trains part of the backbone.
        assert "Head-only fine-tune" not in text


def test_catalog_cards_default_outside_tracked_docs(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Train/validate refreshes must not rewrite tracked docs/model_cards/."""
    assert GENERATED_MODEL_CARDS_DIR != SHIPPED_MODEL_CARDS_DIR
    assert "docs" not in GENERATED_MODEL_CARDS_DIR.parts
    model_id = _register_card_fixture(tmp_path, monkeypatch, with_evaluation=False)
    out = tmp_path / "generated_cards"
    monkeypatch.setattr(
        "models.model_cards.GENERATED_MODEL_CARDS_DIR",
        out,
    )
    monkeypatch.setattr(
        "models.model_cards.DEFAULT_MODEL_CARDS_DIR",
        out,
    )
    path = maybe_write_model_card(model_id)
    assert path is not None
    assert path.parent == out
    assert SHIPPED_MODEL_CARDS_DIR not in path.parents
    assert path.is_file()


def test_model_cli_card_requires_id_or_shipped() -> None:
    assert model_cli_main(["card"]) == 2


def test_model_cli_card_out_writes_catalog_card(
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_id = _register_card_fixture(tmp_path, monkeypatch, with_evaluation=False)
    out = tmp_path / "cli_cards"
    assert model_cli_main(["card", "--id", model_id, "--out", str(out)]) == 0
    card = out / "card_demo.md"
    assert f"Wrote {card}" in capsys.readouterr().out
    assert f"`{model_id}`" in card.read_text()


def test_model_cli_card_out_applies_to_starter_cards(tmp_path: Path) -> None:
    out = tmp_path / "starters"
    assert model_cli_main(["card", "--shipped", "--out", str(out)]) == 0
    assert {path.stem for path in out.iterdir()} == {
        *SHIPPED_TRAIN_CONFIGS,
        *SHIPPED_SIMILARITY_CONFIGS,
    }


def test_card_keeps_validate_metrics_after_a_later_ab_test(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_id = _register_card_fixture(tmp_path, monkeypatch, with_evaluation=True)
    with get_session() as session:
        create_evaluation(
            session,
            model_id=model_id,
            dataset_id=None,
            passed=False,
            metrics={"top1": 0.1},
            stage="ab_test",
        )
        assert get_latest_evaluation(session, model_id).stage == "ab_test"
    text = write_model_card(model_id, output_dir=tmp_path / "cards").path.read_text()
    assert "stage=`validate`, passed=`True`" in text
    assert "- **top1:** 0.8" in text


def _evaluation(metrics: dict[str, Any], *, passed: bool = True) -> Evaluation:
    return Evaluation(
        model_id=uuid.uuid4(),
        stage="validate",
        passed=passed,
        metrics_json=metrics,
        mlflow_run_id="eval-run",
    )


def _dataset(slug: str, *, fmt: str) -> Dataset:
    return Dataset(slug=slug, version="1", format=fmt, content_hash="feed")


def _classifier_card(
    *,
    metrics: dict[str, Any] | None = None,
    passed: bool = True,
    train: dict[str, Any] | None = None,
    freeze: dict[str, Any] | None = None,
    max_batches: int | None = None,
) -> str:
    """Render a ResNet-50 card from in-memory rows shaped like real ones."""
    scores = {"top1": 0.8, "top5": 0.95, "macro_f1": 0.79, "ece": 0.02}
    resolved = {
        "model": {
            "pretrained": True,
            "freeze": freeze or {"backbone": False, "except_last_n": 2},
        },
        "data": {
            "train_dataset": {"split": "train_fit"},
            "val_dataset": {"split": "holdout"},
            "transforms": {"name": "cifar100_classify", "version": "2"},
            "selection": {
                "fraction": 0.1,
                "seed": 42,
                "holdout_size": 5000,
                "train_fit_size": 45000,
            },
        },
        "train": {
            "epochs": 2,
            "batch_size": 64,
            "optimizer": {"name": "adamw", "lr": 0.001, "weight_decay": 0.01},
            "scheduler": {"name": "cosine", "interval": "step", "warmup_epochs": 0.2},
            "grad_clip": {"enabled": True, "max_norm": 1.0},
            "label_smoothing": 0.1,
            "mixing": {"mixup_alpha": 0.8, "cutmix_alpha": 1.0, "prob": 0.5},
            **(train or {}),
        },
    }
    return render_model_card(
        model=ModelRecord(
            name="resnet50_cifar100_head_only",
            model_type="classification",
            architecture="resnet",
            variant="resnet50",
            artifact_uri=str(SHIPPED_MODEL_CARDS_DIR.parents[1] / "models/best.pt"),
            metrics_json={
                "val_loss": 0.123456789,
                "amp_effective": False,
                "amp_dtype_effective": None,
            },
        ),
        train_run=TrainingRun(
            resolved_config=resolved, reproducible=True, mlflow_run_id="train-run"
        ),
        evaluation=_evaluation(
            metrics
            or {
                "metrics": {
                    "pytorch": scores,
                    "onnx": scores,
                    "onnx_int8": {**scores, "top1": 0.75},
                },
                "runtime": {
                    "model_onnx__size_mb": 90.61,
                    "model_onnx__latency_ms_cpu": 52.8,
                    "model_int8_onnx__size_mb": 23.22,
                    "model_int8_onnx__latency_ms_cpu": 31.09,
                },
                "gates": {
                    "failures": [],
                    "thresholds": {"min_top1": 0.764, "max_size_mb": None},
                },
            },
            passed=passed,
        ),
        datasets=[_dataset("cifar100", fmt="cifar100")],
        evaluation_job=JobRun(
            stage="validate",
            git_sha="0ff1ce",
            resolved_config={
                "eval": {
                    "dataset": {
                        "slug": "cifar100_test",
                        "version": "1",
                        "split": "test",
                    },
                    "transforms_name": "cifar100_classify",
                    "transforms_version": "1",
                    "image_size": 224,
                    "max_batches": max_batches,
                }
            },
        ),
    )


def test_classifier_card_covers_data_training_and_lineage() -> None:
    text = _classifier_card()
    # Data and splits, including the holdout.
    assert "- **fitted on:** `train_fit` (45,000 images)" in text
    assert "- **checkpoint selected on:** `holdout` (5,000 images)" in text
    assert "class-stratified 10% of the official training set (seed 42)" in text
    assert "- **evaluated on:** `cifar100_test@1`, split `test`" in text
    # Transform recipes differ between training and evaluation.
    assert "- **recipe:** `cifar100_classify@2`" in text
    assert "- **evaluation recipe:** `cifar100_classify@1` at 224 px" in text
    # Settings that took effect.
    assert "last 2 feature blocks and the classifier head" in text
    assert "adamw, learning rate 0.001, weight decay 0.01" in text
    assert "cosine, updated every step, 0.2 warm-up epochs" in text
    assert "- **gradient clipping:** max norm 1.0" in text
    assert "- **label smoothing:** 0.1" in text
    assert "alpha 0.8 / 1.0, applied to 50% of batches" in text
    assert text.count("amp_effective") == 1
    assert "- **val_loss:** 0.1235" in text
    # Use, limits and run ids.
    assert "## Out-of-scope use" in text
    assert "32×32 pixels" in text
    assert "The name says `head_only`" in text
    assert "- **training MLflow run:** `train-run`" in text
    assert "- **evaluation MLflow run:** `eval-run`" in text
    assert "- **evaluation git_sha:** `0ff1ce`" in text
    # Paths don't reveal where the repo is checked out.
    assert "- **artifact_uri:** `models/best.pt`" in text


@pytest.mark.parametrize(
    ("warmup", "expected"),
    [
        ({"warmup_steps": 100}, "100 warm-up steps"),
        ({"warmup_epochs": 0.5}, "0.5 warm-up epochs"),
        ({"warmup_epochs": 0.0}, "no warm-up"),
    ],
)
def test_classifier_card_reports_the_warmup_that_was_set(
    warmup: dict[str, Any], expected: str
) -> None:
    scheduler = {"name": "cosine", "interval": "step", **warmup}
    text = _classifier_card(train={"scheduler": scheduler})
    assert f"- **schedule:** cosine, updated every step, {expected}\n" in text


def test_classifier_card_compares_fp32_and_int8() -> None:
    text = _classifier_card()
    assert "| artifact | top-1 | top-5 | macro-F1 | ECE |" in text
    assert "| PyTorch | 0.8000 | 0.9500 | 0.7900 | 0.0200 |" in text
    assert "| ONNX FP32 | 0.8000 | +0.0000 | 90.6 | 52.8 |" in text
    assert "| ONNX INT8 | 0.7500 | -0.0500 | 23.2 | 31.1 |" in text
    assert "- **limits:** `min_top1` 0.764\n- **failed:** none" in text


def test_classifier_card_marks_switched_off_settings_and_failed_gates() -> None:
    text = _classifier_card(
        train={
            "grad_clip": {"enabled": False, "max_norm": 1.0},
            "label_smoothing": 0.0,
            "mixing": {"mixup_alpha": 0.8, "cutmix_alpha": 1.0, "prob": 0.0},
        },
        freeze={"backbone": True, "except_last_n": None},
        metrics={
            "metrics": {"pytorch": {"top1": 0.5}},
            "gates": {
                "failures": ["top1: 0.5 < min 0.764"],
                "thresholds": {"min_top1": 0.764},
            },
        },
        passed=False,
        max_batches=2,
    )
    assert "- **gradient clipping:** off" in text
    assert "- **label smoothing:** off" in text
    assert "- **MixUp / CutMix:** off" in text
    assert "- **trained layers:** classifier head only" in text
    assert "The name says `head_only`" not in text
    assert "- **failed:** top1: 0.5 < min 0.764" in text
    assert "only the first 2 batches were scored" in text
    # No exports were scored, so there is nothing to compare.
    assert "### FP32 versus INT8" not in text


def test_detector_card_reports_map_and_selection_split() -> None:
    scores = {"map50_95": 0.41, "map50": 0.57, "precision": 0.69, "recall": 0.5}
    text = render_model_card(
        model=ModelRecord(
            name="yolov8n_detection",
            model_type="object_detection",
            architecture="yolo",
            variant="yolov8n",
            artifact_uri="best.pt",
        ),
        train_run=TrainingRun(
            resolved_config={
                "model": {"pretrained": True},
                "data": {"yolo_data_yaml": "data.yaml"},
                "train": {
                    "epochs": 10,
                    "batch_size": 8,
                    "amp": True,
                    "yolo_kwargs": {"cos_lr": True},
                },
            },
            reproducible=True,
        ),
        evaluation=_evaluation(
            {"metrics": {"pytorch": scores, "onnx_int8": {**scores, "map50_95": 0.42}}}
        ),
        datasets=[_dataset("coco_sample", fmt="yolo")],
    )
    assert "| artifact | mAP50-95 | mAP50 | precision | recall |" in text
    assert "| ONNX INT8 | 0.4200 | +0.0100 | n/a | n/a |" in text
    assert 'Ultralytics defaults, with `{"cos_lr": true}`' in text
    assert "Ultralytics turns it off on CPU" in text
    assert "- **checkpoint selected on:** its `val` images" in text
    assert "slightly optimistic" in text
    assert "800 to train on and 200 to evaluate" in text
    # YOLOv8n has a drift config, but D2 calibrated the classifiers only.
    assert "configs/drift/yolov8n.yml" in text
    assert "have not been measured" in text


def test_card_summarises_drift_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "drift_calibration_resnet50_cifar100.json").write_text(
        json.dumps(
            {
                "n_windows": 20,
                "window_size": 10000,
                "n_false_alarms": 1,
                "first_detected_severity": {"jpeg": None, "gaussian_blur": 3},
            }
        )
    )
    monkeypatch.setattr("models.model_cards.BENCHMARKS_DIR", tmp_path)
    text = _classifier_card()
    assert "1 of 20 resampled windows of 10,000 clean images" in text
    assert "**gaussian blur:** detected in at least half the windows" in text
    assert "from severity 3 of 5" in text
    assert "- **jpeg:** not detected at any severity" in text


def test_drift_configs_cover_the_shipped_models() -> None:
    assert set(SHIPPED_DRIFT_CONFIGS) == set(SHIPPED_TRAIN_CONFIGS)
    assert all(path.is_file() for path in SHIPPED_DRIFT_CONFIGS.values())


@pytest.mark.parametrize("name", sorted(SHIPPED_TRAIN_CONFIGS))
def test_committed_cards_have_results_and_no_placeholders(name: str) -> None:
    text = (SHIPPED_MODEL_CARDS_DIR / f"{name}.md").read_text()
    for section in (
        "## Training data",
        "## Transforms",
        "## Training",
        "### Evaluation",
        "### FP32 versus INT8",
        "### Release gates",
        "## Drift sensitivity",
        "## Out-of-scope use",
        "## Limitations",
        "## Lineage",
    ):
        assert f"{section}\n" in text
    for placeholder in ("Starter card", "ot recorded", "None recorded", "n/a"):
        assert placeholder not in text
    assert "`production_ready`" in text and "passed=`True`" in text
    assert "`/" not in text, "the committed card contains an absolute path"


def test_shipped_similarity_card_starter_and_committed_card(tmp_path: Path) -> None:
    """The starter card renders without metrics, and docs/model_cards/ ships one.

    The committed card is not compared to the starter render: step 7b of the
    human checklist commits it again with the real metrics filled in.
    """
    written = write_shipped_model_cards(output_dir=tmp_path / "cards")
    by_name = {item.name: item.path for item in written}
    name = "efficientnet_b0_tiny_imagenet_similarity"
    text = by_name[name].read_text()
    assert "Not built yet" in text
    assert "backbone.avgpool" in text
    assert "train_fit" in text and "`val`" in text
    assert "imagenet_classify@1" in text
    assert "INT8" in text
    committed = (SHIPPED_MODEL_CARDS_DIR / f"{name}.md").read_text()
    assert text.splitlines()[0] == committed.splitlines()[0]
    assert "backbone.avgpool" in committed
    assert "`/" not in committed, "the committed card contains an absolute path"


def test_similarity_card_renders_metrics_table() -> None:
    config_path = SHIPPED_SIMILARITY_CONFIGS["efficientnet_b0_tiny_imagenet_similarity"]
    payload = similarity_card_payload_from_config(config_path)
    payload.update(
        embedding_dim=1280,
        metrics={
            "fp32": {"recall_at_1": 0.61, "recall_at_5": 0.82, "map_at_10": 0.47},
            "int8": {"recall_at_1": 0.3, "recall_at_5": 0.5, "map_at_10": 0.2},
            "int8_query_fp32_index": {
                "recall_at_1": 0.4,
                "recall_at_5": 0.6,
                "map_at_10": 0.3,
            },
        },
        index_dir="models/artifacts/x/index",
    )
    payload["index"].update(count=90000, max_batches=2)
    payload["embedder"].update(model_id="abc", optimize_run_id="run-9")
    text = render_similarity_card("demo_similarity", payload)
    assert "| embeddings | recall@1 | recall@5 | mAP@10 |" in text
    assert "| FP32 index, FP32 queries | 0.6100 | 0.8200 | 0.4700 |" in text
    assert "| FP32 index, INT8 queries | 0.4000 | 0.6000 | 0.3000 |" in text
    assert "1280-d" in text and "90000 images" in text
    assert "Capped run" in text
    assert "catalog id `abc`" in text and "`run-9`" in text
    assert "Not built yet" not in text
