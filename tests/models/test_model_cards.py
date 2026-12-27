"""Model cards: catalog rendering, missing evaluation, shipped starters."""

from __future__ import annotations

from pathlib import Path

import pytest

from models.db.catalog_models import register_trained_model
from models.db.repositories.evaluations import create_evaluation
from models.db.repositories.files import store_file
from models.db.repositories.training_runs import (
    create_training_run,
    mark_training_run_succeeded,
)
from models.db.session import get_session
from models.model_cards import (
    SHIPPED_SIMILARITY_CONFIGS,
    render_similarity_card,
    similarity_card_payload_from_config,
    GENERATED_MODEL_CARDS_DIR,
    SHIPPED_MODEL_CARDS_DIR,
    SHIPPED_TRAIN_CONFIGS,
    card_filename,
    maybe_write_model_card,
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


def test_model_cli_card_writes_from_id(
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_id = _register_card_fixture(tmp_path, monkeypatch, with_evaluation=False)
    out = tmp_path / "cli_cards"

    def _write(model_id: str, *, output_dir=None):
        return write_model_card(model_id, output_dir=out)

    monkeypatch.setattr("models.model_cli.write_model_card", _write)
    assert model_cli_main(["card", "--id", model_id]) == 0
    captured = capsys.readouterr().out
    assert "Wrote" in captured
    assert (out / "card_demo.md").is_file()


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
