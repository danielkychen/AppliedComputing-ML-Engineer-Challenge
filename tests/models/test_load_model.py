"""load_model: hash-checked weights + eval transform from training lineage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from models.architectures.resnet import ResNetModel
from models.db.catalog_models import register_trained_model
from models.db.repositories.files import FileHashMismatchError, store_file
from models.db.repositories.models import set_alias
from models.db.repositories.training_runs import (
    create_training_run,
    mark_training_run_succeeded,
)
from models.db.session import get_session
from models.loading import LoadedModel, load_model
from models.validation.classify_eval import load_classifier_from_checkpoint
from tests.models.conftest import (
    SMOKE_RECIPE_NAME,
    SMOKE_RECIPE_VERSION,
    publish_smoke_recipe,
)


def test_models_package_lazy_exports_load_model() -> None:
    """``from models import load_model`` must resolve the callable, not recurse."""
    import models as models_pkg

    assert callable(models_pkg.load_model)
    assert models_pkg.LoadedModel is LoadedModel
    from models import load_model as package_load_model

    assert package_load_model is models_pkg.load_model
    assert callable(package_load_model)


def _write_tiny_checkpoint(path: Path, *, num_classes: int = 2) -> ResNetModel:
    model = ResNetModel(
        variant="resnet18",
        num_classes=num_classes,
        pretrained=False,
        device="cpu",
    )
    model.eval()
    # Deterministic weights for prediction equality checks.
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
            param.add_(0.01)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    return model


def _resolved_config(*, image_size: int = 64, num_classes: int = 2) -> dict:
    return {
        "experiment": {"name": "load_smoke", "device": "cpu"},
        "model": {
            "architecture": "resnet",
            "variant": "resnet18",
            "num_classes": num_classes,
            "pretrained": False,
        },
        "data": {
            "image_size": image_size,
            "transforms": {
                "name": SMOKE_RECIPE_NAME,
                "version": SMOKE_RECIPE_VERSION,
            },
        },
        "train": {"epochs": 1},
    }


def _register_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    alias: str | None = "production_ready",
    mutate_after: bool = False,
) -> tuple[str, Path, dict]:
    publish_smoke_recipe(tmp_path, monkeypatch, image_size=64)
    weights = tmp_path / "best.pt"
    _write_tiny_checkpoint(weights)
    config_path = tmp_path / "submitted.yml"
    config_path.write_text("experiment:\n  name: load_smoke\n")
    resolved = _resolved_config()

    row = register_trained_model(
        name="load_smoke",
        model_type="classification",
        artifact_uri=weights,
        architecture="resnet",
        variant="resnet18",
        stage="train",
    )
    assert row is not None
    model_id = str(row.id)

    with get_session() as session:
        config_file = store_file(session, config_path, "training_config")
        run = create_training_run(
            session,
            config_file_id=config_file.id,
            config_hash=config_file.sha256,
            resolved_config=resolved,
            git_sha="deadbeef",
            git_dirty=False,
            reproducible=True,
        )
        weights_file = store_file(session, weights, "weights")
        mark_training_run_succeeded(
            session,
            run.id,
            metrics={"val_accuracy": 1.0},
            model_id=model_id,
            artifact_file_id=weights_file.id,
        )
        if alias:
            set_alias(session, row.id, alias)

    if mutate_after:
        # Corrupt bytes after cataloging so verify_file fails.
        weights.write_bytes(weights.read_bytes() + b"\x00")

    return model_id, weights, resolved


def test_load_model_by_id_matches_validate_eval_path(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_id, weights, _resolved = _register_lineage(tmp_path, monkeypatch)
    loaded = load_model(model_id, device="cpu")
    assert isinstance(loaded, LoadedModel)
    assert loaded.model_id == model_id
    assert loaded.architecture == "resnet"
    assert loaded.variant == "resnet18"
    assert loaded.recipe_name == SMOKE_RECIPE_NAME
    assert loaded.recipe_version == SMOKE_RECIPE_VERSION
    assert loaded.transforms is not None
    assert loaded.alias == "production_ready"

    reference = load_classifier_from_checkpoint(
        architecture="resnet",
        variant="resnet18",
        num_classes=2,
        weights_path=weights,
        device=torch.device("cpu"),
    )
    image = Image.fromarray(
        np.zeros((48, 48, 3), dtype=np.uint8),
        mode="RGB",
    )
    tensor = loaded.preprocess(image).unsqueeze(0)
    loaded.module.eval()
    reference.eval()
    with torch.inference_mode():
        got = loaded.module(tensor)
        expected = reference(tensor)
    assert torch.allclose(got, expected)


def test_load_model_by_production_ready_alias(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_id, _weights, _resolved = _register_lineage(tmp_path, monkeypatch)
    loaded = load_model(name="load_smoke", alias="production_ready", device="cpu")
    assert loaded.model_id == model_id
    assert loaded.alias == "production_ready"


def test_load_model_rejects_mutated_weights(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_id, _weights, _resolved = _register_lineage(
        tmp_path, monkeypatch, mutate_after=True
    )
    with pytest.raises(FileHashMismatchError, match="hash mismatch"):
        load_model(model_id, device="cpu")


def test_load_model_requires_training_run(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_smoke_recipe(tmp_path, monkeypatch)
    weights = tmp_path / "orphan.pt"
    _write_tiny_checkpoint(weights)
    row = register_trained_model(
        name="orphan",
        model_type="classification",
        artifact_uri=weights,
        architecture="resnet",
        variant="resnet18",
    )
    assert row is not None
    with pytest.raises(FileNotFoundError, match="training run"):
        load_model(str(row.id), device="cpu")


def test_load_model_requires_identity(catalog_db: Path) -> None:
    with pytest.raises(ValueError, match="model_id or \\(name and alias\\)"):
        load_model(device="cpu")
