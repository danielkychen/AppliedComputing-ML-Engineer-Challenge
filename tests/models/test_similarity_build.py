"""Similarity build: embedder, ONNX / INT8 export, config, end-to-end run.

Uses a randomly initialised EfficientNet-B0 at 32 px and a few synthetic
images per class under ``tmp_path``; no datasets, network or real checkpoints.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from models.architectures.efficientnet import EfficientNetModel
from models.optimization.onnx_export import export_classifier_onnx
from models.similarity.embedder import EMBEDDING_OUTPUT_NAME, PenultimateEmbedder
from models.validation.classify_eval import collect_pytorch_embeddings

_REPO_ROOT = Path(__file__).resolve().parents[2]
_IMAGE_SIZE = 32
_EMBEDDING_DIM = 1280  # EfficientNet-B0 pooled features
_COLORS = ((200, 30, 30), (30, 200, 30), (30, 30, 200))


@pytest.fixture
def tiny_effnet() -> EfficientNetModel:
    """Random weights with batch-norm statistics estimated from random images.

    With the default statistics (mean 0, variance 1) the signal fades layer by
    layer, and the embeddings are too close to zero to normalise or rank.
    """
    torch.manual_seed(0)
    model = EfficientNetModel(
        variant="efficientnet_b0", num_classes=3, pretrained=False, device="cpu"
    )
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.momentum = None  # average over the batches seen
    model.train()
    with torch.no_grad():
        model(torch.randn(16, 3, _IMAGE_SIZE, _IMAGE_SIZE))
    return model.eval()


def _write_class_folders(root: Path, per_class: int, *, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    for class_id, color in enumerate(_COLORS):
        folder = root / f"class_{class_id}"
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            noise = rng.integers(-25, 25, size=(_IMAGE_SIZE, _IMAGE_SIZE, 3))
            pixels = np.clip(np.asarray(color) + noise, 0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(folder / f"img_{i}.png")
    return root


def _assert_same_embeddings(actual: np.ndarray, expected: np.ndarray) -> None:
    """Compare embeddings up to float32 rounding.

    Rounding depends on the batch size and thread count, and grows with the
    largest activation. It measures up to 4e-5 of that; another image differs
    by at least 3e-2 of it.
    """
    atol = 1e-3 * float(np.abs(expected).max())
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def test_penultimate_embedder_matches_avgpool_hook(tiny_effnet) -> None:
    """The embedder is the same layer validate/drift already embed with."""
    images = torch.randn(4, 3, _IMAGE_SIZE, _IMAGE_SIZE)
    loader = DataLoader(TensorDataset(images, torch.zeros(4)), batch_size=2)
    hooked = collect_pytorch_embeddings(tiny_effnet, loader, torch.device("cpu"))
    with torch.inference_mode():
        direct = PenultimateEmbedder(tiny_effnet).eval()(images).numpy()
    assert direct.shape == (4, _EMBEDDING_DIM)
    _assert_same_embeddings(direct, hooked)


def test_penultimate_embedder_requires_backbone_avgpool() -> None:
    with pytest.raises(TypeError, match="backbone.avgpool"):
        PenultimateEmbedder(torch.nn.Linear(2, 2))


def test_onnx_embedder_matches_pytorch(tiny_effnet, tmp_path: Path) -> None:
    embedder = PenultimateEmbedder(tiny_effnet).eval()
    onnx_path = export_classifier_onnx(
        embedder,
        tmp_path / "embedder.onnx",
        image_size=_IMAGE_SIZE,
        batch_size=1,
        opset=18,
        device=torch.device("cpu"),
        output_name=EMBEDDING_OUTPUT_NAME,
    )
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [out.name for out in session.get_outputs()] == [EMBEDDING_OUTPUT_NAME]
    images = torch.randn(3, 3, _IMAGE_SIZE, _IMAGE_SIZE)  # dynamic batch
    onnx_out = session.run(None, {"input": images.numpy()})[0]
    with torch.inference_mode():
        torch_out = embedder(images).numpy()
    _assert_same_embeddings(onnx_out, torch_out)


def _optimize_payload(tmp_path: Path, *, model_uri: str, calib_id: str) -> dict:
    return {
        "experiment": {
            "name": "tiny_embedder",
            "output_dir": str(tmp_path / "artifacts" / "embedder"),
        },
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 3,
            "mlflow_model_uri": model_uri,
        },
        "export": {
            "formats": ["onnx", "onnx_int8"],
            "output": "embeddings",
            "image_size": _IMAGE_SIZE,
            "batch_size": 1,
            "opset": 18,
        },
        "quantization": {
            "format": "qdq",
            "activation_type": "quint8",
            "weight_type": "qint8",
            "per_channel": True,
            "reduce_range": True,
            "calibrate_method": "minmax",
        },
        "benchmark": {"warmup": 1, "runs": 2, "batch_sizes": [1]},
        "calibration": {
            "dataset": {"dataset_id": calib_id, "split": "train"},
            "transforms": {"name": "imagenet_classify", "version": "1"},
            "num_samples": 3,
            "num_workers": 0,
        },
    }


def _eval_block(dataset_id: str, split: str) -> dict:
    return {
        "dataset": {"dataset_id": dataset_id, "split": split},
        "transforms": {"name": "imagenet_classify", "version": "1"},
        "image_size": _IMAGE_SIZE,
        "batch_size": 4,
        "num_workers": 0,
    }


@pytest.fixture
def similarity_setup(tmp_path: Path, catalog_db: Path, mlflow_env: Path, tiny_effnet):
    """Register tiny datasets and a checkpoint; write optimize + similarity YAML."""
    from tests.models.conftest import register_folder_dataset, register_local_checkpoint

    gallery = _write_class_folders(tmp_path / "data" / "gallery", 5, seed=1)
    queries = _write_class_folders(tmp_path / "data" / "queries", 2, seed=2)
    gallery_id = register_folder_dataset(gallery, "sim_gallery", num_classes=3)
    query_id = register_folder_dataset(queries, "sim_queries", num_classes=3)

    checkpoint = tmp_path / "ckpt" / "best.pt"
    tiny_effnet.save(str(checkpoint))
    model_uri = register_local_checkpoint("tiny_effnet", checkpoint)

    optimize_path = tmp_path / "configs" / "embedder.yml"
    optimize_path.parent.mkdir(parents=True)
    optimize_path.write_text(
        yaml.safe_dump(
            _optimize_payload(tmp_path, model_uri=model_uri, calib_id=gallery_id)
        )
    )
    similarity = {
        "experiment": {
            "name": "tiny_similarity",
            "output_dir": str(tmp_path / "artifacts" / "similarity"),
        },
        "optimize_config": str(optimize_path),
        "index": _eval_block(gallery_id, "train_fit"),
        "query": _eval_block(query_id, "val"),
        "metrics": {"recall_at": [1, 5], "map_at": 10},
    }
    config_path = tmp_path / "configs" / "similarity.yml"
    config_path.write_text(yaml.safe_dump(similarity))
    return {
        "config_path": config_path,
        "payload": similarity,
        "optimize_path": optimize_path,
        "model_uri": model_uri,
        "gallery_id": gallery_id,
    }


def _repo_state() -> set[str]:
    """Untracked and ignored paths in the checkout, minus test-run noise."""
    out = subprocess.run(
        ["git", "status", "--porcelain", "--ignored", "--untracked-files=all"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    noise = ("__pycache__", ".pytest_cache", ".coverage", ".venv/")
    return {
        line
        for line in out.splitlines()
        if line[:2] in {"??", "!!"} and not any(part in line for part in noise)
    }


def test_load_similarity_config(similarity_setup) -> None:
    from models.optimization.formats import EXPORT_OUTPUT_EMBEDDINGS
    from models.similarity.config import load_similarity_config

    config = load_similarity_config(similarity_setup["config_path"])
    assert config.optimize.export.output == EXPORT_OUTPUT_EMBEDDINGS
    assert config.optimize.model.mlflow_model_uri == similarity_setup["model_uri"]
    assert config.index.dataset.split == "train_fit"
    assert config.query.dataset.split == "val"
    assert config.metrics.recall_at == [1, 5] and config.metrics.map_at == 10

    override = load_similarity_config(
        similarity_setup["config_path"], model_uri="models:/other/7"
    )
    assert override.optimize.model.mlflow_model_uri == "models:/other/7"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p, o: p.update(typo=True), "Unknown config key"),
        (lambda p, o: p["index"].update(typo=1), "Unknown config key"),
        (lambda p, o: p["metrics"].update(typo=1), "Unknown config key"),
        (lambda p, o: p.update(optimize_config=""), "optimize_config must be"),
        (lambda p, o: p["metrics"].update(map_at=0), "positive integer"),
        (lambda p, o: p["metrics"].update(recall_at=[]), "non-empty list"),
        (lambda p, o: p["query"].update(image_size=64), "same transforms"),
        (
            lambda p, o: (
                p["index"].update(image_size=64),
                p["query"].update(image_size=64),
            ),
            "must match the embedder",
        ),
        (lambda p, o: p.update(query=dict(p["index"])), "different splits"),
        (lambda p, o: o["export"].update(output="logits"), "export.output: embeddings"),
        (lambda p, o: o["export"].update(formats=["onnx"]), "must include"),
        (lambda p, o: p.update(mlflow={"enabled": False}), "cannot be false"),
    ],
)
def test_load_similarity_config_rejects_bad_input(
    similarity_setup, tmp_path: Path, mutate, message: str
) -> None:
    from models.similarity.config import load_similarity_config

    payload = json.loads(json.dumps(similarity_setup["payload"]))
    optimize = yaml.safe_load(similarity_setup["optimize_path"].read_text())
    mutate(payload, optimize)
    optimize_path = tmp_path / "bad_embedder.yml"
    optimize_path.write_text(yaml.safe_dump(optimize))
    if payload.get("optimize_config"):
        payload["optimize_config"] = str(optimize_path)
    path = tmp_path / "bad.yml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match=message):
        load_similarity_config(path)


def test_repo_relative_hides_the_checkout_location(tmp_path: Path) -> None:
    from models.provenance import repo_relative

    inside = _REPO_ROOT / "configs" / "similarity" / "demo.yml"
    assert repo_relative(inside) == "configs/similarity/demo.yml"
    outside = tmp_path / "demo.yml"
    assert repo_relative(outside) == str(outside)


def test_similarity_build_end_to_end(similarity_setup, tmp_path: Path) -> None:
    from sqlmodel import select

    from models.db.session import get_session
    from models.db.tables.job_runs import JobRun
    from models.mlflow_tracking.search import search_runs_by_stage
    from models.optimization.report import write_benchmark_report
    from models.similarity.config import load_similarity_config
    from models.similarity.index import load_similarity_index
    from models.similarity.pipeline import run_similarity

    before = _repo_state()
    config = load_similarity_config(similarity_setup["config_path"])
    card_dir = tmp_path / "cards"
    summary = run_similarity(config, card_dir=card_dir)

    # Metrics: three precision pairings, each with recall@1/5 and mAP@10.
    assert set(summary["metrics"]) == {"fp32", "int8", "int8_query_fp32_index"}
    for values in summary["metrics"].values():
        assert set(values) == {"recall_at_1", "recall_at_5", "map_at_10"}
        assert all(0.0 <= value <= 1.0 for value in values.values())

    # The saved artifact loads and finds an indexed image as its own neighbour.
    index_dir = Path(summary["index_dir"])
    assert {p.name for p in index_dir.iterdir()} >= {
        "index.json",
        "embeddings.npy",
        "labels.npy",
        "image_ids.json",
        "model_fp32.onnx",
        "model_int8.onnx",
    }
    index = load_similarity_index(index_dir)
    assert index.count == 12  # 5 per class minus one stratified holdout image
    assert index.embedding_dim == _EMBEDDING_DIM
    assert index.class_names == ["class_0", "class_1", "class_2"]
    assert all(item.startswith("class_") for item in index.image_ids)
    assert index.embedder["model_uri"] == similarity_setup["model_uri"]
    assert index.embedder["output_name"] == EMBEDDING_OUTPUT_NAME
    assert index.preprocessing["recipe"] == "imagenet_classify@1"
    assert index.preprocessing["input_size"] == _IMAGE_SIZE
    assert index.preprocessing["normalize"]["mean"] == [0.485, 0.456, 0.406]

    # Embedding a gallery image with the shipped FP32 graph finds that image.
    session = ort.InferenceSession(
        str(index_dir / "model_fp32.onnx"), providers=["CPUExecutionProvider"]
    )
    from models.data.transforms import load_transform_recipe

    transform = load_transform_recipe("imagenet_classify@1", image_size=_IMAGE_SIZE)
    gallery_root = tmp_path / "data" / "gallery"
    first = gallery_root / index.image_ids[0]
    tensor = transform.val(Image.open(first).convert("RGB")).unsqueeze(0).numpy()
    query = session.run(None, {"input": tensor})[0]
    scores, rows = index.search(query, 1)
    assert rows[0, 0] == 0
    assert scores[0, 0] == pytest.approx(1.0, abs=1e-4)

    metrics_json = json.loads(Path(summary["metrics_path"]).read_text())
    assert metrics_json["index"]["split"] == "train_fit"
    assert metrics_json["query"]["count"] == 6

    card = Path(summary["model_card"]).read_text()
    assert "FP32 index, FP32 queries" in card and "INT8 index, INT8 queries" in card
    assert (card_dir / "tiny_similarity.md").read_text() == card

    # MLflow: a similarity run with flat metrics, linked to the optimize run.
    runs = search_runs_by_stage("similarity")
    assert len(runs) == 1
    run = runs[0]
    assert run.run_id == summary["mlflow_run_id"]
    assert run.tags["embedding_model_uri"] == similarity_setup["model_uri"]
    assert run.tags["source_run_id"] == summary["optimize_mlflow_run_id"]
    assert run.metrics["index_count"] == 12
    assert "int8_recall_at_1_drop" in run.metrics
    optimize_runs = search_runs_by_stage("optimize")
    assert optimize_runs[0].params["export_output"] == "embeddings"
    # Validate / regression must not mistake the embedder export for the
    # classifier's: the only optimize run here is the embedder.
    from models.validation.artifacts import find_optimize_run_for_model

    assert find_optimize_run_for_model(similarity_setup["model_uri"]) is None

    # Catalog: one succeeded similarity job row (and the embedder optimize row).
    with get_session() as session_db:
        jobs = {row.stage: row for row in session_db.exec(select(JobRun)).all()}
    assert jobs["similarity"].status == "succeeded"
    assert jobs["similarity"].mlflow_run_id == summary["mlflow_run_id"]
    assert str(jobs["similarity"].dataset_id) == similarity_setup["gallery_id"]
    assert jobs["optimize"].status == "succeeded"

    # Benchmarks: embedder rows appear without classifier top-1, plus the
    # retrieval section.
    report = write_benchmark_report(output_dir=tmp_path / "benchmarks")
    assert report["similarity_runs"] == 1
    markdown = (tmp_path / "benchmarks" / "comparison.md").read_text()
    assert "## Similarity search" in markdown and "### tiny_similarity" in markdown
    summary_json = json.loads((tmp_path / "benchmarks" / "summary.json").read_text())
    embedder_rows = [r for r in summary_json["rows"] if r["output"] == "embeddings"]
    assert embedder_rows and all(r["top1"] is None for r in embedder_rows)
    assert summary_json["similarity"][0]["index_count"] == 12

    # Nothing was written outside tmp_path.
    assert _repo_state() == before
    assert not (_REPO_ROOT / "datasets").exists()


def test_similarity_failure_marks_job_failed(
    similarity_setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlmodel import select

    from models.db.session import get_session
    from models.db.tables.job_runs import JobRun
    from models.similarity import pipeline
    from models.similarity.config import load_similarity_config

    def boom(*_args, **_kwargs):
        raise RuntimeError("export failed")

    monkeypatch.setattr(pipeline, "run_optimize", boom)
    config = load_similarity_config(similarity_setup["config_path"])
    with pytest.raises(RuntimeError, match="export failed"):
        pipeline.run_similarity(config)
    with get_session() as session_db:
        row = session_db.exec(select(JobRun).where(JobRun.stage == "similarity")).one()
    assert row.status == "failed"
    assert "export failed" in (row.error or "")


def test_cli_refuses_dirty_tree(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from models.similarity import __main__ as cli

    monkeypatch.setattr(cli, "inspect_job_git", lambda *, allow_dirty: None)
    assert cli.main(["--config", "unused.yml"]) == 1
    assert "dirty git tree" in capsys.readouterr().out


def test_cli_wires_config_and_card_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    from types import SimpleNamespace

    from models.similarity import __main__ as cli

    seen: dict = {}
    monkeypatch.setattr(
        cli, "inspect_job_git", lambda *, allow_dirty: (SimpleNamespace(), True)
    )

    def fake_load(path, *, model_uri):
        seen["load"] = (path, model_uri)
        return SimpleNamespace(source_path=Path(path), optimize_config=Path("o.yml"))

    def fake_run(config, *, git, reproducible, card_dir):
        seen["card_dir"] = card_dir
        return {
            "metrics": {"fp32": {"recall_at_1": 0.5}},
            "index_dir": "idx",
            "model_card": "card.md",
            "mlflow_run_id": "run-1",
        }

    monkeypatch.setattr(cli, "load_similarity_config", fake_load)
    monkeypatch.setattr(cli, "run_similarity", fake_run)
    code = cli.main(
        [
            "--config",
            "c.yml",
            "--model-uri",
            "models:/m/2",
            "--card-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert seen == {"load": ("c.yml", "models:/m/2"), "card_dir": tmp_path}
    assert "MLflow run_id=run-1" in capsys.readouterr().out


def test_embed_split_requires_a_graph() -> None:
    from models.similarity.pipeline import embed_split

    with pytest.raises(ValueError, match="at least one"):
        embed_split(None, {})  # type: ignore[arg-type]


def test_image_ids_fall_back_to_split_and_index() -> None:
    """In-memory datasets (CIFAR-100) have no files: ids are split/index."""
    from types import SimpleNamespace

    from models.similarity.pipeline import _image_ids

    eval_cfg = SimpleNamespace(dataset=SimpleNamespace(split="val"))
    dataset = TensorDataset(torch.zeros(3))
    assert _image_ids(eval_cfg, dataset, 2) == ["val/0", "val/1"]
