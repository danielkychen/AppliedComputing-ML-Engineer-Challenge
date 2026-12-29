"""Tests for optimize-run lookup and export artifact download helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from models.mlflow_tracking.search import RunSummary
from models.validation.artifacts import (
    download_export_artifact,
    find_optimize_run_for_model,
    metric_from_optimize_run,
)
from models.validation.metrics import SIZE_MB


def test_artifacts_helpers(tmp_path: Path, mlflow_env: Path):
    matching = RunSummary(
        run_id="r1",
        experiment_id="e",
        run_name="opt",
        status="FINISHED",
        metrics={f"model_onnx__{SIZE_MB}": 3.5, SIZE_MB: 9.0},
        params={"mlflow_model_uri": "models:/old/1"},
        tags={"candidate_model_uri": "models:/demo/2"},
    )
    other = RunSummary(
        run_id="r0",
        experiment_id="e",
        run_name=None,
        status="FINISHED",
        metrics={},
        params={},
        tags={},
    )
    with patch(
        "models.validation.artifacts.search_runs_by_stage",
        return_value=[other, matching],
    ):
        found = find_optimize_run_for_model("models:/demo/2")
        assert found is not None and found.run_id == "r1"
        assert find_optimize_run_for_model("models:/missing/1") is None

    assert metric_from_optimize_run(matching, stem="model_onnx", key=SIZE_MB) == 3.5
    bare = RunSummary(
        run_id="r2",
        experiment_id="e",
        run_name=None,
        status="FINISHED",
        metrics={SIZE_MB: 1.25},
        params={},
        tags={},
    )
    assert metric_from_optimize_run(bare, stem="model_onnx", key=SIZE_MB) == 1.25
    assert metric_from_optimize_run(bare, stem="other", key=SIZE_MB) is None

    export_root = tmp_path / "opt"
    export_root.mkdir(parents=True)
    (export_root / "model.onnx").write_bytes(b"onnx")
    with patch(
        "models.validation.artifacts.download_model_artifacts",
        return_value=export_root,
    ):
        path = download_export_artifact("opt", "model.onnx", dst_dir=tmp_path / "dst")
    assert path.is_file()

    flat = tmp_path / "flat"
    flat.mkdir()
    nested = flat / "deep"
    nested.mkdir()
    (nested / "model_int8.onnx").write_bytes(b"i8")
    with patch(
        "models.validation.artifacts.download_model_artifacts",
        return_value=flat,
    ):
        path = download_export_artifact(
            "opt2", "model_int8.onnx", dst_dir=tmp_path / "dst2"
        )
    assert path.name == "model_int8.onnx"

    empty = tmp_path / "empty"
    empty.mkdir()
    with (
        patch(
            "models.validation.artifacts.download_model_artifacts",
            return_value=empty,
        ),
        pytest.raises(FileNotFoundError, match="Export artifact"),
    ):
        download_export_artifact("opt3", "missing.onnx", dst_dir=tmp_path / "dst3")


def test_find_optimize_run_skips_embedder_exports():
    """The similarity embedder export shares the classifier URI but has no logits."""

    def run(run_id: str, params: dict) -> RunSummary:
        return RunSummary(
            run_id=run_id,
            experiment_id="e",
            run_name=None,
            status="FINISHED",
            metrics={},
            params=params,
            tags={"candidate_model_uri": "models:/demo/2"},
        )

    newest_embedder = run("emb", {"export_output": "embeddings"})
    classifier = run("cls", {"export_output": "logits"})
    legacy = run("old", {})  # runs from before export_output was logged
    with patch(
        "models.validation.artifacts.search_runs_by_stage",
        return_value=[newest_embedder, classifier, legacy],
    ):
        assert find_optimize_run_for_model("models:/demo/2").run_id == "cls"
    with patch(
        "models.validation.artifacts.search_runs_by_stage",
        return_value=[newest_embedder, legacy],
    ):
        assert find_optimize_run_for_model("models:/demo/2").run_id == "old"
