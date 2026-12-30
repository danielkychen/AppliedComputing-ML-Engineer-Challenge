"""Similarity index and retrieval metrics (NumPy / scikit-learn only)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from models.similarity.index import (
    INDEX_FORMAT_VERSION,
    INDEX_MANIFEST_NAME,
    SEARCH_BATCH_SIZE,
    SimilarityIndex,
    l2_normalize,
    load_similarity_index,
)
from models.similarity.metrics import (
    evaluate_retrieval,
    mean_average_precision_at_k,
    recall_at_k,
    relevance_matrix,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _toy_index() -> SimilarityIndex:
    # Two tight clusters on the x and y axes plus one diagonal point.
    embeddings = np.array(
        [
            [10.0, 0.1, 0.0],  # 0: class 0
            [9.0, -0.2, 0.0],  # 1: class 0
            [0.1, 5.0, 0.0],  # 2: class 1
            [-0.1, 7.0, 0.1],  # 3: class 1
            [1.0, 1.0, 0.0],  # 4: class 2
        ]
    )
    return SimilarityIndex.build(
        embeddings,
        [0, 0, 1, 1, 2],
        [f"img_{i}.png" for i in range(5)],
        class_names=["a", "b", "c"],
        embedder={"model_uri": "models:/toy/1"},
        preprocessing={"recipe": "toy@1", "input_size": 8},
    )


def test_l2_normalize_unit_rows_and_zero_rows() -> None:
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[0], [0.6, 0.8], rtol=1e-6)
    np.testing.assert_array_equal(out[1], [0.0, 0.0])


@pytest.mark.parametrize(
    "bad",
    [np.zeros(3), np.array([[np.nan, 1.0]]), np.array([[np.inf, 1.0]])],
)
def test_l2_normalize_rejects_bad_input(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        l2_normalize(bad)


def test_search_returns_known_nearest_neighbour_first() -> None:
    index = _toy_index()
    # Scaled copy of row 3: cosine similarity 1 with row 3 despite its norm.
    scores, rows = index.search(np.array([[-0.2, 14.0, 0.2], [5.0, 0.0, 0.0]]), 3)
    assert rows[0, 0] == 3
    assert rows[1, 0] in {0, 1}
    assert scores[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(scores, axis=1) <= 1e-7)  # highest similarity first
    assert scores.dtype == np.float32 and rows.dtype == np.int64


def test_search_caps_k_and_validates_queries() -> None:
    index = _toy_index()
    _scores, rows = index.search(np.ones((1, 3)), 50)
    assert rows.shape == (1, index.count)
    with pytest.raises(ValueError, match="k must be"):
        index.search(np.ones((1, 3)), 0)
    with pytest.raises(ValueError, match="query dim"):
        index.search(np.ones((1, 4)), 1)


def test_search_matches_scikit_learn_across_batches() -> None:
    """The dot-product search ranks exactly like brute-force cosine k-NN."""
    rng = np.random.default_rng(0)
    index = SimilarityIndex.build(
        rng.normal(size=(500, 16)), np.zeros(500), [str(i) for i in range(500)]
    )
    queries = rng.normal(size=(SEARCH_BATCH_SIZE + 3, 16))
    scores, rows = index.search(queries, 10)

    reference = NearestNeighbors(metric="cosine", algorithm="brute")
    distances, expected = reference.fit(index.embeddings).kneighbors(queries, 10)
    np.testing.assert_array_equal(rows, expected)
    np.testing.assert_allclose(scores, 1.0 - distances, atol=1e-6)


def test_search_scores_stay_within_cosine_bounds() -> None:
    """The API documents scores of at most 1, so rounding must not exceed it."""
    embeddings = np.random.default_rng(0).normal(size=(200, 64))
    index = SimilarityIndex.build(
        embeddings, np.zeros(200), [str(i) for i in range(200)]
    )
    raw = index.embeddings @ index.embeddings.T
    assert raw.max() > 1.0  # the case this test guards against does occur
    scores, rows = index.search(embeddings, 1)
    assert scores.max() <= 1.0
    np.testing.assert_array_equal(rows[:, 0], np.arange(200))


def test_search_scores_a_zero_query_as_unrelated() -> None:
    scores, _rows = _toy_index().search(np.zeros((1, 3)), 2)
    np.testing.assert_array_equal(scores, [[0.0, 0.0]])


@pytest.mark.parametrize("bad", [2.0, np.nan])
def test_index_rejects_rows_that_are_not_normalised(bad: float) -> None:
    """A dot product over such rows would rank by length, not by direction."""
    embeddings = np.eye(3, dtype=np.float32)
    embeddings[1, 1] = bad
    with pytest.raises(ValueError, match="L2-normalised"):
        SimilarityIndex(
            embeddings=embeddings,
            labels=np.zeros(3, dtype=np.int64),
            image_ids=list("abc"),
        )


def test_index_accepts_near_zero_rows() -> None:
    """``normalize`` leaves such rows unscaled; they must not outrank a match."""
    index = SimilarityIndex.build([[1e-13, 0.0], [3.0, 4.0]], [0, 1], ["a", "b"])
    scores, rows = index.search(np.array([[1.0, 0.1]]), 2)
    assert rows.tolist() == [[1, 0]]
    assert scores[0, 1] == pytest.approx(0.0, abs=1e-6)


def test_index_rejects_inconsistent_rows() -> None:
    embeddings = l2_normalize(np.eye(3))
    with pytest.raises(ValueError, match="labels shape"):
        SimilarityIndex(
            embeddings=embeddings, labels=np.zeros(2), image_ids=list("abc")
        )
    with pytest.raises(ValueError, match="image ids"):
        SimilarityIndex(
            embeddings=embeddings, labels=np.zeros(3, dtype=np.int64), image_ids=["a"]
        )
    with pytest.raises(ValueError, match="float32"):
        SimilarityIndex(
            embeddings=np.eye(3),
            labels=np.zeros(3, dtype=np.int64),
            image_ids=list("abc"),
        )
    with pytest.raises(ValueError, match="at least one"):
        SimilarityIndex(
            embeddings=np.zeros((0, 3), dtype=np.float32),
            labels=np.zeros(0, dtype=np.int64),
            image_ids=[],
        )


def test_index_round_trips_through_save_and_load(tmp_path: Path) -> None:
    index = _toy_index()
    paths = index.save(tmp_path / "index")
    assert set(paths) == {"manifest", "embeddings", "labels", "image_ids"}

    manifest = json.loads(paths["manifest"].read_text())
    assert manifest["format_version"] == INDEX_FORMAT_VERSION
    assert manifest["metric"] == "cosine" and manifest["normalized"] is True
    assert manifest["dtype"] == "float32"
    assert manifest["embedder"] == {"model_uri": "models:/toy/1"}
    assert np.load(paths["embeddings"]).dtype == np.float32

    loaded = load_similarity_index(tmp_path / "index")
    np.testing.assert_array_equal(loaded.embeddings, index.embeddings)
    np.testing.assert_array_equal(loaded.labels, index.labels)
    assert loaded.image_ids == index.image_ids
    assert loaded.class_names == ["a", "b", "c"]
    assert loaded.preprocessing == {"recipe": "toy@1", "input_size": 8}
    query = np.array([[0.0, 3.0, 0.0]])
    assert loaded.search(query, 2)[1].tolist() == index.search(query, 2)[1].tolist()


def test_load_rejects_unknown_format_and_mismatched_files(tmp_path: Path) -> None:
    root = tmp_path / "index"
    _toy_index().save(root)
    manifest_path = root / INDEX_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())

    manifest_path.write_text(json.dumps({**manifest, "format_version": 99}))
    with pytest.raises(ValueError, match="format_version"):
        load_similarity_index(root)

    manifest_path.write_text(json.dumps({**manifest, "metric": "euclidean"}))
    with pytest.raises(ValueError, match="cosine"):
        load_similarity_index(root)

    manifest_path.write_text(json.dumps({**manifest, "count": 4}))
    with pytest.raises(ValueError, match="do not match"):
        load_similarity_index(root)


def test_index_module_loads_without_torch(tmp_path: Path) -> None:
    """The API serves the index: loading it must not import torch."""
    _toy_index().save(tmp_path / "index")
    code = (
        "import sys\n"
        "from models.similarity.index import load_similarity_index\n"
        f"index = load_similarity_index({str(tmp_path / 'index')!r})\n"
        "assert index.count == 5\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_recall_and_map_match_hand_computed_values() -> None:
    # Ranked relevance for three queries, and their relevant counts in the index.
    relevant = np.array(
        [
            [True, False, True],  # hits at ranks 1 and 3, 2 relevant in index
            [False, True, False],  # hit at rank 2, 2 relevant
            [False, False, False],  # no hit, 1 relevant
        ]
    )
    num_relevant = np.array([2, 2, 1])
    assert recall_at_k(relevant, 1) == pytest.approx(1 / 3)
    assert recall_at_k(relevant, 2) == pytest.approx(2 / 3)
    assert recall_at_k(relevant, 3) == pytest.approx(2 / 3)
    # AP@3: q0 = (1/1 + 2/3) / 2 = 5/6; q1 = (1/2) / 2 = 1/4; q2 = 0.
    assert mean_average_precision_at_k(relevant, num_relevant, 3) == pytest.approx(
        (5 / 6 + 1 / 4 + 0) / 3
    )
    # AP@1: only q0 scores, 1 / min(1, 2).
    assert mean_average_precision_at_k(relevant, num_relevant, 1) == pytest.approx(
        1 / 3
    )


def test_map_scores_zero_when_query_class_is_absent() -> None:
    relevant = np.array([[False, False]])
    assert mean_average_precision_at_k(relevant, np.array([0]), 2) == 0.0


def test_metric_cutoffs_are_validated() -> None:
    relevant = np.zeros((2, 3), dtype=bool)
    with pytest.raises(ValueError, match="k=4"):
        recall_at_k(relevant, 4)
    with pytest.raises(ValueError, match="k=0"):
        mean_average_precision_at_k(relevant, np.ones(2), 0)
    with pytest.raises(ValueError, match="2-D"):
        recall_at_k(np.zeros(3, dtype=bool), 1)
    with pytest.raises(ValueError, match="one row per query"):
        relevance_matrix(np.zeros(2), np.zeros((3, 1)))


def test_evaluate_retrieval_on_toy_index() -> None:
    index = _toy_index()
    queries = np.array(
        [
            [8.0, 0.0, 0.0],  # class 0: ranks 0, 1 (class 0) then 4
            [0.0, 6.0, 0.0],  # class 1: ranks 3/2 (class 1) then 4
            [2.0, 2.1, 0.0],  # class 2: diagonal row 4 first
            [0.0, 0.0, 1.0],  # class 3: not in the index
        ]
    )
    metrics = evaluate_retrieval(
        index, queries, [0, 1, 2, 3], recall_ks=[1, 2], map_k=3
    )
    assert metrics["recall_at_1"] == pytest.approx(3 / 4)
    assert metrics["recall_at_2"] == pytest.approx(3 / 4)
    assert metrics["map_at_3"] == pytest.approx(3 / 4)


def test_evaluate_retrieval_rejects_k_beyond_index() -> None:
    with pytest.raises(ValueError, match="exceeds"):
        evaluate_retrieval(_toy_index(), np.ones((1, 3)), [0], map_k=10)


def test_failed_rebuild_keeps_the_previous_index(tmp_path: Path) -> None:
    """A rebuild that fails part-way leaves the last good index in place."""
    from models.similarity.pipeline import FP32, save_index_artifact

    graph = tmp_path / "model.onnx"
    graph.write_bytes(b"not a real graph")
    target = tmp_path / "out" / "index"
    save_index_artifact(_toy_index(), {FP32: graph}, target)
    before = sorted(p.name for p in target.iterdir())

    with pytest.raises(FileNotFoundError):
        save_index_artifact(_toy_index(), {FP32: tmp_path / "missing.onnx"}, target)

    assert sorted(p.name for p in target.iterdir()) == before
    assert load_similarity_index(target).embeddings.shape == (5, 3)
    assert sorted(p.name for p in target.parent.iterdir()) == ["index"]
