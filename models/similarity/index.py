"""Cosine nearest-neighbour index over L2-normalised image embeddings.

This module imports only NumPy and scikit-learn, so a serving process can
load a saved index without PyTorch or the training code.

On-disk format (``INDEX_FORMAT_VERSION`` 1), one directory:

- ``index.json``: manifest. ``format_version``, ``metric`` (``cosine``),
  ``normalized`` (``true``), ``count``, ``embedding_dim``, ``dtype``
  (``float32``), ``class_names`` (label id → name, or ``null``), ``embedder``
  (identity of the model that produced the embeddings), ``preprocessing``
  (the eval transform the query image must go through) and ``files``.
- ``embeddings.npy``: ``float32`` array ``(count, embedding_dim)``, each row
  L2-normalised.
- ``labels.npy``: ``int64`` array ``(count,)`` of class ids.
- ``image_ids.json``: list of ``count`` stable image ids (paths relative to
  the dataset root), in row order.

Search is exact: on unit rows, cosine similarity is a plain dot product.
scikit-learn's ``NearestNeighbors(metric="cosine")`` returns the same
neighbours, but it copies and re-normalises the whole matrix on every query,
which dominates the time of a single-image search.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import normalize
from sklearn.utils import gen_batches
from sklearn.utils.extmath import row_norms

INDEX_FORMAT_VERSION = 1
INDEX_MANIFEST_NAME = "index.json"
INDEX_EMBEDDINGS_NAME = "embeddings.npy"
INDEX_LABELS_NAME = "labels.npy"
INDEX_IMAGE_IDS_NAME = "image_ids.json"
INDEX_METRIC = "cosine"

# Queries scored per matrix product. Each one needs a row of ``count`` scores
# and ``count`` sort positions, so this bounds memory when a whole split is
# searched (about 280 MB for 90,000 indexed images).
SEARCH_BATCH_SIZE = 256
# Largest distance from 1 accepted for the norm of a stored row.
UNIT_NORM_TOLERANCE = 1e-3
# scikit-learn's ``normalize`` treats shorter rows as zero and does not scale
# them. Their dot products are negligible, so they match nothing.
ZERO_NORM_CUTOFF = 10 * float(np.finfo(np.float32).eps)


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    """Return ``float32`` rows scaled to unit L2 norm (near-zero rows are kept).

    Args:
        embeddings: ``(N, d)`` array.

    Returns:
        ``(N, d)`` ``float32`` array.

    Raises:
        ValueError: ``embeddings`` is not 2-D or holds non-finite values.
    """
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("embeddings must be 2-D (N, d)")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("embeddings contain non-finite values")
    return normalize(matrix, norm="l2", axis=1).astype(np.float32, copy=False)


@dataclass(frozen=True, eq=False)
class SimilarityIndex:
    """Embeddings, labels and ids of the indexed images, plus their provenance.

    Build one with ``SimilarityIndex.build`` (normalises the rows) or
    ``load_similarity_index``. ``search`` returns cosine similarities.
    """

    embeddings: np.ndarray
    labels: np.ndarray
    image_ids: list[str]
    class_names: list[str] | None = None
    embedder: dict[str, Any] = field(default_factory=dict)
    preprocessing: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check shapes and that every row is L2-normalised (or near zero)."""
        if self.embeddings.ndim != 2 or self.embeddings.dtype != np.float32:
            raise ValueError("embeddings must be a 2-D float32 array")
        count = int(self.embeddings.shape[0])
        if count < 1:
            raise ValueError("A similarity index needs at least one embedding")
        if self.labels.shape != (count,):
            raise ValueError(
                f"labels shape {self.labels.shape} does not match {count} embeddings"
            )
        if len(self.image_ids) != count:
            raise ValueError(f"{len(self.image_ids)} image ids for {count} embeddings")
        norms = row_norms(self.embeddings)
        is_unit = np.abs(norms - 1.0) <= UNIT_NORM_TOLERANCE
        if not np.all(is_unit | (norms < ZERO_NORM_CUTOFF)):
            raise ValueError("embeddings must be finite and L2-normalised")

    @classmethod
    def build(
        cls,
        embeddings: np.ndarray,
        labels: np.ndarray | Sequence[int],
        image_ids: Sequence[str],
        *,
        class_names: Sequence[str] | None = None,
        embedder: Mapping[str, Any] | None = None,
        preprocessing: Mapping[str, Any] | None = None,
    ) -> SimilarityIndex:
        """L2-normalise raw embeddings and build an index.

        Args:
            embeddings: Raw ``(N, d)`` penultimate-layer features.
            labels: ``N`` class ids.
            image_ids: ``N`` stable image ids, in row order.
            class_names: Optional class id → name list.
            embedder: Identity of the embedding model (URIs, catalog id, …).
            preprocessing: Eval transform a query must go through.

        Returns:
            The index.
        """
        return cls(
            embeddings=l2_normalize(embeddings),
            labels=np.asarray(labels, dtype=np.int64).reshape(-1),
            image_ids=[str(item) for item in image_ids],
            class_names=list(class_names) if class_names is not None else None,
            embedder=dict(embedder or {}),
            preprocessing=dict(preprocessing or {}),
        )

    @property
    def count(self) -> int:
        """Number of indexed images."""
        return int(self.embeddings.shape[0])

    @property
    def embedding_dim(self) -> int:
        """Embedding width."""
        return int(self.embeddings.shape[1])

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the ``k`` most similar indexed images for each query.

        Args:
            queries: Raw ``(Q, d)`` query embeddings; normalised here.
            k: Neighbours per query, capped at ``count``.

        Returns:
            ``(scores, indices)``, both ``(Q, k)``. ``scores`` are cosine
            similarities, highest first; ``indices`` are index rows.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        normalized = l2_normalize(queries)
        if normalized.shape[1] != self.embedding_dim:
            raise ValueError(
                f"query dim {normalized.shape[1]} != index dim {self.embedding_dim}"
            )
        depth = min(int(k), self.count)
        scores = np.empty((len(normalized), depth), dtype=np.float32)
        indices = np.empty((len(normalized), depth), dtype=np.int64)
        for batch in gen_batches(len(normalized), SEARCH_BATCH_SIZE):
            similarities = normalized[batch] @ self.embeddings.T
            # Select the top rows first, so only ``depth`` of them are sorted.
            top = np.argpartition(similarities, -depth, axis=1)[:, -depth:]
            top_scores = np.take_along_axis(similarities, top, axis=1)
            order = np.argsort(-top_scores, axis=1)
            indices[batch] = np.take_along_axis(top, order, axis=1)
            scores[batch] = np.take_along_axis(top_scores, order, axis=1)
        # Rounding can push a float32 dot product just outside [-1, 1].
        return np.clip(scores, -1.0, 1.0), indices

    def manifest(self) -> dict[str, Any]:
        """Return the ``index.json`` payload."""
        return {
            "format_version": INDEX_FORMAT_VERSION,
            "metric": INDEX_METRIC,
            "normalized": True,
            "count": self.count,
            "embedding_dim": self.embedding_dim,
            "dtype": "float32",
            "class_names": self.class_names,
            "embedder": self.embedder,
            "preprocessing": self.preprocessing,
            "files": {
                "embeddings": INDEX_EMBEDDINGS_NAME,
                "labels": INDEX_LABELS_NAME,
                "image_ids": INDEX_IMAGE_IDS_NAME,
            },
        }

    def save(self, directory: Path | str) -> dict[str, Path]:
        """Write the index files into ``directory``.

        Args:
            directory: Output directory, created if needed.

        Returns:
            File role → written path.
        """
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        paths = {
            "manifest": out / INDEX_MANIFEST_NAME,
            "embeddings": out / INDEX_EMBEDDINGS_NAME,
            "labels": out / INDEX_LABELS_NAME,
            "image_ids": out / INDEX_IMAGE_IDS_NAME,
        }
        np.save(paths["embeddings"], self.embeddings)
        np.save(paths["labels"], self.labels)
        paths["image_ids"].write_text(json.dumps(self.image_ids) + "\n")
        paths["manifest"].write_text(json.dumps(self.manifest(), indent=2) + "\n")
        return paths


def load_similarity_index(directory: Path | str) -> SimilarityIndex:
    """Load an index written by ``SimilarityIndex.save``.

    Args:
        directory: Index directory containing ``index.json``.

    Returns:
        The index, ready to ``search``.

    Raises:
        FileNotFoundError: ``index.json`` or a data file is missing.
        ValueError: Unsupported format version or inconsistent files.
    """
    root = Path(directory)
    manifest = json.loads((root / INDEX_MANIFEST_NAME).read_text())
    version = manifest.get("format_version")
    if version != INDEX_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported similarity index format_version {version!r} "
            f"(expected {INDEX_FORMAT_VERSION})"
        )
    if manifest.get("metric") != INDEX_METRIC or not manifest.get("normalized"):
        raise ValueError("Similarity index must be L2-normalised with cosine metric")
    files = manifest.get("files") or {}
    embeddings = np.load(root / files.get("embeddings", INDEX_EMBEDDINGS_NAME))
    labels = np.load(root / files.get("labels", INDEX_LABELS_NAME))
    image_ids = json.loads(
        (root / files.get("image_ids", INDEX_IMAGE_IDS_NAME)).read_text()
    )
    index = SimilarityIndex(
        embeddings=np.asarray(embeddings, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        image_ids=[str(item) for item in image_ids],
        class_names=manifest.get("class_names"),
        embedder=dict(manifest.get("embedder") or {}),
        preprocessing=dict(manifest.get("preprocessing") or {}),
    )
    if (index.count, index.embedding_dim) != (
        manifest.get("count"),
        manifest.get("embedding_dim"),
    ):
        raise ValueError("Similarity index files do not match index.json")
    return index
