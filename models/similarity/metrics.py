"""Retrieval metrics with class labels as relevance: recall@k and mAP@k.

An indexed image is relevant to a query when it has the query's class label.

- **recall@k**: fraction of queries with at least one relevant image in their
  top ``k`` (the usual "Recall@K" of image-retrieval benchmarks).
- **AP@k**: ``sum_{i<=k} P@i * rel_i / min(k, R)``, where ``R`` is the number
  of relevant images in the index. A query whose class is absent from the
  index scores 0. **mAP@k** is the mean over queries.

scikit-learn has no truncated retrieval AP: ``average_precision_score`` ranks
every indexed item and ``label_ranking_average_precision_score`` is LRAP, so
both would need the full ``(Q, N)`` score matrix and would not stop at ``k``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from models.similarity.index import SimilarityIndex

DEFAULT_RECALL_KS = (1, 5)
DEFAULT_MAP_K = 10


def relevance_matrix(
    query_labels: np.ndarray, retrieved_labels: np.ndarray
) -> np.ndarray:
    """Return ``rel[q, i] = retrieved_labels[q, i] == query_labels[q]``.

    Args:
        query_labels: ``(Q,)`` class ids.
        retrieved_labels: ``(Q, k)`` class ids of the ranked neighbours.

    Returns:
        ``(Q, k)`` boolean matrix.
    """
    queries = np.asarray(query_labels).reshape(-1)
    retrieved = np.asarray(retrieved_labels)
    if retrieved.ndim != 2 or retrieved.shape[0] != queries.shape[0]:
        raise ValueError("retrieved_labels must be (Q, k) with one row per query")
    return retrieved == queries[:, None]


def recall_at_k(relevant: np.ndarray, k: int) -> float:
    """Fraction of queries with a relevant image in the top ``k``.

    Args:
        relevant: ``(Q, K)`` relevance matrix from ``relevance_matrix``.
        k: Cut-off, ``1 <= k <= K``.

    Returns:
        recall@k in ``[0, 1]``.
    """
    _check_cutoff(relevant, k)
    return float(np.mean(np.any(relevant[:, :k], axis=1)))


def mean_average_precision_at_k(
    relevant: np.ndarray, num_relevant: np.ndarray, k: int
) -> float:
    """Mean AP@k (see the module docstring for the definition).

    Args:
        relevant: ``(Q, K)`` relevance matrix from ``relevance_matrix``.
        num_relevant: ``(Q,)`` count of relevant images in the index per query.
        k: Cut-off, ``1 <= k <= K``.

    Returns:
        mAP@k in ``[0, 1]``.
    """
    _check_cutoff(relevant, k)
    hits = relevant[:, :k].astype(np.float64)
    ranks = np.arange(1, k + 1, dtype=np.float64)
    precision_at_i = np.cumsum(hits, axis=1) / ranks
    denominator = np.minimum(np.asarray(num_relevant, dtype=np.float64), k)
    summed = (precision_at_i * hits).sum(axis=1)
    ap = np.divide(
        summed, denominator, out=np.zeros_like(summed), where=denominator > 0
    )
    return float(ap.mean())


def evaluate_retrieval(
    index: SimilarityIndex,
    query_embeddings: np.ndarray,
    query_labels: np.ndarray | Sequence[int],
    *,
    recall_ks: Sequence[int] = DEFAULT_RECALL_KS,
    map_k: int = DEFAULT_MAP_K,
) -> dict[str, float]:
    """Query ``index`` and score the rankings against class labels.

    Args:
        index: Index built over the gallery split.
        query_embeddings: Raw ``(Q, d)`` query embeddings.
        query_labels: ``Q`` class ids.
        recall_ks: Cut-offs for recall@k.
        map_k: Cut-off for mAP@k.

    Returns:
        ``{"recall_at_<k>": …, "map_at_<map_k>": …}``.
    """
    labels = np.asarray(query_labels, dtype=np.int64).reshape(-1)
    depth = max(max(recall_ks), int(map_k))
    if depth > index.count:
        raise ValueError(f"k={depth} exceeds the {index.count} indexed images")
    _scores, neighbours = index.search(query_embeddings, depth)
    relevant = relevance_matrix(labels, index.labels[neighbours])
    class_ids, class_counts = np.unique(index.labels, return_counts=True)
    counts = dict(zip(class_ids.tolist(), class_counts.tolist(), strict=True))
    num_relevant = np.asarray([counts.get(int(label), 0) for label in labels])
    metrics = {f"recall_at_{k}": recall_at_k(relevant, int(k)) for k in recall_ks}
    metrics[f"map_at_{map_k}"] = mean_average_precision_at_k(
        relevant, num_relevant, int(map_k)
    )
    return metrics


def _check_cutoff(relevant: np.ndarray, k: int) -> None:
    if relevant.ndim != 2:
        raise ValueError("relevance matrix must be 2-D (Q, K)")
    if not 1 <= int(k) <= relevant.shape[1]:
        raise ValueError(f"k={k} must be in [1, {relevant.shape[1]}]")
