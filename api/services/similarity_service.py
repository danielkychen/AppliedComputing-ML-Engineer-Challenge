"""Image similarity search over a loaded F5 index (G14).

A query runs the shared inference steps: :func:`preprocess_image` with the
index's ``preprocessing`` block, the embedder graph through
:func:`run_with_fallback` (INT8 → FP32 fallback, breakers, latency metric),
and the result cache. :meth:`SimilarityIndex.search` then L2-normalises the
embedding and returns the nearest catalog rows by cosine similarity.

Similarity queries are not written to the prediction log: the log is keyed
on catalog models, and an index has no catalog row of its own.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from api.exceptions import APIError
from api.models.responses import SimilarityResponse, similarity_response
from api.services.cache_service import InferenceCacheRequest, RunResult, run_with_cache
from api.services.fallback import run_with_fallback
from api.services.inference_service import (
    RequestWithState,
    preprocess_image,
    resolve_serving_bundle,
    set_access_log_fields,
    set_access_log_result,
)
from api.services.model_service import ModelService, SimilarityBundle


def run_similar(bundle: SimilarityBundle, image: Image.Image, *, k: int) -> RunResult:
    """Embed ``image`` and return its ``k`` nearest catalog images.

    Args:
        bundle: Loaded similarity bundle.
        image: RGB PIL image.
        k: Neighbours to return, capped at the index size.

    Returns:
        ``(result, top_score, latency_ms)``, the shape the result cache
        stores. ``result`` holds the neighbours, the index size, and the
        format that answered.

    Raises:
        ModelUnavailable: No embedder format can serve (G5).
    """
    prepared = preprocess_image(bundle, image)
    run = run_with_fallback(bundle, prepared.tensor)
    embedding = np.asarray(run.outputs[0], dtype=np.float32).reshape(1, -1)
    index = bundle.index
    if embedding.shape[1] != index.embedding_dim:
        raise APIError(
            f"Embedder {bundle.name}/{bundle.version} returned "
            f"{embedding.shape[1]} values; the index holds "
            f"{index.embedding_dim}-d embeddings",
            code="internal_error",
            status_code=500,
        )
    scores, rows = index.search(embedding, k)
    class_names = index.class_names or []
    neighbors = []
    for rank, (score, row) in enumerate(zip(scores[0], rows[0], strict=True), 1):
        label = int(index.labels[row])
        neighbors.append(
            {
                "rank": rank,
                "image_id": index.image_ids[row],
                "score": float(score),
                "label": label,
                "label_name": (
                    class_names[label] if 0 <= label < len(class_names) else None
                ),
            }
        )
    result = {
        "task": "similar",
        "neighbors": neighbors,
        "index_size": index.count,
        "format": run.session.format,
        "degraded": run.degraded,
        "version": bundle.version,
    }
    return result, float(scores[0][0]), run.latency_ms


def find_similar(
    *,
    request: RequestWithState,
    service: ModelService,
    image: Image.Image,
    name: str | None,
    version: str | None,
    k: int,
    cache: InferenceCacheRequest | None = None,
) -> SimilarityResponse:
    """Resolve the similarity bundle, search (through the cache), and respond.

    Args:
        request: Current HTTP request, for the access-log fields.
        service: Startup-loaded model registry.
        image: Decoded RGB upload.
        name: Optional similarity bundle name; required when several are
            loaded.
        version: Optional bundle version.
        k: Neighbours to return.
        cache: Optional result cache bound to this upload (G10).

    Returns:
        The nearest catalog images, most similar first.

    Raises:
        ModelNotFound: No similarity bundle (or version) is loaded.
        InvalidRequest: Several similarity bundles are loaded and ``name``
            is unset.
    """
    bundle = resolve_serving_bundle(
        service, model_kind="similarity", name=name, version=version
    )
    if not isinstance(bundle, SimilarityBundle):  # pragma: no cover - loader invariant
        raise APIError(
            f"{bundle.name}/{bundle.version} is not a similarity bundle",
            code="internal_error",
            status_code=500,
        )
    set_access_log_fields(request, bundle)
    (result, _score, latency_ms), cached = run_with_cache(
        cache, bundle, lambda: run_similar(bundle, image, k=k)
    )
    set_access_log_result(request, result)
    request.state.cache_hit = cached
    return similarity_response(
        bundle=bundle, result=result, latency_ms=latency_ms, cached=cached
    )
