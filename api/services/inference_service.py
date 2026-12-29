"""ONNX Runtime inference helpers for the classify, detect and similar routes."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np
from PIL import Image
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session

from api.exceptions import APIError, InvalidRequest, ModelNotFound
from api.middleware.monitoring import inc_prediction_log_failure
from api.models.responses import (
    InferenceResponse,
    response_from_bundle,
    response_from_replay,
)
from api.services.cache_service import (
    InferenceCacheRequest,
    run_with_cache,
    sha256_json,
)
from api.services.fallback import run_with_fallback, serving_format
from api.services.model_service import (
    AmbiguousBundleRequest,
    BundleNotFound,
    CatalogEntry,
    LoadedBundle,
    ModelService,
    ModelTask,
)
from api.utils.logging import get_request_id
from models.db.repositories.models import (
    ModelNotFoundError,
    get_model_by_id,
)
from models.db.repositories.predictions import (
    find_idempotent_prediction,
    insert_prediction,
)
from models.db.tables.models import ModelRecord
from models.db.tables.predictions import Prediction, PredictionCreate

logger = logging.getLogger(__name__)

ModelKind = ModelTask
InferenceRunner = Callable[
    [LoadedBundle, Image.Image],
    tuple[dict[str, Any], float | None, float],
]


class RequestWithState(Protocol):
    """Minimal request shape used to set access-log fields on ``state``."""

    state: Any


@dataclass(frozen=True)
class LetterboxInfo:
    """Letterbox scale and padding used to map boxes back to the source image.

    ``gain_x`` and ``gain_y`` are the rounded resize ratios Ultralytics uses
    when scaling boxes. They are omitted only by older callers, which fall
    back to ``scale``.
    """

    scale: float
    pad_x: int
    pad_y: int
    orig_width: int
    orig_height: int
    input_width: int
    input_height: int
    gain_x: float | None = None
    gain_y: float | None = None


@dataclass(frozen=True)
class PreprocessResult:
    """Batched CHW float32 tensor plus optional letterbox geometry."""

    tensor: np.ndarray
    letterbox: LetterboxInfo | None


def resolve_serving_bundle(
    service: ModelService,
    *,
    model_kind: ModelKind,
    model_id: str | None = None,
    name: str | None = None,
    version: str | None = None,
) -> LoadedBundle:
    """Resolve a loaded ONNX bundle for an inference request.

    Args:
        service: Startup-loaded model registry.
        model_kind: ``classification``, ``object_detection`` or ``similarity``.
        model_id: Optional catalog id from ``metadata.json``.
        name: Optional bundle name.
        version: Optional bundle version.

    Returns:
        Matching loaded bundle.

    Raises:
        ModelNotFound: No loaded bundle matches the request.
        InvalidRequest: The request does not pin a unique model.
    """
    try:
        return service.get(
            task=model_kind,
            name=name,
            version=version,
            model_id=model_id,
        )
    except BundleNotFound as exc:
        raise ModelNotFound(str(exc)) from exc
    except AmbiguousBundleRequest as exc:
        raise InvalidRequest(str(exc)) from exc


def merge_model_name(*, model: str | None, name: str | None) -> str | None:
    """Combine the ``model`` form field with its older alias ``name``.

    Args:
        model: Bundle name from the ``model`` field.
        name: Bundle name from the ``name`` field, kept for older clients.

    Returns:
        The requested bundle name, or ``None`` when neither field is set.

    Raises:
        InvalidRequest: Both fields are set to different names.
    """
    model_v = (model or "").strip() or None
    name_v = (name or "").strip() or None
    if model_v and name_v and model_v != name_v:
        raise InvalidRequest(
            f"model={model_v!r} and name={name_v!r} disagree; send only model"
        )
    return model_v or name_v


def preprocess_image(bundle: LoadedBundle, image: Image.Image) -> PreprocessResult:
    """Build a model input tensor from the bundle's resize and normalize terms.

    The terms come from ``metadata.json``, or from ``index.json``'s
    ``preprocessing`` block for a similarity bundle
    (:attr:`LoadedBundle.preprocessing`).

    Args:
        bundle: Loaded serving bundle.
        image: RGB PIL image.

    Returns:
        Batched NCHW float32 array and letterbox info for detectors.
    """
    rgb = image.convert("RGB")
    resize = bundle.preprocessing["resize"]
    normalize = bundle.preprocessing["normalize"]
    height = int(resize["height"])
    width = int(resize["width"])
    mode = str(resize.get("mode") or "resize")
    letterbox: LetterboxInfo | None = None

    if mode == "letterbox":
        fill = int(resize.get("fill", 114))
        array, letterbox = _letterbox_rgb(rgb, height=height, width=width, fill=fill)
    else:
        rgb_array = np.asarray(rgb, dtype=np.uint8)
        resized = cv2.resize(
            rgb_array,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        array = np.asarray(resized, dtype=np.float32)

    max_pixel = float(normalize.get("max_pixel_value", 255.0))
    mean = np.asarray(normalize["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(normalize["std"], dtype=np.float32).reshape(1, 1, 3)
    scaled = array / max_pixel
    normalized = (scaled - mean) / std
    chw = np.transpose(normalized, (2, 0, 1)).astype(np.float32, copy=False)
    tensor = np.expand_dims(chw, axis=0)
    return PreprocessResult(tensor=tensor, letterbox=letterbox)


def run_classify(
    bundle: LoadedBundle,
    image: Image.Image,
    *,
    top_k: int = 5,
) -> tuple[dict[str, Any], float | None, float]:
    """Run classifier ONNX inference; return payload, confidence, latency_ms.

    Args:
        bundle: Loaded classification bundle.
        image: RGB PIL image.
        top_k: Number of top classes to return.

    Returns:
        ``(prediction, top1_confidence, latency_ms)``.

    Raises:
        ModelUnavailable: No format of the version can serve.
    """
    prepared = preprocess_image(bundle, image)
    result = run_with_fallback(bundle, prepared.tensor)
    logits = np.asarray(result.outputs[0], dtype=np.float32)
    if logits.ndim == 2:
        logits = logits[0]
    elif logits.ndim != 1:
        logits = np.reshape(logits, (-1,))
    probs = _softmax(logits)
    k = max(1, min(int(top_k), int(probs.size)))
    indices = np.argsort(-probs)[:k]
    labels = bundle.class_labels
    top = []
    for idx in indices.tolist():
        label_name = labels[idx] if 0 <= idx < len(labels) else None
        top.append(
            {
                "label": int(idx),
                "label_name": label_name,
                "confidence": float(probs[idx]),
            }
        )
    best = top[0]
    payload = {
        "task": "classify",
        "label": best["label"],
        "label_name": best["label_name"],
        "confidence": best["confidence"],
        "top_k": top,
        "num_classes": int(probs.size),
        "format": result.session.format,
        "degraded": result.degraded,
        "version": bundle.version,
    }
    return payload, float(best["confidence"]), result.latency_ms


def run_detect(
    bundle: LoadedBundle,
    image: Image.Image,
    *,
    conf: float = 0.25,
    iou: float = 0.45,
) -> tuple[dict[str, Any], float | None, float]:
    """Run detector ONNX inference with NumPy decode and OpenCV NMS.

    Args:
        bundle: Loaded object-detection bundle.
        image: RGB PIL image.
        conf: Confidence threshold.
        iou: IoU threshold for NMS.

    Returns:
        ``(prediction, max_confidence, latency_ms)``.

    Raises:
        ModelUnavailable: No format of the version can serve.
    """
    prepared = preprocess_image(bundle, image)
    if prepared.letterbox is None:
        raise APIError(
            "Detector bundle is missing letterbox preprocess metadata",
            code="internal_error",
            status_code=500,
        )
    result = run_with_fallback(bundle, prepared.tensor)
    raw = np.asarray(result.outputs[0], dtype=np.float32)
    detections = decode_yolo_nms(
        raw,
        conf_thres=float(conf),
        iou_thres=float(iou),
        class_labels=bundle.class_labels,
        letterbox=prepared.letterbox,
    )
    max_conf = max((det["confidence"] for det in detections), default=None)
    payload = {
        "task": "detect",
        "detections": detections,
        "count": len(detections),
        "format": result.session.format,
        "degraded": result.degraded,
        "version": bundle.version,
    }
    return payload, max_conf, result.latency_ms


def decode_yolo_nms(
    prediction: np.ndarray,
    *,
    conf_thres: float,
    iou_thres: float,
    class_labels: list[str],
    letterbox: LetterboxInfo | None = None,
    max_det: int = 300,
) -> list[dict[str, Any]]:
    """Decode a YOLO ONNX output tensor and apply class-aware OpenCV NMS.

    Accepts Ultralytics-style outputs with shape ``(1, 4+nc, N)`` or
    ``(1, N, 4+nc)`` (xywh plus class scores).

    Args:
        prediction: Raw model output.
        conf_thres: Minimum confidence.
        iou_thres: NMS IoU threshold.
        class_labels: Class names aligned with score channels.
        letterbox: Optional geometry for mapping boxes to the source image.
        max_det: Maximum detections to keep.

    Returns:
        Detections as ``label``, ``label_name``, ``confidence``, ``bbox_xyxy``.
    """
    preds = _normalize_yolo_output(prediction, num_classes=len(class_labels))
    if preds.size == 0:
        return []

    boxes_xywh = preds[:, :4]
    scores = preds[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confidences = scores[np.arange(scores.shape[0]), class_ids]
    keep_mask = confidences >= float(conf_thres)
    if not np.any(keep_mask):
        return []

    boxes_xywh = boxes_xywh[keep_mask]
    confidences = confidences[keep_mask]
    class_ids = class_ids[keep_mask]
    boxes_xyxy = _xywh_to_xyxy(boxes_xywh)

    order = np.argsort(-confidences)
    boxes_xyxy = boxes_xyxy[order]
    confidences = confidences[order]
    class_ids = class_ids[order]

    keep = _nms_class_aware(boxes_xyxy, confidences, class_ids, iou_thres=iou_thres)
    keep = keep[: max(1, int(max_det))]

    detections: list[dict[str, Any]] = []
    for idx in keep:
        box = boxes_xyxy[idx]
        if letterbox is not None:
            box = _map_letterbox_to_original(box, letterbox)
        label = int(class_ids[idx])
        label_name = class_labels[label] if 0 <= label < len(class_labels) else None
        detections.append(
            {
                "label": label,
                "label_name": label_name,
                "confidence": float(confidences[idx]),
                "bbox_xyxy": [float(v) for v in box.tolist()],
            }
        )
    return detections


def require_catalog_for_bundle(
    session: Session, bundle: LoadedBundle
) -> CatalogEntry | None:
    """Return the catalog row that matches ``bundle.model_id``.

    Prediction unique indexes and idempotent replay are keyed on a catalog
    ``model_id``. Serving a bundle whose id is missing from the catalog would
    store a null ``model_id`` and miss later retries.

    The row is read once (at startup, through :func:`resolve_catalog_rows`)
    and cached on the bundle, so inference does not read the catalog on every
    request. The cached alias is the one at that time.

    Args:
        session: Open catalog session, used only until the row is cached.
        bundle: Loaded serving bundle.

    Returns:
        The catalog row, or ``None`` when it is not cached yet and the
        catalog is unreachable: inference then serves without logging.

    Raises:
        ModelNotFound: The catalog answered and the bundle id is not in it.
    """
    if bundle.catalog is not None:
        return bundle.catalog
    try:
        row = get_model_by_id(session, bundle.model_id)
    except (ModelNotFoundError, ValueError) as exc:
        raise ModelNotFound(
            f"Catalog model {bundle.model_id!r} for bundle "
            f"{bundle.name}/{bundle.version} was not found"
        ) from exc
    except SQLAlchemyError as exc:
        _rollback_quietly(session)
        logger.warning(
            "Catalog unreachable resolving %s/%s (%s); serving without a catalog row",
            bundle.name,
            bundle.version,
            type(exc).__name__,
        )
        return None
    bundle.catalog = CatalogEntry(id=row.id, name=row.name, alias=row.alias)
    return bundle.catalog


def resolve_catalog_rows(session: Session, bundles: list[LoadedBundle]) -> None:
    """Cache each bundle's catalog row at startup.

    Bundles without a catalog row only log a warning: their requests return
    404, as before. When the catalog is unreachable, rows stay unresolved and
    the first request to each bundle tries again.

    Args:
        session: Open catalog session.
        bundles: Loaded serving bundles.
    """
    for bundle in bundles:
        try:
            require_catalog_for_bundle(session, bundle)
        except ModelNotFound as exc:
            logger.warning("%s; requests to it return 404", exc)


def _rollback_quietly(session: Session) -> None:
    """Roll back after a database error without raising a second one."""
    try:
        session.rollback()
    except SQLAlchemyError:
        logger.debug("Rollback after a catalog error also failed", exc_info=True)


def client_scoped_key(client: str | None, value: str | None) -> str | None:
    """Return the form of a retry key that is stored and matched in the log.

    Clients pick their own ``request_id`` and ``idempotency_key``, so two of
    them can pick the same one. Hashing the client together with the value
    keeps their rows apart, and also keeps a client from naming a key the
    server generated. The digest always fits the 128-character columns.

    Args:
        client: Hash of the caller's API key, or ``None`` for a key the server
            generated, which is already unique and is stored as it is.
        value: ``request_id`` or ``idempotency_key`` as received.

    Returns:
        The key to store, or ``None`` when ``value`` is missing or blank.
    """
    cleaned = (value or "").strip()
    if not cleaned:
        return None
    return cleaned if client is None else sha256_json([client, cleaned])


def lookup_idempotent_inference(
    session: Session,
    *,
    model_id: str,
    request_id: str | None,
    idempotency_key: str | None,
) -> tuple[Prediction, ModelRecord] | None:
    """Return ``(prediction, catalog row)`` when a retry should short-circuit.

    Both keys are in their stored form (see :func:`client_scoped_key`).

    Best effort: when the catalog is unreachable the lookup is skipped,
    and the request runs inference again rather than failing.
    """
    try:
        existing = find_idempotent_prediction(
            session,
            model_id=model_id,
            request_id=request_id,
            idempotency_key=idempotency_key,
        )
        if existing is None:
            return None
        catalog = get_model_by_id(session, model_id)
    except ModelNotFoundError as exc:
        raise ModelNotFound(str(exc)) from exc
    except SQLAlchemyError as exc:
        _rollback_quietly(session)
        logger.warning(
            "Idempotent replay lookup skipped, catalog unreachable (%s)",
            type(exc).__name__,
        )
        return None
    return existing, catalog


def log_inference_prediction(
    session: Session,
    *,
    bundle: LoadedBundle,
    prediction: dict[str, Any],
    confidence: float | None,
    latency_ms: float,
    request_id: str | None,
    idempotency_key: str | None,
    job_id: str | None = None,
    source: str = "api",
) -> tuple[Prediction | None, bool]:
    """Persist an inference result; ``created`` is False on idempotent replay.

    ``request_id`` and ``idempotency_key`` are in their stored form (see
    :func:`client_scoped_key`).
    ``job_id`` and ``source="batch"`` tag rows written by batch jobs.
    The correlation id comes from :func:`get_request_id`; the batch worker
    sets it from the request that submitted the job.

    The write is best effort: when the catalog is unreachable, it logs a
    warning, counts ``prediction_log_failures_total`` and returns no row, so
    the request (or batch item) still answers.
    """
    catalog = require_catalog_for_bundle(session, bundle)
    if catalog is None:
        _record_log_failure(bundle, "catalog row unresolved")
        return None, True
    used = prediction.get("format")
    session_wrap = (
        bundle.sessions[used]
        if used in bundle.sessions
        else next(iter(bundle.sessions.values()))
    )
    payload = PredictionCreate(
        model_id=catalog.id,
        model_name=bundle.name,
        artifact_uri=str(session_wrap.path),
        request_id=request_id,
        correlation_id=get_request_id(),
        idempotency_key=idempotency_key,
        job_id=job_id,
        prediction=prediction,
        confidence=confidence,
        latency_ms=float(latency_ms),
        source=source,
    )
    try:
        return insert_prediction(session, payload)
    except ModelNotFoundError as exc:
        raise ModelNotFound(str(exc)) from exc
    except ValueError as exc:
        raise InvalidRequest(str(exc)) from exc
    except SQLAlchemyError as exc:
        _rollback_quietly(session)
        _record_log_failure(bundle, type(exc).__name__)
        return None, True


def _record_log_failure(bundle: LoadedBundle, reason: str) -> None:
    """Warn and count a prediction log write that did not happen."""
    inc_prediction_log_failure(model=bundle.name)
    logger.warning(
        "Prediction for %s/%s not logged (%s); serving the result anyway",
        bundle.name,
        bundle.version,
        reason,
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis of a 1-D vector."""
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    total = float(np.sum(exps))
    if total <= 0.0 or not np.isfinite(total):
        return np.full_like(logits, 1.0 / max(logits.size, 1))
    return exps / total


def _letterbox_rgb(
    image: Image.Image,
    *,
    height: int,
    width: int,
    fill: int,
) -> tuple[np.ndarray, LetterboxInfo]:
    """Letterbox an RGB image onto a ``height`` x ``width`` canvas.

    Matches Ultralytics inference ``LetterBox``: OpenCV linear resize,
    scale-up of small images, centred padding with ``round(pad/2 ± 0.1)``,
    and a constant fill (default 114). Box mapping uses the rounded
    per-axis gains, not the unrounded ``scale``.
    """
    rgb = np.asarray(image, dtype=np.uint8)
    orig_h, orig_w = rgb.shape[:2]
    scale = min(width / max(orig_w, 1), height / max(orig_h, 1))
    new_w = max(int(round(orig_w * scale)), 1)
    new_h = max(int(round(orig_h * scale)), 1)
    if (orig_w, orig_h) != (new_w, new_h):
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw = (width - new_w) / 2.0
    dh = (height - new_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    canvas = cv2.copyMakeBorder(
        rgb,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(int(fill), int(fill), int(fill)),
    )
    info = LetterboxInfo(
        scale=float(scale),
        pad_x=int(left),
        pad_y=int(top),
        orig_width=int(orig_w),
        orig_height=int(orig_h),
        input_width=int(width),
        input_height=int(height),
        gain_x=float(new_w) / float(max(orig_w, 1)),
        gain_y=float(new_h) / float(max(orig_h, 1)),
    )
    return np.asarray(canvas, dtype=np.float32), info


def _normalize_yolo_output(
    prediction: np.ndarray,
    *,
    num_classes: int,
) -> np.ndarray:
    """Return predictions as ``(N, 4+nc)`` xywh + class scores."""
    arr = np.asarray(prediction, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise APIError(
            f"Unexpected YOLO output shape: {prediction.shape}",
            code="internal_error",
            status_code=500,
        )
    # Ultralytics export is often (4+nc, N); transpose to (N, 4+nc).
    if arr.shape[0] == 4 + num_classes and arr.shape[1] != 4 + num_classes:
        arr = arr.T
    elif arr.shape[1] != 4 + num_classes and arr.shape[0] != 4 + num_classes:
        # Fall back: treat the longer axis as the box axis.
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T
    if arr.shape[1] < 5:
        raise APIError(
            f"YOLO output has too few channels: {arr.shape}",
            code="internal_error",
            status_code=500,
        )
    return arr


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert center xywh boxes to xyxy."""
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return out


def _xyxy_to_tlwh(boxes: np.ndarray) -> np.ndarray:
    """Convert corner xyxy boxes to top-left xywh for OpenCV NMS."""
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0]
    out[:, 1] = boxes[:, 1]
    out[:, 2] = boxes[:, 2] - boxes[:, 0]
    out[:, 3] = boxes[:, 3] - boxes[:, 1]
    return out


def _nms_class_aware(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    *,
    iou_thres: float,
) -> list[int]:
    """Class-aware NMS via ``cv2.dnn.NMSBoxesBatched``.

    OpenCV expects top-left ``xywh`` boxes. Kept indices are returned in
    descending score order so callers can apply ``max_det``.
    """
    if boxes.shape[0] == 0:
        return []
    indices = cv2.dnn.NMSBoxesBatched(
        _xyxy_to_tlwh(boxes),
        scores.astype(np.float32, copy=False),
        class_ids.astype(np.int32, copy=False),
        0.0,
        float(iou_thres),
    )
    keep = np.asarray(indices, dtype=np.int64).reshape(-1)
    if keep.size == 0:
        return []
    order = np.argsort(-scores[keep], kind="stable")
    return [int(idx) for idx in keep[order].tolist()]


def _map_letterbox_to_original(
    box_xyxy: np.ndarray,
    letterbox: LetterboxInfo,
) -> np.ndarray:
    """Map letterboxed xyxy coordinates back to the original image size.

    Divides by the rounded per-axis gains, matching
    ``ultralytics.utils.ops.scale_boxes``.
    """
    mapped = box_xyxy.copy()
    gain_x = letterbox.scale if letterbox.gain_x is None else letterbox.gain_x
    gain_y = letterbox.scale if letterbox.gain_y is None else letterbox.gain_y
    mapped[[0, 2]] = (mapped[[0, 2]] - letterbox.pad_x) / max(gain_x, 1e-6)
    mapped[[1, 3]] = (mapped[[1, 3]] - letterbox.pad_y) / max(gain_y, 1e-6)
    mapped[[0, 2]] = np.clip(mapped[[0, 2]], 0.0, float(letterbox.orig_width))
    mapped[[1, 3]] = np.clip(mapped[[1, 3]], 0.0, float(letterbox.orig_height))
    return mapped


def set_access_log_fields(request: RequestWithState, bundle: LoadedBundle) -> None:
    """Record model, version and format on request state for the access log.

    The format is the one expected before the run; :func:`set_access_log_result`
    replaces it with the format that answered.
    """
    request.state.model = bundle.name
    request.state.version = bundle.version
    request.state.format = serving_format(bundle)


def set_access_log_result(
    request: RequestWithState, prediction: dict[str, Any]
) -> None:
    """Record the format that answered, and whether it was a fallback."""
    if prediction.get("format"):
        request.state.format = prediction["format"]
    request.state.degraded = bool(prediction.get("degraded", False))


def run_inference(
    *,
    request: RequestWithState | None,
    session: Session,
    service: ModelService,
    image: Image.Image,
    model_kind: ModelKind,
    model_id: str | None,
    name: str | None,
    version: str | None,
    client: str | None,
    request_id: str | None,
    idempotency_key: str | None,
    run: InferenceRunner,
    job_id: str | None = None,
    source: str = "api",
    cache: InferenceCacheRequest | None = None,
) -> InferenceResponse:
    """Resolve a bundle, replay idempotent requests, run, log, and respond.

    Args:
        request: Current HTTP request (used for access-log state), or
            ``None`` in the batch worker, which has no request.
        session: Open catalog session.
        service: Startup-loaded model registry.
        image: Decoded RGB upload.
        model_kind: ``classification`` or ``object_detection``.
        model_id: Optional catalog id from ``metadata.json``.
        name: Optional bundle name.
        version: Optional bundle version.
        client: Hash of the caller's API key. ``request_id`` and
            ``idempotency_key`` only match this client's earlier requests.
            ``None`` when the server generated the keys (batch images).
        request_id: Optional client request id for idempotent replay. The
            response returns it as sent, not in its stored form.
        idempotency_key: Optional idempotency key.
        run: Task-specific runner (``run_classify`` or ``run_detect``).
        job_id: Batch job id stored on the prediction row.
        source: Prediction source, ``api`` or ``batch``.
        cache: Optional result cache bound to this upload. A hit
            skips ``run``; the prediction is still logged.

    Returns:
        Inference response for a fresh run or an idempotent replay.
    """
    bundle = resolve_serving_bundle(
        service,
        model_kind=model_kind,
        model_id=model_id,
        name=name,
        version=version,
    )
    if request is not None:
        set_access_log_fields(request, bundle)
    catalog = require_catalog_for_bundle(session, bundle)
    request_id = (request_id or "").strip() or None
    stored_request_id = client_scoped_key(client, request_id)
    stored_idempotency_key = client_scoped_key(client, idempotency_key)
    replay = None
    if catalog is not None and (stored_request_id or stored_idempotency_key):
        replay = lookup_idempotent_inference(
            session,
            model_id=str(catalog.id),
            request_id=stored_request_id,
            idempotency_key=stored_idempotency_key,
        )
    if replay is not None:
        row, catalog = replay
        return response_from_replay(row=row, request_id=request_id, catalog=catalog)

    (prediction, confidence, latency_ms), cached = run_with_cache(
        cache, bundle, lambda: run(bundle, image)
    )
    if request is not None:
        set_access_log_result(request, prediction)
        request.state.cache_hit = cached
    row, created = log_inference_prediction(
        session,
        bundle=bundle,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        request_id=stored_request_id,
        idempotency_key=stored_idempotency_key,
        job_id=job_id,
        source=source,
    )
    if not created:
        return response_from_replay(row=row, request_id=request_id, catalog=catalog)
    return response_from_bundle(
        bundle=bundle,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        prediction_id=row.id if row is not None else None,
        request_id=request_id,
        alias=catalog.alias if catalog is not None else None,
        cached=cached,
    )
