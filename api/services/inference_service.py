"""ONNX Runtime inference helpers for classify and detect routes."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image
from sqlmodel import Session

from api.exceptions import APIError, InvalidRequest, ModelNotFound, ModelUnavailable
from api.middleware.monitoring import observe_inference_duration
from api.models.responses import (
    InferenceResponse,
    response_from_bundle,
    response_from_replay,
)
from api.services.model_service import (
    AmbiguousBundleRequest,
    BundleNotFound,
    LoadedBundle,
    ModelService,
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

ModelKind = Literal["classification", "object_detection"]
InferenceRunner = Callable[
    [LoadedBundle, Image.Image],
    tuple[dict[str, Any], float | None, float],
]


class RequestWithState(Protocol):
    """Minimal request shape used to set access-log fields on ``state``."""

    state: Any


@dataclass(frozen=True)
class LetterboxInfo:
    """Letterbox scale and padding used to map boxes back to the source image."""

    scale: float
    pad_x: int
    pad_y: int
    orig_width: int
    orig_height: int
    input_width: int
    input_height: int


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
    """Resolve a loaded ONNX bundle for a classify or detect request.

    Args:
        service: Startup-loaded model registry.
        model_kind: ``classification`` or ``object_detection``.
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


def preprocess_image(bundle: LoadedBundle, image: Image.Image) -> PreprocessResult:
    """Build a model input tensor from ``metadata.json`` resize and normalize.

    Args:
        bundle: Loaded serving bundle.
        image: RGB PIL image.

    Returns:
        Batched NCHW float32 array and letterbox info for detectors.
    """
    rgb = image.convert("RGB")
    resize = bundle.metadata["resize"]
    normalize = bundle.metadata["normalize"]
    height = int(resize["height"])
    width = int(resize["width"])
    mode = str(resize.get("mode") or "resize")
    letterbox: LetterboxInfo | None = None

    if mode == "letterbox":
        fill = int(resize.get("fill", 114))
        array, letterbox = _letterbox_rgb(rgb, height=height, width=width, fill=fill)
    else:
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        resized = rgb.resize((width, height), resampling)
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
    """
    try:
        session_wrap = bundle.session_for()
    except KeyError as exc:
        raise ModelUnavailable(str(exc)) from exc
    prepared = preprocess_image(bundle, image)
    started = time.perf_counter()
    outputs = session_wrap.session.run(None, {session_wrap.input_name: prepared.tensor})
    latency_ms = (time.perf_counter() - started) * 1000.0
    observe_inference_duration(
        model=bundle.name,
        version=bundle.version,
        format=session_wrap.format,
        duration_seconds=latency_ms / 1000.0,
    )
    logits = np.asarray(outputs[0], dtype=np.float32)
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
        "format": session_wrap.format,
        "version": bundle.version,
    }
    return payload, float(best["confidence"]), latency_ms


def run_detect(
    bundle: LoadedBundle,
    image: Image.Image,
    *,
    conf: float = 0.25,
    iou: float = 0.45,
) -> tuple[dict[str, Any], float | None, float]:
    """Run detector ONNX inference with NumPy decode and NMS.

    Args:
        bundle: Loaded object-detection bundle.
        image: RGB PIL image.
        conf: Confidence threshold.
        iou: IoU threshold for NMS.

    Returns:
        ``(prediction, max_confidence, latency_ms)``.
    """
    try:
        session_wrap = bundle.session_for()
    except KeyError as exc:
        raise ModelUnavailable(str(exc)) from exc
    prepared = preprocess_image(bundle, image)
    if prepared.letterbox is None:
        raise APIError(
            "Detector bundle is missing letterbox preprocess metadata",
            code="internal_error",
            status_code=500,
        )
    started = time.perf_counter()
    outputs = session_wrap.session.run(None, {session_wrap.input_name: prepared.tensor})
    latency_ms = (time.perf_counter() - started) * 1000.0
    observe_inference_duration(
        model=bundle.name,
        version=bundle.version,
        format=session_wrap.format,
        duration_seconds=latency_ms / 1000.0,
    )
    raw = np.asarray(outputs[0], dtype=np.float32)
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
        "format": session_wrap.format,
        "version": bundle.version,
    }
    return payload, max_conf, latency_ms


def decode_yolo_nms(
    prediction: np.ndarray,
    *,
    conf_thres: float,
    iou_thres: float,
    class_labels: list[str],
    letterbox: LetterboxInfo | None = None,
    max_det: int = 300,
) -> list[dict[str, Any]]:
    """Decode a YOLO ONNX output tensor and apply class-aware NMS.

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


def require_catalog_for_bundle(session: Session, bundle: LoadedBundle) -> ModelRecord:
    """Return the catalog row that matches ``bundle.model_id``.

    Prediction unique indexes and idempotent replay are keyed on a catalog
    ``model_id``. Serving a bundle whose id is missing from the catalog would
    store a null ``model_id`` and miss later retries.

    Args:
        session: Open catalog session.
        bundle: Loaded serving bundle.

    Returns:
        Matching catalog model row.

    Raises:
        ModelNotFound: The bundle id is not a catalog model.
    """
    try:
        return get_model_by_id(session, bundle.model_id)
    except (ModelNotFoundError, ValueError) as exc:
        raise ModelNotFound(
            f"Catalog model {bundle.model_id!r} for bundle "
            f"{bundle.name}/{bundle.version} was not found"
        ) from exc


def lookup_idempotent_inference(
    session: Session,
    *,
    model_id: str,
    request_id: str | None,
    idempotency_key: str | None,
) -> tuple[Prediction, ModelRecord] | None:
    """Return ``(prediction, catalog row)`` when a retry should short-circuit."""
    existing = find_idempotent_prediction(
        session,
        model_id=model_id,
        request_id=request_id,
        idempotency_key=idempotency_key,
    )
    if existing is None:
        return None
    try:
        catalog = get_model_by_id(session, model_id)
    except ModelNotFoundError as exc:
        raise ModelNotFound(str(exc)) from exc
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
) -> tuple[Prediction, bool]:
    """Persist an inference result; ``created`` is False on idempotent replay."""
    catalog = require_catalog_for_bundle(session, bundle)
    session_wrap = bundle.session_for()
    payload = PredictionCreate(
        model_id=catalog.id,
        model_name=bundle.name,
        artifact_uri=str(session_wrap.path),
        request_id=(request_id or "").strip() or None,
        correlation_id=get_request_id(),
        idempotency_key=(idempotency_key or "").strip() or None,
        prediction=prediction,
        confidence=confidence,
        latency_ms=float(latency_ms),
        source="api",
    )
    try:
        return insert_prediction(session, payload)
    except ModelNotFoundError as exc:
        raise ModelNotFound(str(exc)) from exc
    except ValueError as exc:
        raise InvalidRequest(str(exc)) from exc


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
    """Letterbox an RGB image onto a ``height`` x ``width`` canvas."""
    orig_w, orig_h = image.size
    scale = min(width / max(orig_w, 1), height / max(orig_h, 1))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    resized = image.resize((new_w, new_h), resampling)
    canvas = Image.new("RGB", (width, height), (fill, fill, fill))
    pad_x = (width - new_w) // 2
    pad_y = (height - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    info = LetterboxInfo(
        scale=float(scale),
        pad_x=int(pad_x),
        pad_y=int(pad_y),
        orig_width=int(orig_w),
        orig_height=int(orig_h),
        input_width=int(width),
        input_height=int(height),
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


def _box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between one box and many boxes (xyxy)."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = area_a + area_b - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        ious = np.where(union > 0.0, inter / union, 0.0)
    return np.nan_to_num(ious, nan=0.0, posinf=0.0, neginf=0.0)


def _nms_class_aware(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    *,
    iou_thres: float,
) -> list[int]:
    """Greedy per-class NMS returning kept indices into the sorted arrays."""
    keep: list[int] = []
    suppressed = np.zeros(boxes.shape[0], dtype=bool)
    for idx in range(boxes.shape[0]):
        if suppressed[idx]:
            continue
        keep.append(idx)
        later = (~suppressed) & (np.arange(boxes.shape[0]) > idx)
        same_class = np.where(later & (class_ids == class_ids[idx]))[0]
        if same_class.size == 0:
            continue
        ious = _box_iou(boxes[idx], boxes[same_class])
        suppressed[same_class[ious > float(iou_thres)]] = True
    return keep


def _map_letterbox_to_original(
    box_xyxy: np.ndarray,
    letterbox: LetterboxInfo,
) -> np.ndarray:
    """Map letterboxed xyxy coordinates back to the original image size."""
    mapped = box_xyxy.copy()
    mapped[[0, 2]] = (mapped[[0, 2]] - letterbox.pad_x) / max(letterbox.scale, 1e-6)
    mapped[[1, 3]] = (mapped[[1, 3]] - letterbox.pad_y) / max(letterbox.scale, 1e-6)
    mapped[[0, 2]] = np.clip(mapped[[0, 2]], 0.0, float(letterbox.orig_width))
    mapped[[1, 3]] = np.clip(mapped[[1, 3]], 0.0, float(letterbox.orig_height))
    return mapped


def _set_access_log_fields(request: RequestWithState, bundle: LoadedBundle) -> None:
    """Record model, version and format on request state for the access log."""
    request.state.model = bundle.name
    request.state.version = bundle.version
    request.state.format = bundle.session_for().format


def run_inference(
    *,
    request: RequestWithState,
    session: Session,
    service: ModelService,
    image: Image.Image,
    model_kind: ModelKind,
    model_id: str | None,
    name: str | None,
    version: str | None,
    request_id: str | None,
    idempotency_key: str | None,
    run: InferenceRunner,
) -> InferenceResponse:
    """Resolve a bundle, replay idempotent requests, run, log, and respond.

    Args:
        request: Current HTTP request (used for access-log state).
        session: Open catalog session.
        service: Startup-loaded model registry.
        image: Decoded RGB upload.
        model_kind: ``classification`` or ``object_detection``.
        model_id: Optional catalog id from ``metadata.json``.
        name: Optional bundle name.
        version: Optional bundle version.
        request_id: Optional client request id for idempotent replay.
        idempotency_key: Optional idempotency key.
        run: Task-specific runner (``run_classify`` or ``run_detect``).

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
    _set_access_log_fields(request, bundle)
    catalog = require_catalog_for_bundle(session, bundle)
    replay = None
    if (request_id or "").strip() or (idempotency_key or "").strip():
        replay = lookup_idempotent_inference(
            session,
            model_id=str(catalog.id),
            request_id=request_id,
            idempotency_key=idempotency_key,
        )
    if replay is not None:
        row, catalog = replay
        return response_from_replay(row=row, catalog=catalog)

    prediction, confidence, latency_ms = run(bundle, image)
    row, created = log_inference_prediction(
        session,
        bundle=bundle,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        request_id=request_id,
        idempotency_key=idempotency_key,
    )
    if not created:
        return response_from_replay(row=row, catalog=catalog)
    return response_from_bundle(
        bundle=bundle,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        prediction_id=row.id,
        request_id=row.request_id,
        alias=catalog.alias,
    )
