"""Shared helpers for thin classify/detect HTTP inference."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

import torch
import torch.nn.functional as F
from fastapi import HTTPException, status
from PIL import Image
from sqlmodel import Session

from api.utils.logging import get_request_id
from models.db.repositories.files import FileHashMismatchError
from models.db.repositories.models import (
    ModelNotFoundError,
    get_model_by_id,
    list_models,
)
from models.db.repositories.predictions import (
    find_idempotent_prediction,
    insert_prediction,
)
from models.db.tables.models import ModelRecord
from models.db.tables.predictions import Prediction, PredictionCreate
from models.loading import LoadedModel, load_model

ModelKind = Literal["classification", "object_detection"]


def resolve_inference_model_id(
    session: Session,
    *,
    model_kind: ModelKind,
    model_id: str | None,
    name: str | None,
    alias: str,
) -> str:
    """Resolve catalog id from explicit id, ``(name, alias)``, or unique alias.

    When neither ``model_id`` nor ``name`` is set, there must be exactly one
    active catalog row with ``alias`` and matching ``model_type``.
    """
    model_id_v = (model_id or "").strip() or None
    name_v = (name or "").strip() or None
    alias_v = (alias or "").strip() or "production_ready"

    if model_id_v:
        return model_id_v
    if name_v:
        from models.db.resolve_model import resolve_model

        try:
            resolved = resolve_model(name=name_v, alias=alias_v)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        return resolved.model_id

    rows = list_models(session, alias=alias_v, status="active", limit=1000)
    matching = [row for row in rows if row.model_type == model_kind]
    if not matching:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No active catalog model with alias={alias_v!r} "
                f"and model_type={model_kind!r}; pass model_id or name"
            ),
        )
    if len(matching) > 1:
        names = sorted({row.name for row in matching})
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Multiple {alias_v!r} models for type={model_kind!r} "
                f"({names}); pass model_id or name"
            ),
        )
    return str(matching[0].id)


def load_for_inference(
    *,
    model_id: str,
    expect_detector: bool,
) -> LoadedModel:
    """Load a catalog model and enforce classify vs detect architecture."""
    try:
        loaded = load_model(model_id, device="cpu")
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except FileHashMismatchError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    if expect_detector and not loaded.is_detector:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Model {loaded.model_id} is architecture={loaded.architecture!r}; "
                "POST /detect requires a YOLO detector"
            ),
        )
    if not expect_detector and loaded.is_detector:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Model {loaded.model_id} is a detector; "
                "use POST /detect instead of /classify"
            ),
        )
    return loaded


def run_classify(
    loaded: LoadedModel,
    image: Image.Image,
    *,
    top_k: int = 5,
) -> tuple[dict[str, Any], float | None, float]:
    """Run classifier inference; return prediction payload, confidence, latency."""
    started = time.perf_counter()
    tensor = loaded.preprocess(image).unsqueeze(0)
    loaded.module.eval()
    with torch.inference_mode():
        logits = loaded.module(tensor)
        if not torch.is_tensor(logits):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Classifier returned a non-tensor output",
            )
        if logits.ndim == 1:
            logits = logits.unsqueeze(0)
        probs = F.softmax(logits.float(), dim=-1)[0]
    latency_ms = (time.perf_counter() - started) * 1000.0

    k = max(1, min(int(top_k), int(probs.numel())))
    values, indices = torch.topk(probs, k=k)
    top = [
        {"label": int(idx), "confidence": float(val)}
        for val, idx in zip(values.tolist(), indices.tolist(), strict=True)
    ]
    best = top[0]
    payload = {
        "task": "classify",
        "label": best["label"],
        "confidence": best["confidence"],
        "top_k": top,
        "num_classes": int(probs.numel()),
    }
    return payload, float(best["confidence"]), latency_ms


def run_detect(
    loaded: LoadedModel,
    image: Image.Image,
    *,
    conf: float = 0.25,
) -> tuple[dict[str, Any], float | None, float]:
    """Run YOLO inference; return detections payload, top confidence, latency."""
    started = time.perf_counter()
    results = loaded.module.predict(image, conf=float(conf), verbose=False)
    latency_ms = (time.perf_counter() - started) * 1000.0

    detections: list[dict[str, Any]] = []
    max_conf: float | None = None
    if not results:
        return (
            {"task": "detect", "detections": [], "count": 0},
            None,
            latency_ms,
        )

    result = results[0]
    names = getattr(result, "names", None) or {}
    boxes = getattr(result, "boxes", None)
    xyxy_t = getattr(boxes, "xyxy", None) if boxes is not None else None
    if xyxy_t is not None and len(xyxy_t) > 0:
        xyxy = xyxy_t.detach().cpu().tolist()
        confs = boxes.conf.detach().cpu().tolist()
        clss = boxes.cls.detach().cpu().tolist()
        for box, score, cls_id in zip(xyxy, confs, clss, strict=True):
            label = int(cls_id)
            score_f = float(score)
            if max_conf is None or score_f > max_conf:
                max_conf = score_f
            label_name = names.get(label) if isinstance(names, dict) else None
            if label_name is None and isinstance(names, (list, tuple)):
                label_name = names[label] if 0 <= label < len(names) else None
            detections.append(
                {
                    "label": label,
                    "label_name": label_name,
                    "confidence": score_f,
                    "bbox_xyxy": [float(v) for v in box],
                }
            )

    payload = {
        "task": "detect",
        "detections": detections,
        "count": len(detections),
    }
    return payload, max_conf, latency_ms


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
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return existing, catalog


def log_inference_prediction(
    session: Session,
    *,
    loaded: LoadedModel,
    prediction: dict[str, Any],
    confidence: float | None,
    latency_ms: float,
    request_id: str | None,
    idempotency_key: str | None,
) -> tuple[Prediction, bool]:
    """Persist an inference result; ``created`` is False on idempotent replay."""
    payload = PredictionCreate(
        model_id=uuid.UUID(loaded.model_id),
        model_name=loaded.name,
        artifact_uri=str(loaded.weights_path),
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
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
