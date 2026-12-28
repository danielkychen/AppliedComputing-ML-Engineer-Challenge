"""Example payloads for the OpenAPI docs (G13).

One module holds every request and response example, so ``/docs``,
``docs/api/openapi.json`` and the Postman collection show the same ids and
values. Response models reference these through ``json_schema_extra``, and
routes reference them through ``responses=`` or ``Body(openapi_examples=...)``.
``tests/api/test_api_docs.py`` validates each example against its model, so
an example cannot drift from the schema it documents.

Error examples are built from the G7 exception classes in :mod:`api.openapi`.
"""

from __future__ import annotations

from typing import Any, Final

REQUEST_ID: Final = "3f2b6c1e-8a4d-4e5f-9b7a-2c1d0e9f8a7b"
JOB_ID: Final = "9d8c7b6a-5f4e-4d3c-8b2a-1f0e9d8c7b6a"
CLASSIFIER_MODEL_ID: Final = "6b1f0c3e-2d4a-4f8b-9c7e-1a2b3c4d5e6f"
DETECTOR_MODEL_ID: Final = "0a9b8c7d-6e5f-4a3b-8c2d-1e0f9a8b7c6d"
DATASET_ID: Final = "c2d3e4f5-a6b7-4c8d-9e0f-1a2b3c4d5e6f"
PREDICTION_ID: Final = "5e4d3c2b-1a0f-4e9d-8c7b-6a5f4e3d2c1b"
TIMESTAMP: Final = "2026-12-22T10:15:30.123456Z"

CLASSIFIER_NAME: Final = "efficientnet_b0_tiny_imagenet"
DETECTOR_NAME: Final = "yolov8n_detection"
SIMILARITY_NAME: Final = "efficientnet_b0_tiny_imagenet_similarity"
DATASET_SLUG: Final = "tiny-imagenet"

_TOP_K: Final[list[dict[str, Any]]] = [
    {"label": 1, "label_name": "goldfish", "confidence": 0.87},
    {"label": 31, "label_name": "tree frog", "confidence": 0.06},
    {"label": 44, "label_name": "alligator", "confidence": 0.02},
]

CLASSIFY_RESPONSE: Final[dict[str, Any]] = {
    "model_id": CLASSIFIER_MODEL_ID,
    "model_name": CLASSIFIER_NAME,
    "version": "2",
    "alias": "production_ready",
    "architecture": "onnx",
    "variant": "fp32",
    "degraded": False,
    "latency_ms": 18.4,
    "confidence": 0.87,
    "prediction": {
        "task": "classify",
        "label": 1,
        "label_name": "goldfish",
        "confidence": 0.87,
        "top_k": _TOP_K,
        "num_classes": 200,
        "format": "fp32",
        "degraded": False,
        "version": "2",
    },
    "prediction_id": PREDICTION_ID,
    "request_id": REQUEST_ID,
    "cached": False,
}

DETECT_RESPONSE: Final[dict[str, Any]] = {
    "model_id": DETECTOR_MODEL_ID,
    "model_name": DETECTOR_NAME,
    "version": "1",
    "alias": "production_ready",
    "architecture": "onnx",
    "variant": "int8",
    "degraded": False,
    "latency_ms": 41.7,
    "confidence": 0.91,
    "prediction": {
        "task": "detect",
        "detections": [
            {
                "label": 0,
                "label_name": "person",
                "confidence": 0.91,
                "bbox_xyxy": [12.5, 30.0, 210.25, 380.75],
            },
            {
                "label": 16,
                "label_name": "dog",
                "confidence": 0.64,
                "bbox_xyxy": [220.0, 190.5, 400.0, 372.0],
            },
        ],
        "count": 2,
        "format": "int8",
        "degraded": False,
        "version": "1",
    },
    "prediction_id": PREDICTION_ID,
    "request_id": REQUEST_ID,
    "cached": False,
}

# G5: the INT8 graph failed, so FP32 answered and the response says so.
DETECT_DEGRADED_RESPONSE: Final[dict[str, Any]] = {
    **DETECT_RESPONSE,
    "variant": "fp32",
    "degraded": True,
    "latency_ms": 63.2,
    "prediction": {**DETECT_RESPONSE["prediction"], "format": "fp32", "degraded": True},
}

# G14: the k nearest catalog images; image ids are paths under the dataset root.
SIMILAR_RESPONSE: Final[dict[str, Any]] = {
    "model_name": SIMILARITY_NAME,
    "version": "1",
    "variant": "fp32",
    "degraded": False,
    "latency_ms": 21.6,
    "k": 3,
    "index_size": 90000,
    "neighbors": [
        {
            "rank": 1,
            "image_id": "train/n01443537/images/n01443537_412.JPEG",
            "score": 0.947,
            "label": 0,
            "label_name": "n01443537",
        },
        {
            "rank": 2,
            "image_id": "train/n01443537/images/n01443537_87.JPEG",
            "score": 0.931,
            "label": 0,
            "label_name": "n01443537",
        },
        {
            "rank": 3,
            "image_id": "train/n01629819/images/n01629819_301.JPEG",
            "score": 0.884,
            "label": 1,
            "label_name": "n01629819",
        },
    ],
    "cached": False,
}

_CLASSIFIER_METRICS: Final[dict[str, Any]] = {"top1": 0.712, "top5": 0.893}

MODEL_LIST_RESPONSE: Final[dict[str, Any]] = {
    "models": [
        {
            "name": CLASSIFIER_NAME,
            "task": "classification",
            "default_version": "2",
            "pinned_version": None,
            "versions": [
                {
                    "version": version,
                    "model_id": CLASSIFIER_MODEL_ID,
                    "formats": ["fp32", "int8"],
                    "loaded_formats": ["fp32", "int8"],
                    "default_format": "fp32",
                    "input_size": 224,
                    "num_classes": 200,
                    "load_state": "loaded",
                    "validate_metrics": _CLASSIFIER_METRICS,
                    "is_default": version == "2",
                }
                for version in ("1", "2")
            ],
        },
        {
            "name": DETECTOR_NAME,
            "task": "object_detection",
            "default_version": "1",
            "pinned_version": "1",
            "versions": [
                {
                    "version": "1",
                    "model_id": DETECTOR_MODEL_ID,
                    "formats": ["fp32", "int8"],
                    "loaded_formats": ["fp32", "int8"],
                    "default_format": "int8",
                    "input_size": 640,
                    "num_classes": 80,
                    "load_state": "loaded",
                    "validate_metrics": {"map50": 0.52, "map50_95": 0.37},
                    "is_default": True,
                }
            ],
        },
        {
            "name": SIMILARITY_NAME,
            "task": "similarity",
            "default_version": "1",
            "pinned_version": None,
            "versions": [
                {
                    "version": "1",
                    "model_id": CLASSIFIER_MODEL_ID,
                    "formats": ["fp32", "int8"],
                    "loaded_formats": ["fp32", "int8"],
                    "default_format": "fp32",
                    "input_size": 224,
                    "num_classes": 200,
                    "load_state": "loaded",
                    "validate_metrics": {},
                    "is_default": True,
                }
            ],
        },
    ],
    "cached": False,
}


def _model_health(
    model: str, fmt: str, *, status: str = "ok", reasons: list[str] | None = None
) -> dict[str, Any]:
    """Return one ``ModelHealthInfo`` example entry."""
    return {
        "model": model,
        "version": "1",
        "status": status,
        "format": fmt if status != "unavailable" else None,
        "default_format": "int8" if model == DETECTOR_NAME else "fp32",
        "retry_after_seconds": 30 if status == "unavailable" else None,
        "reasons": reasons or [],
    }


HEALTH_OK: Final[dict[str, Any]] = {
    "status": "ok",
    "database": "ok",
    "redis": "ok",
    "models": [
        _model_health(CLASSIFIER_NAME, "fp32"),
        _model_health(DETECTOR_NAME, "int8"),
    ],
    "warnings": [],
}

HEALTH_DEGRADED: Final[dict[str, Any]] = {
    "status": "degraded",
    "database": "unreachable",
    "redis": "unreachable",
    "models": [
        _model_health(CLASSIFIER_NAME, "fp32"),
        _model_health(
            DETECTOR_NAME,
            "fp32",
            status="degraded",
            reasons=["int8 circuit breaker open for 25s"],
        ),
    ],
    "warnings": [
        "catalog database unreachable: inference serves without logging "
        "predictions or replaying idempotent requests",
        "redis unreachable: rate limits count per worker in memory and "
        "Redis-backed features are off",
        f"{DETECTOR_NAME}/1 serving fallback format fp32: "
        "int8 circuit breaker open for 25s",
    ],
}

HEALTH_UNAVAILABLE: Final[dict[str, Any]] = {
    "status": "unavailable",
    "database": "ok",
    "redis": "ok",
    "models": [
        _model_health(
            DETECTOR_NAME,
            "int8",
            status="unavailable",
            reasons=[
                "int8 circuit breaker open for 30s",
                "fp32 circuit breaker open for 30s",
            ],
        )
    ],
    "warnings": [
        f"{DETECTOR_NAME}/1 unavailable: int8 circuit breaker open for 30s; "
        "fp32 circuit breaker open for 30s"
    ],
}

BATCH_INLINE_RESPONSE: Final[dict[str, Any]] = {
    "job_id": JOB_ID,
    "status": "completed",
    "mode": "inline",
    "task": "classify",
    "model_name": CLASSIFIER_NAME,
    "model_version": "2",
    "total": 2,
    "processed": 2,
    "succeeded": 1,
    "failed": 1,
    "items": [
        {
            "index": 0,
            "filename": "goldfish.jpg",
            "status": "succeeded",
            "result": CLASSIFY_RESPONSE,
            "error": None,
        },
        {
            "index": 1,
            "filename": "notes.txt",
            "status": "failed",
            "result": None,
            "error": {
                "code": "unsupported_media_type",
                "message": (
                    "Unsupported content type 'text/plain'. Expected one of: "
                    "['image/bmp', 'image/jpeg', 'image/jpg', 'image/png', "
                    "'image/webp']"
                ),
            },
        },
    ],
    "error": None,
    "created_at": TIMESTAMP,
    "updated_at": TIMESTAMP,
}

BATCH_QUEUED_RESPONSE: Final[dict[str, Any]] = {
    **BATCH_INLINE_RESPONSE,
    "status": "queued",
    "mode": "queued",
    "total": 40,
    "processed": 0,
    "succeeded": 0,
    "failed": 0,
    "items": [],
}

BATCH_RUNNING_RESPONSE: Final[dict[str, Any]] = {
    **BATCH_QUEUED_RESPONSE,
    "status": "running",
    "processed": 1,
    "succeeded": 1,
    "items": BATCH_INLINE_RESPONSE["items"][:1],
}

DATASET_CREATE: Final[dict[str, Any]] = {
    "slug": DATASET_SLUG,
    "version": "1",
    "display_name": "Tiny ImageNet 200",
    "format": "tiny_imagenet",
    "root_uri": "datasets/tiny-imagenet-200",
    "split_default": "train",
    "num_classes": 200,
    "notes": "Registered from the API docs example",
}

DATASET_READ: Final[dict[str, Any]] = {
    **DATASET_CREATE,
    "content_hash": "4f1c0e2b9a8d7c6b5a4f3e2d1c0b9a8f7e6d5c4b3a2f1e0d9c8b7a6f5e4d3c2b",
    "created_by": None,
    "id": DATASET_ID,
    "created_at": TIMESTAMP,
    "updated_at": TIMESTAMP,
}

MODEL_RECORD_READ: Final[dict[str, Any]] = {
    "id": CLASSIFIER_MODEL_ID,
    "name": CLASSIFIER_NAME,
    "model_type": "classification",
    "architecture": "efficientnet_b0",
    "variant": "fp32",
    "artifact_uri": "models/artifacts/efficientnet_b0_tiny_imagenet/best.pt",
    "status": "active",
    "alias": "production_ready",
    "stage": "validate",
    "metrics_json": _CLASSIFIER_METRICS,
    "dataset_id": DATASET_ID,
    "artifact_file_id": None,
    "mlflow_run_id": "a1b2c3d4e5f60718293a4b5c6d7e8f90",
    "mlflow_model_uri": None,
    "registry_version": "2",
    "created_at": TIMESTAMP,
    "updated_at": TIMESTAMP,
}

MODEL_ALIAS_REQUEST: Final[dict[str, Any]] = {"alias": "challenger"}

PREDICTION_CREATE: Final[dict[str, Any]] = {
    "model_id": CLASSIFIER_MODEL_ID,
    "model_name": CLASSIFIER_NAME,
    "dataset_id": DATASET_ID,
    "request_id": REQUEST_ID,
    "idempotency_key": "client-7f3a-0001",
    "input_uri": "s3://example-bucket/uploads/goldfish.jpg",
    "prediction": {"label": 1, "label_name": "goldfish", "confidence": 0.87},
    "confidence": 0.87,
    "latency_ms": 18.4,
    "source": "offline",
}

PREDICTION_READ: Final[dict[str, Any]] = {
    **PREDICTION_CREATE,
    "id": PREDICTION_ID,
    "model_uri": None,
    "artifact_uri": None,
    "correlation_id": REQUEST_ID,
    "job_id": None,
    "created_at": TIMESTAMP,
}

PREDICTION_BATCH_CREATE: Final[dict[str, Any]] = {
    "items": [
        PREDICTION_CREATE,
        {
            **PREDICTION_CREATE,
            "idempotency_key": "client-7f3a-0002",
            "prediction": {"label": 31, "label_name": "tree frog", "confidence": 0.74},
            "confidence": 0.74,
        },
    ]
}

METRICS_TEXT: Final = """\
# HELP http_requests_total Total HTTP requests handled by the API.
# TYPE http_requests_total counter
http_requests_total{method="POST",route="/api/v1/classify",status="200"} 42.0
# HELP inference_duration_seconds Model inference latency in seconds.
# TYPE inference_duration_seconds histogram
inference_duration_seconds_count\
{format="int8",model="yolov8n_detection",version="1"} 42.0
"""
