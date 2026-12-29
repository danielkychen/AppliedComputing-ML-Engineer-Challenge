"""Multipart form fields shared by the inference and batch routes.

Each alias carries its description once, so the routes document the
same fields the same way in ``/docs`` and the OpenAPI file. Only the model
name has an example, one per task: the Postman generator
(``scripts/export_postman.py``) sends optional fields that have an example and
leaves the others switched off.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Form

from api.models.examples import CLASSIFIER_NAME, DETECTOR_NAME, SIMILARITY_NAME

# Upper bound on ``k`` for ``/similar``: enough for a results page, and it keeps
# the response and the brute-force neighbour sort small.
MAX_SIMILAR_K = 100
DEFAULT_SIMILAR_K = 10

_MODEL_NAME_DESCRIPTION = "Serving model name, as listed by GET /api/v1/models"

ModelIdField = Annotated[
    str | None,
    Form(description="Optional catalog model UUID from bundle metadata"),
]
ClassifierNameField = Annotated[
    str | None,
    Form(description=_MODEL_NAME_DESCRIPTION, examples=[CLASSIFIER_NAME]),
]
DetectorNameField = Annotated[
    str | None,
    Form(description=_MODEL_NAME_DESCRIPTION, examples=[DETECTOR_NAME]),
]
SimilarityNameField = Annotated[
    str | None,
    Form(description=_MODEL_NAME_DESCRIPTION, examples=[SIMILARITY_NAME]),
]
LegacyNameField = Annotated[str | None, Form(description="Older alias for model")]
VersionField = Annotated[
    str | None,
    Form(
        description=(
            "Serving model version; defaults to the pinned version, else the newest"
        )
    ),
]
TopKField = Annotated[
    int,
    Form(ge=1, le=100, description="Classification: number of top classes to return"),
]
SimilarKField = Annotated[
    int,
    Form(
        ge=1,
        le=MAX_SIMILAR_K,
        description=(
            "Similarity: number of nearest catalog images to return "
            "(fewer when the index is smaller)"
        ),
    ),
]
ConfField = Annotated[
    float,
    Form(ge=0.0, le=1.0, description="Detection: YOLO confidence threshold"),
]
IouField = Annotated[
    float,
    Form(ge=0.0, le=1.0, description="Detection: YOLO NMS IoU threshold"),
]
RequestIdField = Annotated[
    str | None,
    Form(
        description=(
            "Client request id; a retry with the same id and API key replays the "
            "stored prediction. To find the row in the prediction log, send an "
            "X-Request-ID header and filter on correlation_id"
        )
    ),
]
IdempotencyKeyField = Annotated[
    str | None,
    Form(
        description=(
            "A retry with the same idempotency key and API key replays the stored "
            "prediction instead of running inference again"
        )
    ),
]
