"""Multipart form fields shared by ``/classify``, ``/detect`` and ``/batch``.

Each alias carries its description once, so the three routes document the
same fields the same way in ``/docs`` and the OpenAPI file. Only the model
name has an example, one per task: the Postman generator
(``scripts/export_postman.py``) sends optional fields that have an example and
leaves the others switched off.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Form

from api.models.examples import CLASSIFIER_NAME, DETECTOR_NAME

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
            "Client request id stored on the prediction row; a retry with the "
            "same id replays the stored prediction"
        )
    ),
]
IdempotencyKeyField = Annotated[
    str | None,
    Form(
        description=(
            "A retry with the same key replays the stored prediction instead of "
            "running inference again"
        )
    ),
]
