"""Read multipart image uploads for inference routes.

Validation of format, dimensions and decompression limits lives in
:mod:`api.utils.validators` so routers keep a single call site here.
"""

from __future__ import annotations

from dataclasses import replace

from fastapi import UploadFile
from PIL import Image

from api.utils.validators import (
    ALLOWED_CONTENT_TYPES,
    decode_and_validate_image,
    load_upload_limits,
    normalize_content_type,
    validate_content_type,
    validate_image_byte_size,
)

# Keep the historical name for callers; value follows settings at import time.
MAX_IMAGE_BYTES = load_upload_limits().max_image_bytes

__all__ = [
    "ALLOWED_CONTENT_TYPES",
    "MAX_IMAGE_BYTES",
    "read_image_upload",
]


def read_image_upload(
    upload: UploadFile,
    *,
    max_bytes: int | None = None,
) -> tuple[Image.Image, bytes, str]:
    """Read and validate an uploaded image.

    Sync so classify/detect handlers can stay on FastAPI's threadpool and avoid
    blocking the event loop during decode.

    Args:
        upload: Multipart file part.
        max_bytes: Optional override for the single-image byte ceiling
            (defaults to ``API_MAX_IMAGE_BYTES`` / settings).

    Returns:
        ``(RGB PIL image, raw bytes, content_type)``.

    Raises:
        HTTPException: 400/413/415 for empty, oversized, mislabelled, or
            invalid uploads.
    """
    limits = load_upload_limits()
    if max_bytes is not None:
        limits = replace(limits, max_image_bytes=max_bytes)

    content_type = validate_content_type(normalize_content_type(upload.content_type))

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = upload.file.read(1024 * 64)
        if not chunk:
            break
        total += len(chunk)
        validate_image_byte_size(total, limits=limits)
        chunks.append(chunk)
    raw = b"".join(chunks)

    image = decode_and_validate_image(raw, content_type=content_type, limits=limits)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image, raw, content_type
