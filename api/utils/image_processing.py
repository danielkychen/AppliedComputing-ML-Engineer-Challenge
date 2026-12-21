"""Validate multipart image uploads for inference routes."""

from __future__ import annotations

import io
from typing import Final

from fastapi import HTTPException, UploadFile, status
from PIL import Image, UnidentifiedImageError

# Keep uploads small for the thin CPU inference path.
MAX_IMAGE_BYTES: Final[int] = 5 * 1024 * 1024
ALLOWED_CONTENT_TYPES: Final[frozenset[str]] = frozenset(
    {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/bmp",
    }
)


def read_image_upload(
    upload: UploadFile,
    *,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[Image.Image, bytes, str]:
    """Read and validate an uploaded image.

    Sync so classify/detect handlers can stay on FastAPI's threadpool and avoid
    blocking the event loop during decode.

    Args:
        upload: Multipart file part.
        max_bytes: Hard size cap (413 when exceeded).

    Returns:
        ``(RGB PIL image, raw bytes, content_type)``.

    Raises:
        HTTPException: 400/413/415 for empty, oversized, or invalid uploads.
    """
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported content type {content_type!r}. "
                f"Expected one of: {sorted(ALLOWED_CONTENT_TYPES)}"
            ),
        )

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = upload.file.read(1024 * 64)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Image exceeds max size of {max_bytes} bytes",
            )
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty image upload",
        )

    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Upload is not a valid image",
        ) from exc
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image dimensions exceed safe decode limits",
        ) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to decode image: {exc}",
        ) from exc

    if image.mode != "RGB":
        image = image.convert("RGB")
    return image, raw, content_type
