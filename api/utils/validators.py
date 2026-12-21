"""Upload and batch input limits for the inference API.

Limits are read from environment variables (see ``.env.example``). Routers keep
calling :func:`api.utils.image_processing.read_image_upload`; that helper
delegates format, dimension and decompression checks here so parallel router
work (G3) does not need to change.
"""

from __future__ import annotations

import io
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from fastapi import HTTPException, status
from PIL import Image, UnidentifiedImageError

from models.db.settings import load_database_settings

# Defaults match the thin CPU inference path and Pillow's stock bomb ceiling.
_DEFAULT_MAX_IMAGE_BYTES: Final[int] = 5 * 1024 * 1024
_DEFAULT_MIN_IMAGE_SIDE: Final[int] = 16
_DEFAULT_MAX_IMAGE_SIDE: Final[int] = 4096
_DEFAULT_MAX_IMAGE_PIXELS: Final[int] = 89_478_485
_DEFAULT_MAX_BATCH_IMAGES: Final[int] = 100
_DEFAULT_MAX_BATCH_BYTES: Final[int] = 50 * 1024 * 1024

ENV_MAX_IMAGE_BYTES: Final[str] = "API_MAX_IMAGE_BYTES"
ENV_MIN_IMAGE_SIDE: Final[str] = "API_MIN_IMAGE_SIDE"
ENV_MAX_IMAGE_SIDE: Final[str] = "API_MAX_IMAGE_SIDE"
ENV_MAX_IMAGE_PIXELS: Final[str] = "API_MAX_IMAGE_PIXELS"
ENV_MAX_BATCH_IMAGES: Final[str] = "API_MAX_BATCH_IMAGES"
ENV_MAX_BATCH_BYTES: Final[str] = "API_MAX_BATCH_BYTES"

ALLOWED_CONTENT_TYPES: Final[frozenset[str]] = frozenset(
    {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/bmp",
    }
)

_CONTENT_TYPE_TO_FORMAT: Final[Mapping[str, str]] = {
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
    "image/bmp": "BMP",
}

# Pillow labels some camera/phone JPEGs as MPO when they carry a
# multi-picture segment; the primary image is still JPEG.
_FORMAT_ALIASES: Final[Mapping[str, str]] = {"MPO": "JPEG"}

ALLOWED_IMAGE_FORMATS: Final[frozenset[str]] = frozenset(
    _CONTENT_TYPE_TO_FORMAT.values()
)


@dataclass(frozen=True)
class UploadLimits:
    """Resolved upload and batch size ceilings from settings."""

    max_image_bytes: int = _DEFAULT_MAX_IMAGE_BYTES
    min_image_side: int = _DEFAULT_MIN_IMAGE_SIDE
    max_image_side: int = _DEFAULT_MAX_IMAGE_SIDE
    max_image_pixels: int = _DEFAULT_MAX_IMAGE_PIXELS
    max_batch_images: int = _DEFAULT_MAX_BATCH_IMAGES
    max_batch_bytes: int = _DEFAULT_MAX_BATCH_BYTES


def _parse_positive_int(name: str, raw: str | None, default: int) -> int:
    """Parse a strictly positive integer env override."""
    if raw is None or not raw.strip():
        return default
    # The repo .env loader keeps trailing `` # comment`` text on the value.
    text = raw.split("#", 1)[0].strip()
    if not text:
        return default
    try:
        value = int(text, 10)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def canonical_image_format(raw_format: str | None) -> str:
    """Normalise a Pillow codec name to one of the allowed image formats."""
    actual = (raw_format or "").upper()
    return _FORMAT_ALIASES.get(actual, actual)


def load_upload_limits() -> UploadLimits:
    """Load upload limits from the process environment.

    Missing or blank variables keep the documented defaults. Invalid values
    raise ``ValueError`` at call time so misconfiguration fails loudly.
    Applies repo-root ``.env`` first (when dotenv loading is enabled) so
    limits do not depend on database settings having been read already.
    """
    load_database_settings()
    return UploadLimits(
        max_image_bytes=_parse_positive_int(
            ENV_MAX_IMAGE_BYTES,
            os.environ.get(ENV_MAX_IMAGE_BYTES),
            _DEFAULT_MAX_IMAGE_BYTES,
        ),
        min_image_side=_parse_positive_int(
            ENV_MIN_IMAGE_SIDE,
            os.environ.get(ENV_MIN_IMAGE_SIDE),
            _DEFAULT_MIN_IMAGE_SIDE,
        ),
        max_image_side=_parse_positive_int(
            ENV_MAX_IMAGE_SIDE,
            os.environ.get(ENV_MAX_IMAGE_SIDE),
            _DEFAULT_MAX_IMAGE_SIDE,
        ),
        max_image_pixels=_parse_positive_int(
            ENV_MAX_IMAGE_PIXELS,
            os.environ.get(ENV_MAX_IMAGE_PIXELS),
            _DEFAULT_MAX_IMAGE_PIXELS,
        ),
        max_batch_images=_parse_positive_int(
            ENV_MAX_BATCH_IMAGES,
            os.environ.get(ENV_MAX_BATCH_IMAGES),
            _DEFAULT_MAX_BATCH_IMAGES,
        ),
        max_batch_bytes=_parse_positive_int(
            ENV_MAX_BATCH_BYTES,
            os.environ.get(ENV_MAX_BATCH_BYTES),
            _DEFAULT_MAX_BATCH_BYTES,
        ),
    )


def configure_pillow_limits(limits: UploadLimits | None = None) -> None:
    """Apply the upload pixel ceiling to Pillow's process-wide bomb limit.

    Call once at process startup (see ``api.main`` lifespan). Per-request
    set/restore races under concurrent uploads on thread workers.

    Args:
        limits: Optional pre-loaded limits; defaults to :func:`load_upload_limits`.
    """
    resolved = limits if limits is not None else load_upload_limits()
    Image.MAX_IMAGE_PIXELS = resolved.max_image_pixels


def normalize_content_type(content_type: str | None) -> str:
    """Return the lower-cased media type without parameters."""
    return (content_type or "").split(";")[0].strip().lower()


def validate_content_type(content_type: str) -> str:
    """Reject uploads whose declared content type is not an allowed image.

    Args:
        content_type: Already-normalised media type.

    Returns:
        The same content type when it is allowed.

    Raises:
        HTTPException: 415 when the type is missing or unsupported.
    """
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported content type {content_type!r}. "
                f"Expected one of: {sorted(ALLOWED_CONTENT_TYPES)}"
            ),
        )
    return content_type


def validate_image_byte_size(size: int, *, limits: UploadLimits | None = None) -> None:
    """Reject a single-image payload that exceeds ``max_image_bytes``.

    Raises:
        HTTPException: 413 when ``size`` is over the configured ceiling.
    """
    resolved = limits if limits is not None else load_upload_limits()
    if size > resolved.max_image_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(f"Image exceeds max size of {resolved.max_image_bytes} bytes"),
        )


def validate_batch_limits(
    *,
    image_count: int,
    total_bytes: int,
    limits: UploadLimits | None = None,
) -> None:
    """Reject a batch that exceeds count or total-size ceilings.

    Raises:
        HTTPException: 400 when ``image_count`` is too high; 413 when
            ``total_bytes`` exceeds ``max_batch_bytes``.
    """
    resolved = limits if limits is not None else load_upload_limits()
    if image_count < 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Batch must include at least one image",
        )
    if image_count > resolved.max_batch_images:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Batch includes {image_count} images; "
                f"max is {resolved.max_batch_images}"
            ),
        )
    if total_bytes > resolved.max_batch_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Batch exceeds max total size of {resolved.max_batch_bytes} bytes"
            ),
        )


def decode_and_validate_image(
    raw: bytes,
    *,
    content_type: str,
    limits: UploadLimits | None = None,
) -> Image.Image:
    """Decode image bytes and enforce format, side and pixel limits.

    The real codec is taken from the file header (Pillow ``Image.format``),
    not only from the declared content type. Declared type and codec must
    agree, and the codec must be in :data:`ALLOWED_IMAGE_FORMATS`.

    Args:
        raw: Complete upload payload.
        content_type: Normalised, already-allowed media type.
        limits: Optional pre-loaded limits (defaults to env settings).

    Returns:
        A fully loaded Pillow image (caller may convert mode).

    Raises:
        HTTPException: 400/415 for empty, truncated, mislabelled, tiny,
            oversized or decompression-bomb payloads.
    """
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty image upload",
        )

    resolved = limits if limits is not None else load_upload_limits()
    validate_image_byte_size(len(raw), limits=resolved)

    expected_format = _CONTENT_TYPE_TO_FORMAT[content_type]
    # Image.MAX_IMAGE_PIXELS is set once at startup via configure_pillow_limits.
    try:
        image = Image.open(io.BytesIO(raw))
        actual_format = canonical_image_format(image.format)
        if actual_format not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=(
                    f"Unsupported image format {actual_format or 'unknown'!r}. "
                    f"Expected one of: {sorted(ALLOWED_IMAGE_FORMATS)}"
                ),
            )
        if actual_format != expected_format:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=(
                    f"Content type {content_type!r} does not match "
                    f"image format {actual_format!r}"
                ),
            )

        width, height = image.size
        if width < resolved.min_image_side or height < resolved.min_image_side:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Image too small ({width}x{height}); "
                    f"minimum side is {resolved.min_image_side}px"
                ),
            )
        if width > resolved.max_image_side or height > resolved.max_image_side:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Image too large ({width}x{height}); "
                    f"maximum side is {resolved.max_image_side}px"
                ),
            )
        if width * height > resolved.max_image_pixels:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Image dimensions exceed safe decode limits",
            )

        image.load()
    except HTTPException:
        raise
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

    return image
