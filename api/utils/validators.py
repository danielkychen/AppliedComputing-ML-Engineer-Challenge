"""Upload and batch input limits for the inference API.

Limits come from :mod:`api.settings`, loaded once at process start. Routers
keep calling :func:`api.utils.image_processing.read_image_upload`; that helper
delegates format, dimension and decompression checks here so parallel router
work (G3) does not need to change.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from PIL import Image, UnidentifiedImageError

from api.exceptions import APIError, InvalidImage, InvalidRequest, status_to_code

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


def _image_error(status_code: int, message: str) -> InvalidImage:
    """Return a typed upload error that keeps the HTTP status and its code.

    Args:
        status_code: 400, 413 or 415.
        message: User-facing reason.
    """
    return InvalidImage(
        message, code=status_to_code(status_code), status_code=status_code
    )


def _batch_error(status_code: int, message: str) -> InvalidRequest:
    """Return a typed batch-limit error that keeps the HTTP status and its code.

    Args:
        status_code: 400 or 413.
        message: User-facing reason.
    """
    return InvalidRequest(
        message, code=status_to_code(status_code), status_code=status_code
    )


def canonical_image_format(raw_format: str | None) -> str:
    """Normalise a Pillow codec name to one of the allowed image formats."""
    actual = (raw_format or "").upper()
    return _FORMAT_ALIASES.get(actual, actual)


def load_upload_limits() -> UploadLimits:
    """Return upload limits from the shared API settings loader.

    Missing or blank variables keep the documented defaults. Invalid values
    raise ``ValueError`` so misconfiguration fails at startup.
    """
    from api.settings import load_api_settings

    return load_api_settings().upload_limits


def configure_pillow_limits(limits: UploadLimits | None = None) -> None:
    """Apply the upload pixel ceiling to Pillow's process-wide bomb limit.

    Call once at process startup (see ``api.main`` lifespan). Per-request
    set/restore races under concurrent uploads on thread workers.

    Args:
        limits: Optional pre-loaded limits; defaults to :func:`load_upload_limits`.
            Startup passes the limits stored on the loaded API settings.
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
        InvalidImage: 415 when the type is missing or unsupported.
    """
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise _image_error(
            415,
            (
                f"Unsupported content type {content_type!r}. "
                f"Expected one of: {sorted(ALLOWED_CONTENT_TYPES)}"
            ),
        )
    return content_type


def validate_image_byte_size(size: int, *, limits: UploadLimits | None = None) -> None:
    """Reject a single-image payload that exceeds ``max_image_bytes``.

    Raises:
        InvalidImage: 413 when ``size`` is over the configured ceiling.
    """
    resolved = limits if limits is not None else load_upload_limits()
    if size > resolved.max_image_bytes:
        raise _image_error(
            413,
            (f"Image exceeds max size of {resolved.max_image_bytes} bytes"),
        )


def validate_batch_limits(
    *,
    image_count: int,
    total_bytes: int,
    limits: UploadLimits | None = None,
) -> None:
    """Reject a batch that exceeds count or total-size ceilings.

    Raises:
        InvalidRequest: 400 when ``image_count`` is too high; 413 when
            ``total_bytes`` exceeds ``max_batch_bytes``.
    """
    resolved = limits if limits is not None else load_upload_limits()
    if image_count < 1:
        raise _batch_error(
            400,
            "Batch must include at least one image",
        )
    if image_count > resolved.max_batch_images:
        raise _batch_error(
            400,
            (
                f"Batch includes {image_count} images; "
                f"max is {resolved.max_batch_images}"
            ),
        )
    if total_bytes > resolved.max_batch_bytes:
        raise _batch_error(
            413,
            (f"Batch exceeds max total size of {resolved.max_batch_bytes} bytes"),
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
        InvalidImage: 400/415 for empty, truncated, mislabelled, tiny,
            oversized or decompression-bomb payloads.
    """
    if not raw:
        raise _image_error(
            400,
            "Empty image upload",
        )

    resolved = limits if limits is not None else load_upload_limits()
    validate_image_byte_size(len(raw), limits=resolved)

    expected_format = _CONTENT_TYPE_TO_FORMAT[content_type]
    # Image.MAX_IMAGE_PIXELS is set once at startup via configure_pillow_limits.
    try:
        image = Image.open(io.BytesIO(raw))
        actual_format = canonical_image_format(image.format)
        if actual_format not in ALLOWED_IMAGE_FORMATS:
            raise _image_error(
                415,
                (
                    f"Unsupported image format {actual_format or 'unknown'!r}. "
                    f"Expected one of: {sorted(ALLOWED_IMAGE_FORMATS)}"
                ),
            )
        if actual_format != expected_format:
            raise _image_error(
                415,
                (
                    f"Content type {content_type!r} does not match "
                    f"image format {actual_format!r}"
                ),
            )

        width, height = image.size
        if width < resolved.min_image_side or height < resolved.min_image_side:
            raise _image_error(
                400,
                (
                    f"Image too small ({width}x{height}); "
                    f"minimum side is {resolved.min_image_side}px"
                ),
            )
        if width > resolved.max_image_side or height > resolved.max_image_side:
            raise _image_error(
                400,
                (
                    f"Image too large ({width}x{height}); "
                    f"maximum side is {resolved.max_image_side}px"
                ),
            )
        if width * height > resolved.max_image_pixels:
            raise _image_error(
                400,
                "Image dimensions exceed safe decode limits",
            )

        image.load()
    except APIError:
        raise
    except UnidentifiedImageError as exc:
        raise _image_error(
            400,
            "Upload is not a valid image",
        ) from exc
    except Image.DecompressionBombError as exc:
        raise _image_error(
            400,
            "Image dimensions exceed safe decode limits",
        ) from exc
    except OSError as exc:
        raise _image_error(
            400,
            f"Failed to decode image: {exc}",
        ) from exc

    return image
