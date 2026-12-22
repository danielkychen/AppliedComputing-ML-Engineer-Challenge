"""In-memory Pillow fixtures for G12 upload validation."""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import pytest
from fastapi import UploadFile
from PIL import Image
from starlette.datastructures import Headers

from api.exceptions import InvalidImage, InvalidRequest
from api.utils import validators
from api.utils.image_processing import read_image_upload
from api.utils.validators import (
    UploadLimits,
    configure_pillow_limits,
    decode_and_validate_image,
    load_upload_limits,
    validate_batch_limits,
)


def _png_bytes(size: tuple[int, int] = (32, 32), *, color: Any = (10, 20, 30)) -> bytes:
    image = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(size: tuple[int, int] = (32, 32)) -> bytes:
    image = Image.new("RGB", size, color=(40, 50, 60))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _mpo_bytes(size: tuple[int, int] = (32, 32)) -> bytes:
    primary = Image.new("RGB", size, color=(10, 20, 30))
    secondary = Image.new("RGB", size, color=(40, 50, 60))
    buf = io.BytesIO()
    primary.save(buf, format="MPO", save_all=True, append_images=[secondary])
    return buf.getvalue()


def _upload(data: bytes, content_type: str, filename: str = "sample.bin") -> UploadFile:
    return UploadFile(
        file=io.BytesIO(data),
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )


def _tight_limits(**overrides: Any) -> UploadLimits:
    base = UploadLimits(
        max_image_bytes=64 * 1024,
        min_image_side=16,
        max_image_side=64,
        max_image_pixels=64 * 64,
        max_batch_images=3,
        max_batch_bytes=128 * 1024,
    )
    return replace(base, **overrides) if overrides else base


def test_load_upload_limits_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        validators.ENV_MAX_IMAGE_BYTES,
        validators.ENV_MIN_IMAGE_SIDE,
        validators.ENV_MAX_IMAGE_SIDE,
        validators.ENV_MAX_IMAGE_PIXELS,
        validators.ENV_MAX_BATCH_IMAGES,
        validators.ENV_MAX_BATCH_BYTES,
    ):
        monkeypatch.delenv(name, raising=False)

    limits = load_upload_limits()
    assert limits.max_image_bytes == 5 * 1024 * 1024
    assert limits.min_image_side == 16
    assert limits.max_image_side == 4096
    assert limits.max_image_pixels == 89_478_485
    assert limits.max_batch_images == 100
    assert limits.max_batch_bytes == 50 * 1024 * 1024


def test_load_upload_limits_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(validators.ENV_MAX_IMAGE_BYTES, "1024")
    monkeypatch.setenv(validators.ENV_MIN_IMAGE_SIDE, "8")
    monkeypatch.setenv(validators.ENV_MAX_IMAGE_SIDE, "128")
    monkeypatch.setenv(validators.ENV_MAX_IMAGE_PIXELS, "1000")
    monkeypatch.setenv(validators.ENV_MAX_BATCH_IMAGES, "5")
    monkeypatch.setenv(validators.ENV_MAX_BATCH_BYTES, "4096")

    limits = load_upload_limits()
    assert limits == UploadLimits(
        max_image_bytes=1024,
        min_image_side=8,
        max_image_side=128,
        max_image_pixels=1000,
        max_batch_images=5,
        max_batch_bytes=4096,
    )


def test_load_upload_limits_strips_inline_comments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        validators.ENV_MAX_IMAGE_BYTES,
        "2048  # single image; 413 when exceeded",
    )
    assert load_upload_limits().max_image_bytes == 2048


def test_decode_accepts_matching_png() -> None:
    raw = _png_bytes((32, 32))
    image = decode_and_validate_image(
        raw,
        content_type="image/png",
        limits=_tight_limits(),
    )
    assert image.size == (32, 32)


def test_mpo_labelled_as_jpeg_is_accepted() -> None:
    raw = _mpo_bytes((32, 32))
    assert Image.open(io.BytesIO(raw)).format == "MPO"
    image = decode_and_validate_image(
        raw,
        content_type="image/jpeg",
        limits=_tight_limits(),
    )
    assert image.size == (32, 32)


def test_png_labelled_as_jpeg_is_rejected() -> None:
    raw = _png_bytes((32, 32))
    with pytest.raises(InvalidImage) as exc_info:
        decode_and_validate_image(
            raw,
            content_type="image/jpeg",
            limits=_tight_limits(),
        )
    assert exc_info.value.status_code == 415
    assert exc_info.value.code == "unsupported_media_type"
    assert "does not match" in exc_info.value.message.lower()


def test_tiny_image_is_rejected() -> None:
    raw = _png_bytes((8, 8))
    with pytest.raises(InvalidImage) as exc_info:
        decode_and_validate_image(
            raw,
            content_type="image/png",
            limits=_tight_limits(min_image_side=16),
        )
    assert exc_info.value.status_code == 400
    assert "too small" in exc_info.value.message.lower()


def test_oversized_side_is_rejected() -> None:
    raw = _png_bytes((80, 32))
    with pytest.raises(InvalidImage) as exc_info:
        decode_and_validate_image(
            raw,
            content_type="image/png",
            limits=_tight_limits(max_image_side=64, max_image_pixels=80 * 32),
        )
    assert exc_info.value.status_code == 400
    assert "too large" in exc_info.value.message.lower()


def test_decompression_bomb_is_rejected() -> None:
    # Encode a 128x128 PNG, then enforce a 64-pixel decode ceiling.
    raw = _png_bytes((128, 128))
    with pytest.raises(InvalidImage) as exc_info:
        decode_and_validate_image(
            raw,
            content_type="image/png",
            limits=_tight_limits(
                max_image_side=256,
                max_image_pixels=64,
            ),
        )
    assert exc_info.value.status_code == 400
    assert "safe decode" in exc_info.value.message.lower()


def test_truncated_file_is_rejected() -> None:
    raw = _jpeg_bytes((48, 48))
    truncated = raw[: max(32, len(raw) // 4)]
    with pytest.raises(InvalidImage) as exc_info:
        decode_and_validate_image(
            truncated,
            content_type="image/jpeg",
            limits=_tight_limits(),
        )
    assert exc_info.value.status_code == 400
    detail = exc_info.value.message.lower()
    assert "failed to decode" in detail or "not a valid image" in detail


def test_read_image_upload_wires_validators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(validators.ENV_MIN_IMAGE_SIDE, "16")
    monkeypatch.setenv(validators.ENV_MAX_IMAGE_SIDE, "64")
    monkeypatch.setenv(validators.ENV_MAX_IMAGE_PIXELS, "4096")
    monkeypatch.setenv(validators.ENV_MAX_IMAGE_BYTES, str(64 * 1024))

    image, raw, content_type = read_image_upload(
        _upload(_png_bytes((32, 32)), "image/png", "ok.png")
    )
    assert image.mode == "RGB"
    assert content_type == "image/png"
    assert raw.startswith(b"\x89PNG")

    with pytest.raises(InvalidImage) as mismatch:
        read_image_upload(_upload(_png_bytes((32, 32)), "image/jpeg", "lie.jpg"))
    assert mismatch.value.status_code == 415

    with pytest.raises(InvalidImage) as tiny:
        read_image_upload(_upload(_png_bytes((8, 8)), "image/png", "tiny.png"))
    assert tiny.value.status_code == 400


def test_validate_batch_limits() -> None:
    limits = _tight_limits(max_batch_images=2, max_batch_bytes=100)
    validate_batch_limits(image_count=2, total_bytes=50, limits=limits)

    with pytest.raises(InvalidRequest) as count_exc:
        validate_batch_limits(image_count=3, total_bytes=10, limits=limits)
    assert count_exc.value.status_code == 400
    assert "max is 2" in count_exc.value.message

    with pytest.raises(InvalidRequest) as size_exc:
        validate_batch_limits(image_count=1, total_bytes=101, limits=limits)
    assert size_exc.value.status_code == 413
    assert size_exc.value.code == "payload_too_large"

    with pytest.raises(InvalidRequest) as empty_exc:
        validate_batch_limits(image_count=0, total_bytes=0, limits=limits)
    assert empty_exc.value.status_code == 400


def test_concurrent_uploads_leave_max_image_pixels_unchanged() -> None:
    """Decode must not toggle Pillow's process-wide ``MAX_IMAGE_PIXELS``."""
    limits = _tight_limits(max_image_pixels=89_478_485)
    previous = Image.MAX_IMAGE_PIXELS
    try:
        configure_pillow_limits(limits)
        assert Image.MAX_IMAGE_PIXELS == limits.max_image_pixels
        raw = _png_bytes((32, 32))

        def _decode(_: int) -> tuple[int, int]:
            image = decode_and_validate_image(
                raw,
                content_type="image/png",
                limits=limits,
            )
            return image.size

        with ThreadPoolExecutor(max_workers=8) as pool:
            sizes = list(pool.map(_decode, range(32)))

        assert all(size == (32, 32) for size in sizes)
        assert Image.MAX_IMAGE_PIXELS == limits.max_image_pixels
    finally:
        Image.MAX_IMAGE_PIXELS = previous
