"""API settings loaded once from environment variables.

``ApiSettings`` is a ``pydantic-settings`` model. Environment variable names
match ``.env.example`` and Compose. Database settings stay in
``models.db.settings`` because training scripts use them without FastAPI.

Load settings at process start, store them on ``app.state``, and read them
through ``api.deps.get_settings``. Changing a key file or other setting
requires a restart.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Self

from pydantic import (
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from api.services.circuit_breaker import BreakerSettings
from api.services.serving_settings import (
    ServingSettings,
    parse_format_overrides,
    parse_version_pins,
)
from api.utils.validators import UploadLimits
from models.db.settings import load_database_settings
from models.serving_metadata import METADATA_FORMATS

ENV_MODELS_DIR = "SERVING_MODELS_DIR"
ENV_INTRA_OP_THREADS = "SERVING_INTRA_OP_NUM_THREADS"
ENV_FORMAT_OVERRIDES = "SERVING_FORMAT_OVERRIDES"
ENV_VERSION_PINS = "SERVING_VERSION_PINS"
ENV_BREAKER_FAILURES = "SERVING_BREAKER_FAILURES"
ENV_BREAKER_WINDOW_SECONDS = "SERVING_BREAKER_WINDOW_SECONDS"
ENV_BREAKER_COOLDOWN_SECONDS = "SERVING_BREAKER_COOLDOWN_SECONDS"

ENV_MAX_IMAGE_BYTES = "API_MAX_IMAGE_BYTES"
ENV_MIN_IMAGE_SIDE = "API_MIN_IMAGE_SIDE"
ENV_MAX_IMAGE_SIDE = "API_MAX_IMAGE_SIDE"
ENV_MAX_IMAGE_PIXELS = "API_MAX_IMAGE_PIXELS"
ENV_MAX_BATCH_IMAGES = "API_MAX_BATCH_IMAGES"
ENV_MAX_BATCH_BYTES = "API_MAX_BATCH_BYTES"

ENV_API_KEY = "API_KEY"
ENV_API_KEYS = "API_KEYS"
ENV_API_KEYS_FILE = "API_KEYS_FILE"
ENV_API_KEY_DEFAULT_TIER = "API_KEY_DEFAULT_TIER"

ENV_REDIS_URL = "REDIS_URL"
ENV_RATE_LIMIT_WINDOW_SECONDS = "RATE_LIMIT_WINDOW_SECONDS"
ENV_RATE_LIMIT_TIERS = "RATE_LIMIT_TIERS"

ENV_CELERY_BROKER_URL = "CELERY_BROKER_URL"
ENV_CELERY_RESULT_BACKEND = "CELERY_RESULT_BACKEND"
ENV_BATCH_INLINE_MAX_IMAGES = "BATCH_INLINE_MAX_IMAGES"
ENV_BATCH_RESULT_TTL_SECONDS = "BATCH_RESULT_TTL_SECONDS"

ENV_CACHE_ENABLED = "CACHE_ENABLED"
ENV_CACHE_TTL_SECONDS = "CACHE_TTL_SECONDS"

DEFAULT_TIER = "free"
KNOWN_TIERS = frozenset({"free", "pro", "internal"})
DEFAULT_REDIS_URL = "redis://localhost:6379/0"
DEFAULT_WINDOW_SECONDS = 60
DEFAULT_TIER_LIMITS: dict[str, int] = {
    "free": 60,
    "pro": 600,
    "internal": 6000,
}
DEFAULT_CACHE_TTL_SECONDS = 3600

_DEFAULT_MODELS_DIR = Path("serving/models")
_DEFAULT_INTRA_OP_THREADS = 0
_DEFAULT_BREAKER_FAILURES = 5
_DEFAULT_BREAKER_WINDOW_SECONDS = 60
_DEFAULT_BREAKER_COOLDOWN_SECONDS = 30
_DEFAULT_MAX_IMAGE_BYTES = 5 * 1024 * 1024
_DEFAULT_MIN_IMAGE_SIDE = 16
_DEFAULT_MAX_IMAGE_SIDE = 4096
_DEFAULT_MAX_IMAGE_PIXELS = 89_478_485
_DEFAULT_MAX_BATCH_IMAGES = 100
_DEFAULT_MAX_BATCH_BYTES = 50 * 1024 * 1024
_DEFAULT_BATCH_INLINE_MAX_IMAGES = 8
_DEFAULT_BATCH_RESULT_TTL_SECONDS = 24 * 60 * 60


def _blank_to_none(value: Any) -> Any:
    """Treat missing or whitespace-only env values as unset."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _strip_inline_comment(value: str) -> str:
    """Drop a trailing ``# comment`` the repo dotenv loader may keep."""
    return value.split("#", 1)[0].strip()


def _parse_non_negative_int(name: str, value: Any, default: int) -> int:
    """Parse an integer ``>= 0``, using ``default`` when unset or blank."""
    value = _blank_to_none(value)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise ValueError(f"{name} must be an integer >= 0")
    if isinstance(value, int):
        parsed = value
    else:
        try:
            parsed = int(str(value).strip())
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer >= 0") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be an integer >= 0")
    return parsed


def _parse_positive_int(
    name: str,
    value: Any,
    default: int,
    *,
    strip_comment: bool = False,
) -> int:
    """Parse a strictly positive integer, using ``default`` when unset."""
    value = _blank_to_none(value)
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if isinstance(value, int):
        parsed = value
        raw_for_error: Any = value
    else:
        text = str(value)
        if strip_comment:
            text = _strip_inline_comment(text)
        else:
            text = text.strip()
        if not text:
            return default
        raw_for_error = value
        try:
            parsed = int(text, 10)
        except ValueError as exc:
            raise ValueError(
                f"{name} must be a positive integer, got {raw_for_error!r}"
            ) from exc
    if parsed < 1:
        raise ValueError(f"{name} must be >= 1, got {parsed}")
    return parsed


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of a plaintext API key.

    Args:
        raw_key: Plaintext key from the client or the ``API_KEY`` variable.

    Returns:
        Lowercase hex SHA-256 digest.
    """
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def parse_key_entry(entry: str, *, source: str) -> tuple[str, str]:
    """Parse a single ``<sha256>:<tier>`` mapping.

    Args:
        entry: One key mapping string.
        source: Label used in validation errors.

    Returns:
        ``(sha256_hex, tier)``.

    Raises:
        ValueError: When the entry shape or tier is invalid.
    """
    text = entry.strip()
    if not text or ":" not in text:
        raise ValueError(f"Invalid API key entry in {source}: {entry!r}")
    digest, _, tier = text.partition(":")
    digest = digest.strip().lower()
    tier = tier.strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(
            f"API key hash in {source} must be a 64-char SHA-256 hex digest"
        )
    if tier not in KNOWN_TIERS:
        raise ValueError(
            f"Unknown API key tier {tier!r} in {source}; "
            f"expected one of {sorted(KNOWN_TIERS)}"
        )
    return digest, tier


def parse_key_entries(text: str, *, source: str) -> dict[str, str]:
    """Parse ``hash:tier`` entries from a multi-line or comma-separated blob.

    Args:
        text: Raw ``API_KEYS`` value or key-file contents.
        source: Label used in validation errors.

    Returns:
        Mapping of key hashes to tier names.
    """
    mapping: dict[str, str] = {}
    normalized = text.replace(",", "\n")
    for line_no, raw_line in enumerate(normalized.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        digest, tier = parse_key_entry(line, source=f"{source}:{line_no}")
        mapping[digest] = tier
    return mapping


def parse_rate_limit_tiers(raw: str | None) -> dict[str, int]:
    """Parse ``RATE_LIMIT_TIERS`` onto the default per-tier limits.

    Args:
        raw: Comma- or newline-separated ``tier:limit`` pairs, or ``None``.

    Returns:
        Mapping of tier name to max requests per window.

    Raises:
        ValueError: A pair is malformed, uses an unknown tier, or is not
            a positive integer.
    """
    tier_limits = dict(DEFAULT_TIER_LIMITS)
    if raw is None or not str(raw).strip():
        return tier_limits
    for part in str(raw).replace("\n", ",").split(","):
        item = part.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                f"Invalid {ENV_RATE_LIMIT_TIERS} entry {item!r}; expected tier:limit"
            )
        tier, _, limit_text = item.partition(":")
        tier = tier.strip().lower()
        if tier not in KNOWN_TIERS:
            raise ValueError(
                f"Unknown rate-limit tier {tier!r}; "
                f"expected one of {sorted(KNOWN_TIERS)}"
            )
        try:
            limit = int(limit_text.strip())
        except ValueError as exc:
            raise ValueError(f"Rate-limit for tier {tier!r} must be positive") from exc
        if limit <= 0:
            raise ValueError(f"Rate-limit for tier {tier!r} must be positive")
        tier_limits[tier] = limit
    return tier_limits


def build_api_key_store(
    *,
    api_key: str | None,
    api_keys: str | None,
    api_keys_file: str | None,
    default_tier: str,
) -> dict[str, str]:
    """Build the ``sha256_hex -> tier`` map from configured key sources.

    File entries override ``API_KEYS``. The legacy plaintext ``API_KEY``
    fills a hash only when that digest is not already listed.

    Args:
        api_key: Optional legacy plaintext key.
        api_keys: Optional hashed key blob.
        api_keys_file: Optional path to a hashed key file.
        default_tier: Tier assigned to the legacy key.

    Returns:
        Mapping of key hashes to tier names.

    Raises:
        ValueError: A configured entry is malformed.
        FileNotFoundError: ``API_KEYS_FILE`` is set but missing.
    """
    mapping: dict[str, str] = {}
    if api_keys and api_keys.strip():
        mapping.update(parse_key_entries(api_keys, source=ENV_API_KEYS))
    file_path = (api_keys_file or "").strip()
    if file_path:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"API_KEYS_FILE not found: {path}")
        mapping.update(parse_key_entries(path.read_text(), source=str(path)))
    legacy = (api_key or "").strip()
    if legacy:
        mapping.setdefault(hash_api_key(legacy), default_tier)
    return mapping


@dataclass(frozen=True)
class RateLimitSettings:
    """Resolved rate-limit configuration from the environment.

    Attributes:
        window_seconds: Sliding window length in seconds.
        tier_limits: Max requests per window keyed by tier name.
        redis_url: Redis connection URL used when no client override is set.
    """

    window_seconds: int
    tier_limits: dict[str, int]
    redis_url: str


@dataclass(frozen=True)
class BatchSettings:
    """Resolved batch-job configuration (G11).

    Attributes:
        inline_max_images: Batches with at most this many images run inside
            the request; larger ones go to the Celery worker.
        result_ttl_seconds: Expiry for stored batch inputs, progress and
            results in Redis (and for Celery task results).
        broker_url: Celery broker URL.
        result_backend: Celery result backend URL.
    """

    inline_max_images: int
    result_ttl_seconds: int
    broker_url: str
    result_backend: str


@dataclass(frozen=True)
class CacheSettings:
    """Resolved result and metadata cache configuration (G10).

    Attributes:
        enabled: Whether the API reads and writes the Redis cache.
        ttl_seconds: Seconds before a cached result or model list expires.
    """

    enabled: bool
    ttl_seconds: int


class ApiSettings(BaseSettings):
    """Serving, breaker, upload, API-key, rate-limit, Redis, batch and cache settings.

    Field names map to the historical environment variables
    (``serving_models_dir`` ← ``SERVING_MODELS_DIR``, and so on). Unknown
    process environment keys are ignored.
    """

    model_config = SettingsConfigDict(
        extra="ignore",
        case_sensitive=False,
        env_file=None,
        populate_by_name=True,
        # The input can hold API_KEY; keep it out of startup errors and logs.
        hide_input_in_errors=True,
    )

    serving_models_dir: Path = Field(default=_DEFAULT_MODELS_DIR)
    serving_intra_op_num_threads: int = Field(default=_DEFAULT_INTRA_OP_THREADS)
    serving_format_overrides: str = Field(default="")
    serving_version_pins: str = Field(default="")
    serving_breaker_failures: int = Field(default=_DEFAULT_BREAKER_FAILURES)
    serving_breaker_window_seconds: int = Field(default=_DEFAULT_BREAKER_WINDOW_SECONDS)
    serving_breaker_cooldown_seconds: int = Field(
        default=_DEFAULT_BREAKER_COOLDOWN_SECONDS
    )

    api_max_image_bytes: int = Field(default=_DEFAULT_MAX_IMAGE_BYTES)
    api_min_image_side: int = Field(default=_DEFAULT_MIN_IMAGE_SIDE)
    api_max_image_side: int = Field(default=_DEFAULT_MAX_IMAGE_SIDE)
    api_max_image_pixels: int = Field(default=_DEFAULT_MAX_IMAGE_PIXELS)
    api_max_batch_images: int = Field(default=_DEFAULT_MAX_BATCH_IMAGES)
    api_max_batch_bytes: int = Field(default=_DEFAULT_MAX_BATCH_BYTES)

    api_key: str | None = Field(default=None)
    api_keys: str = Field(default="")
    api_keys_file: str = Field(default="")
    api_key_default_tier: str = Field(default=DEFAULT_TIER)

    redis_url: str = Field(default=DEFAULT_REDIS_URL)
    rate_limit_window_seconds: int = Field(default=DEFAULT_WINDOW_SECONDS)
    rate_limit_tiers: str = Field(default="")

    celery_broker_url: str = Field(default="")
    celery_result_backend: str = Field(default="")
    batch_inline_max_images: int = Field(default=_DEFAULT_BATCH_INLINE_MAX_IMAGES)
    batch_result_ttl_seconds: int = Field(default=_DEFAULT_BATCH_RESULT_TTL_SECONDS)
    cache_enabled: bool = Field(default=True)
    cache_ttl_seconds: int = Field(default=DEFAULT_CACHE_TTL_SECONDS)

    _format_overrides: dict[str, str] = PrivateAttr(default_factory=dict)
    _version_pins: dict[str, str] = PrivateAttr(default_factory=dict)
    _api_key_store: dict[str, str] = PrivateAttr(default_factory=dict)
    _tier_limits: dict[str, int] = PrivateAttr(default_factory=dict)

    @field_validator("serving_models_dir", mode="before")
    @classmethod
    def _models_dir(cls, value: Any) -> Path:
        value = _blank_to_none(value)
        if value is None:
            return _DEFAULT_MODELS_DIR
        text = str(value).strip()
        return Path(text or _DEFAULT_MODELS_DIR)

    @field_validator("serving_intra_op_num_threads", mode="before")
    @classmethod
    def _intra_op_threads(cls, value: Any) -> int:
        return _parse_non_negative_int(
            ENV_INTRA_OP_THREADS, value, _DEFAULT_INTRA_OP_THREADS
        )

    @field_validator("serving_breaker_failures", mode="before")
    @classmethod
    def _breaker_failures(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_BREAKER_FAILURES,
            value,
            _DEFAULT_BREAKER_FAILURES,
            strip_comment=True,
        )

    @field_validator("serving_breaker_window_seconds", mode="before")
    @classmethod
    def _breaker_window(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_BREAKER_WINDOW_SECONDS,
            value,
            _DEFAULT_BREAKER_WINDOW_SECONDS,
            strip_comment=True,
        )

    @field_validator("serving_breaker_cooldown_seconds", mode="before")
    @classmethod
    def _breaker_cooldown(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_BREAKER_COOLDOWN_SECONDS,
            value,
            _DEFAULT_BREAKER_COOLDOWN_SECONDS,
            strip_comment=True,
        )

    @field_validator(
        "serving_format_overrides",
        "serving_version_pins",
        "api_keys",
        "api_keys_file",
        "rate_limit_tiers",
        "celery_broker_url",
        "celery_result_backend",
        mode="before",
    )
    @classmethod
    def _optional_text(cls, value: Any) -> str:
        value = _blank_to_none(value)
        if value is None:
            return ""
        return str(value)

    @field_validator("api_max_image_bytes", mode="before")
    @classmethod
    def _max_image_bytes(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_MAX_IMAGE_BYTES,
            value,
            _DEFAULT_MAX_IMAGE_BYTES,
            strip_comment=True,
        )

    @field_validator("api_min_image_side", mode="before")
    @classmethod
    def _min_image_side(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_MIN_IMAGE_SIDE,
            value,
            _DEFAULT_MIN_IMAGE_SIDE,
            strip_comment=True,
        )

    @field_validator("api_max_image_side", mode="before")
    @classmethod
    def _max_image_side(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_MAX_IMAGE_SIDE,
            value,
            _DEFAULT_MAX_IMAGE_SIDE,
            strip_comment=True,
        )

    @field_validator("api_max_image_pixels", mode="before")
    @classmethod
    def _max_image_pixels(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_MAX_IMAGE_PIXELS,
            value,
            _DEFAULT_MAX_IMAGE_PIXELS,
            strip_comment=True,
        )

    @field_validator("api_max_batch_images", mode="before")
    @classmethod
    def _max_batch_images(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_MAX_BATCH_IMAGES,
            value,
            _DEFAULT_MAX_BATCH_IMAGES,
            strip_comment=True,
        )

    @field_validator("api_max_batch_bytes", mode="before")
    @classmethod
    def _max_batch_bytes(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_MAX_BATCH_BYTES,
            value,
            _DEFAULT_MAX_BATCH_BYTES,
            strip_comment=True,
        )

    @field_validator("api_key", mode="before")
    @classmethod
    def _legacy_api_key(cls, value: Any) -> str | None:
        value = _blank_to_none(value)
        if value is None:
            return None
        stripped = str(value).strip()
        return stripped or None

    @field_validator("api_key_default_tier", mode="before")
    @classmethod
    def _default_tier(cls, value: Any) -> str:
        value = _blank_to_none(value)
        raw = DEFAULT_TIER if value is None else str(value).strip().lower()
        if raw not in KNOWN_TIERS:
            raise ValueError(
                f"Invalid {ENV_API_KEY_DEFAULT_TIER}={raw!r}; "
                f"expected one of {sorted(KNOWN_TIERS)}"
            )
        return raw

    @field_validator("redis_url", mode="before")
    @classmethod
    def _redis_url(cls, value: Any) -> str:
        value = _blank_to_none(value)
        if value is None:
            return DEFAULT_REDIS_URL
        return str(value).strip() or DEFAULT_REDIS_URL

    @field_validator("rate_limit_window_seconds", mode="before")
    @classmethod
    def _window_seconds(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_RATE_LIMIT_WINDOW_SECONDS,
            value,
            DEFAULT_WINDOW_SECONDS,
        )

    @field_validator("batch_inline_max_images", mode="before")
    @classmethod
    def _batch_inline_max_images(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_BATCH_INLINE_MAX_IMAGES,
            value,
            _DEFAULT_BATCH_INLINE_MAX_IMAGES,
            strip_comment=True,
        )

    @field_validator("batch_result_ttl_seconds", mode="before")
    @classmethod
    def _batch_result_ttl_seconds(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_BATCH_RESULT_TTL_SECONDS,
            value,
            _DEFAULT_BATCH_RESULT_TTL_SECONDS,
            strip_comment=True,
        )

    @field_validator("cache_enabled", mode="before")
    @classmethod
    def _cache_enabled(cls, value: Any) -> Any:
        value = _blank_to_none(value)
        return True if value is None else value

    @field_validator("cache_ttl_seconds", mode="before")
    @classmethod
    def _cache_ttl_seconds(cls, value: Any) -> int:
        return _parse_positive_int(
            ENV_CACHE_TTL_SECONDS,
            value,
            DEFAULT_CACHE_TTL_SECONDS,
            strip_comment=True,
        )

    @model_validator(mode="after")
    def _parse_derived(self) -> Self:
        """Parse overrides, key sources and tier limits after field validation."""
        self._format_overrides = parse_format_overrides(
            self.serving_format_overrides or None
        )
        unknown = {
            fmt
            for fmt in self._format_overrides.values()
            if fmt not in METADATA_FORMATS
        }
        if unknown:
            raise ValueError(
                f"Invalid {ENV_FORMAT_OVERRIDES}; "
                f"format must be one of {sorted(METADATA_FORMATS)}"
            )
        self._version_pins = parse_version_pins(self.serving_version_pins or None)
        self._tier_limits = parse_rate_limit_tiers(self.rate_limit_tiers or None)
        self._api_key_store = build_api_key_store(
            api_key=self.api_key,
            api_keys=self.api_keys,
            api_keys_file=self.api_keys_file,
            default_tier=self.api_key_default_tier,
        )
        return self

    @property
    def serving(self) -> ServingSettings:
        """Return serving settings for the ONNX model registry."""
        return ServingSettings(
            models_dir=self.serving_models_dir,
            intra_op_num_threads=self.serving_intra_op_num_threads,
            format_overrides=dict(self._format_overrides),
            version_pins=dict(self._version_pins),
            breaker=BreakerSettings(
                failure_threshold=self.serving_breaker_failures,
                window_seconds=float(self.serving_breaker_window_seconds),
                cooldown_seconds=float(self.serving_breaker_cooldown_seconds),
            ),
        )

    @property
    def upload_limits(self) -> UploadLimits:
        """Return upload and batch ceilings."""
        return UploadLimits(
            max_image_bytes=self.api_max_image_bytes,
            min_image_side=self.api_min_image_side,
            max_image_side=self.api_max_image_side,
            max_image_pixels=self.api_max_image_pixels,
            max_batch_images=self.api_max_batch_images,
            max_batch_bytes=self.api_max_batch_bytes,
        )

    @property
    def rate_limit(self) -> RateLimitSettings:
        """Return rate-limit window, tier caps and Redis URL."""
        return RateLimitSettings(
            window_seconds=self.rate_limit_window_seconds,
            tier_limits=dict(self._tier_limits),
            redis_url=self.redis_url,
        )

    @property
    def batch(self) -> BatchSettings:
        """Return batch-job limits and the Celery broker and backend URLs.

        Blank ``CELERY_BROKER_URL`` and ``CELERY_RESULT_BACKEND`` fall back
        to ``REDIS_URL``.
        """
        return BatchSettings(
            inline_max_images=self.batch_inline_max_images,
            result_ttl_seconds=self.batch_result_ttl_seconds,
            broker_url=self.celery_broker_url.strip() or self.redis_url,
            result_backend=self.celery_result_backend.strip() or self.redis_url,
        )

    @property
    def cache(self) -> CacheSettings:
        """Return result and metadata cache settings."""
        return CacheSettings(
            enabled=self.cache_enabled,
            ttl_seconds=self.cache_ttl_seconds,
        )

    @property
    def api_key_store(self) -> Mapping[str, str]:
        """Return the loaded ``sha256_hex -> tier`` key map."""
        return MappingProxyType(self._api_key_store)

    @property
    def legacy_api_key(self) -> str | None:
        """Return the legacy plaintext ``API_KEY``, if configured."""
        return self.api_key


def load_api_settings() -> ApiSettings:
    """Load API settings from the process environment.

    Applies the repo-root ``.env`` through :func:`load_database_settings`
    when dotenv loading is enabled, then constructs :class:`ApiSettings`.

    Returns:
        Validated API settings.

    Raises:
        ValueError: A setting is malformed. Invalid values fail here, at
            startup, rather than on the first request.
        FileNotFoundError: ``API_KEYS_FILE`` is set but missing.
    """
    load_database_settings()
    try:
        return ApiSettings()
    except ValidationError as exc:
        raise ValueError(f"Invalid API settings: {exc}") from exc
