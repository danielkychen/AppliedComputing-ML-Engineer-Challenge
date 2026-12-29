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
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Self
from urllib.parse import quote

from pydantic import (
    NonNegativeInt,
    PositiveInt,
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
from models.db.settings import load_database_settings, read_password_file

ENV_MODELS_DIR = "SERVING_MODELS_DIR"
ENV_INTRA_OP_THREADS = "SERVING_INTRA_OP_NUM_THREADS"
ENV_MAX_IMAGE_BYTES = "API_MAX_IMAGE_BYTES"
ENV_API_KEY = "API_KEY"
ENV_API_KEYS = "API_KEYS"
ENV_API_KEYS_FILE = "API_KEYS_FILE"
ENV_API_KEY_DEFAULT_TIER = "API_KEY_DEFAULT_TIER"
ENV_API_KEY_DEFAULT_ROLE = "API_KEY_DEFAULT_ROLE"
ENV_REDIS_URL = "REDIS_URL"
ENV_REDIS_PASSWORD_FILE = "REDIS_PASSWORD_FILE"
ENV_RATE_LIMIT_WINDOW_SECONDS = "RATE_LIMIT_WINDOW_SECONDS"
ENV_RATE_LIMIT_TIERS = "RATE_LIMIT_TIERS"
ENV_CACHE_ENABLED = "CACHE_ENABLED"
ENV_CACHE_TTL_SECONDS = "CACHE_TTL_SECONDS"

DEFAULT_TIER = "free"
KNOWN_TIERS = frozenset({"free", "pro", "internal"})
DEFAULT_REDIS_URL = "redis://localhost:6379/0"
# Schemes that redis-py, Celery's broker and Celery's result backend accept.
_REDIS_SCHEMES = frozenset(
    {"redis", "rediss", "unix", "sentinel", "socket", "redis+socket", "rediss+socket"}
)
_URL_FIELDS = frozenset(
    {
        "redis_url",
        "celery_broker_url",
        "celery_result_backend",
        "broker_url",
        "result_backend",
    }
)
_MASKED_PASSWORD = "***"
DEFAULT_TIER_LIMITS: dict[str, int] = {
    "free": 60,
    "pro": 600,
    "internal": 6000,
}
DEFAULT_CACHE_TTL_SECONDS = 3600


class ApiKeyRole(StrEnum):
    """What an API key may call.

    Attributes:
        INFERENCE: Classify, detect, similarity search and batch jobs.
        ADMIN: Everything, including the catalog and the prediction log.
    """

    INFERENCE = "inference"
    ADMIN = "admin"


@dataclass(frozen=True)
class ApiKeyGrant:
    """What a configured API key is given.

    Attributes:
        tier: Rate-limit tier name (``free``, ``pro``, or ``internal``).
        role: Routes the key may call.
    """

    tier: str
    role: ApiKeyRole


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of a plaintext API key.

    Args:
        raw_key: Plaintext key from the client or the ``API_KEY`` variable.

    Returns:
        Lowercase hex SHA-256 digest.
    """
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def parse_key_entry(entry: str, *, source: str) -> tuple[str, ApiKeyGrant]:
    """Parse a single ``<sha256>:<tier>[:<role>]`` mapping.

    An entry without a role is an ``inference`` key.

    Args:
        entry: One key mapping string.
        source: Label used in validation errors.

    Returns:
        ``(sha256_hex, grant)``.

    Raises:
        ValueError: When the entry shape, tier or role is invalid.
    """
    fields = [field.strip().lower() for field in entry.split(":")]
    if len(fields) not in (2, 3):
        raise ValueError(
            f"Invalid API key entry in {source}: {entry!r}; "
            "expected <sha256>:<tier>[:<role>]"
        )
    digest, tier = fields[:2]
    role = fields[2] if len(fields) == 3 else ApiKeyRole.INFERENCE
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(
            f"API key hash in {source} must be a 64-char SHA-256 hex digest"
        )
    if tier not in KNOWN_TIERS:
        raise ValueError(
            f"Unknown API key tier {tier!r} in {source}; "
            f"expected one of {sorted(KNOWN_TIERS)}"
        )
    if role not in ApiKeyRole:
        raise ValueError(
            f"Unknown API key role {role!r} in {source}; "
            f"expected one of {[known.value for known in ApiKeyRole]}"
        )
    return digest, ApiKeyGrant(tier=tier, role=ApiKeyRole(role))


def parse_key_entries(text: str, *, source: str) -> dict[str, ApiKeyGrant]:
    """Parse ``hash:tier[:role]`` entries from a multi-line or comma-separated blob.

    Args:
        text: Raw ``API_KEYS`` value or key-file contents.
        source: Label used in validation errors.

    Returns:
        Mapping of key hashes to their tier and role.
    """
    mapping: dict[str, ApiKeyGrant] = {}
    normalized = text.replace(",", "\n")
    for line_no, raw_line in enumerate(normalized.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        digest, grant = parse_key_entry(line, source=f"{source}:{line_no}")
        mapping[digest] = grant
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
    default_grant: ApiKeyGrant,
) -> dict[str, ApiKeyGrant]:
    """Build the ``sha256_hex -> grant`` map from configured key sources.

    File entries override ``API_KEYS``. The legacy plaintext ``API_KEY``
    fills a hash only when that digest is not already listed.

    Args:
        api_key: Optional legacy plaintext key.
        api_keys: Optional hashed key blob.
        api_keys_file: Optional path to a hashed key file.
        default_grant: Tier and role assigned to the legacy key.

    Returns:
        Mapping of key hashes to their tier and role.

    Raises:
        ValueError: A configured entry is malformed.
        FileNotFoundError: ``API_KEYS_FILE`` is set but missing.
    """
    mapping: dict[str, ApiKeyGrant] = {}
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
        mapping.setdefault(hash_api_key(legacy), default_grant)
    return mapping


def _split_url(url: str) -> tuple[str, str, str]:
    """Return ``(scheme, netloc, rest)`` of a ``scheme://netloc/rest`` URL."""
    scheme, _, remainder = url.partition("://")
    end = min(
        (index for index in map(remainder.find, "/?#") if index != -1),
        default=len(remainder),
    )
    return scheme, remainder[:end], remainder[end:]


def _is_redis_url(url: str) -> bool:
    scheme, separator, _ = url.partition("://")
    return bool(separator) and scheme.lower() in _REDIS_SCHEMES


def with_redis_password(url: str, password: str) -> str:
    """Return a Redis URL that carries ``password``, URL-encoded.

    An existing username stays, and an existing password is replaced.
    Semicolon-separated URLs, which Celery accepts for a broker, each get it.

    Args:
        url: One Redis URL, or several separated by semicolons.
        password: Plaintext password.

    Returns:
        The URL with ``password`` in its user information.
    """
    encoded = quote(password, safe="")
    return ";".join(_replace_password(part, encoded) for part in url.split(";"))


def _replace_password(url: str, encoded: str) -> str:
    scheme, netloc, rest = _split_url(url)
    userinfo, at, host = netloc.rpartition("@")
    username = userinfo.partition(":")[0] if at else ""
    return f"{scheme}://{username}:{encoded}@{host}{rest}"


def _mask_url_password(url: str) -> str:
    """Return ``url`` with any password replaced, for reprs."""
    masked = []
    for part in url.split(";"):
        _, netloc, _ = _split_url(part)
        userinfo, at, _ = netloc.rpartition("@")
        if "://" in part and at and ":" in userinfo:
            part = _replace_password(part, _MASKED_PASSWORD)
        masked.append(part)
    return ";".join(masked)


def _masked_repr(settings: Any) -> str:
    """Return a dataclass repr that hides the passwords in its URLs."""
    values = []
    for item in fields(settings):
        value = getattr(settings, item.name)
        if item.name in _URL_FIELDS:
            value = _mask_url_password(value)
        values.append(f"{item.name}={value!r}")
    return f"{type(settings).__name__}({', '.join(values)})"


@dataclass(frozen=True, repr=False)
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

    __repr__ = _masked_repr


@dataclass(frozen=True, repr=False)
class BatchSettings:
    """Resolved batch-job configuration.

    Attributes:
        inline_max_images: Batches with at most this many images run inside
            the request; larger ones go to the Celery worker.
        result_ttl_seconds: Expiry for stored batch inputs, progress and
            results in Redis (and for Celery task results).
        visibility_timeout_seconds: Seconds after which Redis gives a job
            that a worker started but never finished to another worker. Keep
            it above the longest job, or that job runs twice at once.
        broker_url: Celery broker URL.
        result_backend: Celery result backend URL.
    """

    inline_max_images: int
    result_ttl_seconds: int
    visibility_timeout_seconds: int
    broker_url: str
    result_backend: str

    __repr__ = _masked_repr


@dataclass(frozen=True)
class CacheSettings:
    """Resolved result and metadata cache configuration.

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

    serving_models_dir: Path = Path("serving/models")
    serving_intra_op_num_threads: NonNegativeInt = 0
    serving_format_overrides: str = ""
    serving_version_pins: str = ""
    serving_breaker_failures: PositiveInt = BreakerSettings.failure_threshold
    serving_breaker_window_seconds: PositiveInt = int(BreakerSettings.window_seconds)
    serving_breaker_cooldown_seconds: PositiveInt = int(
        BreakerSettings.cooldown_seconds
    )

    api_max_image_bytes: PositiveInt = UploadLimits.max_image_bytes
    api_min_image_side: PositiveInt = UploadLimits.min_image_side
    api_max_image_side: PositiveInt = UploadLimits.max_image_side
    api_max_image_pixels: PositiveInt = UploadLimits.max_image_pixels
    api_max_batch_images: PositiveInt = UploadLimits.max_batch_images
    api_max_batch_bytes: PositiveInt = UploadLimits.max_batch_bytes

    api_key: str | None = None
    api_keys: str = ""
    api_keys_file: str = ""
    api_key_default_tier: str = DEFAULT_TIER
    api_key_default_role: ApiKeyRole = ApiKeyRole.ADMIN

    redis_url: str = DEFAULT_REDIS_URL
    redis_password_file: str = ""
    rate_limit_window_seconds: PositiveInt = 60
    rate_limit_tiers: str = ""

    celery_broker_url: str = ""
    celery_result_backend: str = ""
    batch_inline_max_images: PositiveInt = 8
    batch_result_ttl_seconds: PositiveInt = 24 * 60 * 60
    batch_visibility_timeout_seconds: PositiveInt = 10 * 60
    cache_enabled: bool = True
    cache_ttl_seconds: PositiveInt = DEFAULT_CACHE_TTL_SECONDS

    _format_overrides: dict[str, str] = PrivateAttr(default_factory=dict)
    _version_pins: dict[str, str] = PrivateAttr(default_factory=dict)
    _api_key_store: dict[str, ApiKeyGrant] = PrivateAttr(default_factory=dict)
    _tier_limits: dict[str, int] = PrivateAttr(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _drop_blank_values(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Strip text and leave out blank values, so field defaults apply.

        Integers may carry a trailing ``# comment`` that the repo dotenv
        loader keeps.
        """
        cleaned: dict[str, Any] = {}
        for name, value in data.items():
            field = cls.model_fields.get(name)
            is_int = field is not None and field.annotation is int
            if is_int and isinstance(value, bool):
                raise ValueError(f"{name.upper()} must be an integer")
            if isinstance(value, str):
                value = (value.split("#", 1)[0] if is_int else value).strip()
            if value not in (None, ""):
                cleaned[name] = value
        return cleaned

    @field_validator("api_key_default_tier")
    @classmethod
    def _default_tier(cls, value: str) -> str:
        tier = value.lower()
        if tier not in KNOWN_TIERS:
            raise ValueError(f"unknown tier; expected one of {sorted(KNOWN_TIERS)}")
        return tier

    @field_validator("api_key_default_role", mode="before")
    @classmethod
    def _default_role(cls, value: Any) -> str:
        return str(value).lower()

    @model_validator(mode="after")
    def _parse_derived(self) -> Self:
        """Parse overrides, key sources and tier limits after field validation."""
        self._format_overrides = parse_format_overrides(
            self.serving_format_overrides or None
        )
        self._version_pins = parse_version_pins(self.serving_version_pins or None)
        self._tier_limits = parse_rate_limit_tiers(self.rate_limit_tiers or None)
        self._api_key_store = build_api_key_store(
            api_key=self.api_key,
            api_keys=self.api_keys,
            api_keys_file=self.api_keys_file,
            default_grant=ApiKeyGrant(
                tier=self.api_key_default_tier, role=self.api_key_default_role
            ),
        )
        self._apply_redis_password()
        return self

    def _apply_redis_password(self) -> None:
        """Put the password from ``REDIS_PASSWORD_FILE`` into the Redis URLs.

        Explicit Celery URLs get it when they point at Redis. Other brokers
        and backends, such as ``memory://``, stay as they are.
        """
        if not self.redis_password_file:
            return
        password = read_password_file(
            Path(self.redis_password_file), source=ENV_REDIS_PASSWORD_FILE
        )
        if not password or "\n" in password:
            raise ValueError(f"{ENV_REDIS_PASSWORD_FILE} must hold one non-empty line")
        if not _is_redis_url(self.redis_url):
            raise ValueError(
                f"{ENV_REDIS_URL} must be a Redis URL when "
                f"{ENV_REDIS_PASSWORD_FILE} is set"
            )
        self.redis_url = with_redis_password(self.redis_url, password)
        for name in ("celery_broker_url", "celery_result_backend"):
            url = getattr(self, name)
            if url and all(_is_redis_url(part) for part in url.split(";")):
                setattr(self, name, with_redis_password(url, password))

    def __repr_args__(self) -> Iterable[tuple[str | None, Any]]:
        """Return the fields to show, with the passwords in URLs masked."""
        for name, value in super().__repr_args__():
            yield name, _mask_url_password(value) if name in _URL_FIELDS else value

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
            visibility_timeout_seconds=self.batch_visibility_timeout_seconds,
            broker_url=self.celery_broker_url or self.redis_url,
            result_backend=self.celery_result_backend or self.redis_url,
        )

    @property
    def cache(self) -> CacheSettings:
        """Return result and metadata cache settings."""
        return CacheSettings(
            enabled=self.cache_enabled,
            ttl_seconds=self.cache_ttl_seconds,
        )

    @property
    def api_key_store(self) -> Mapping[str, ApiKeyGrant]:
        """Return the loaded ``sha256_hex -> grant`` key map."""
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
        FileNotFoundError: ``API_KEYS_FILE`` or ``REDIS_PASSWORD_FILE`` is set
            but missing.
    """
    load_database_settings()
    try:
        return ApiSettings()
    except ValidationError as exc:
        # Name the variable, not the field: every field is its lower-cased name.
        details = "; ".join(
            ": ".join([*(str(part).upper() for part in error["loc"]), error["msg"]])
            for error in exc.errors()
        )
        raise ValueError(f"Invalid API settings: {details}") from exc
