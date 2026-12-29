"""API settings defaults, validation, startup errors and dependency overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from api.deps import get_settings
from api.middleware.auth import hash_api_key
from api.services.batch_service import batch_store_from_settings
from api.services.redis_pool import create_redis_pool
from api.services.serving_settings import ENV_FORMAT_OVERRIDES
from api.settings import (
    ENV_API_KEY,
    ENV_API_KEY_DEFAULT_ROLE,
    ENV_API_KEY_DEFAULT_TIER,
    ENV_API_KEYS,
    ENV_API_KEYS_FILE,
    ENV_CACHE_ENABLED,
    ENV_CACHE_TTL_SECONDS,
    ENV_INTRA_OP_THREADS,
    ENV_MAX_IMAGE_BYTES,
    ENV_MODELS_DIR,
    ENV_RATE_LIMIT_TIERS,
    ENV_RATE_LIMIT_WINDOW_SECONDS,
    ENV_REDIS_PASSWORD_FILE,
    ENV_REDIS_URL,
    ApiKeyGrant,
    ApiKeyRole,
    ApiSettings,
    load_api_settings,
)
from models.db.settings import (
    ENV_DATABASE_ENABLED,
    ENV_DATABASE_URL,
    ENV_LOAD_DOTENV,
    ENV_MIGRATE_ON_STARTUP,
)

_API_ENV_VARS = (
    ENV_MODELS_DIR,
    ENV_INTRA_OP_THREADS,
    ENV_FORMAT_OVERRIDES,
    ENV_MAX_IMAGE_BYTES,
    "API_MIN_IMAGE_SIDE",
    "API_MAX_IMAGE_SIDE",
    "API_MAX_IMAGE_PIXELS",
    "API_MAX_BATCH_IMAGES",
    "API_MAX_BATCH_BYTES",
    ENV_API_KEY,
    ENV_API_KEYS,
    ENV_API_KEYS_FILE,
    ENV_API_KEY_DEFAULT_TIER,
    ENV_API_KEY_DEFAULT_ROLE,
    ENV_REDIS_URL,
    ENV_REDIS_PASSWORD_FILE,
    "CELERY_BROKER_URL",
    "CELERY_RESULT_BACKEND",
    ENV_RATE_LIMIT_WINDOW_SECONDS,
    ENV_RATE_LIMIT_TIERS,
    ENV_CACHE_ENABLED,
    ENV_CACHE_TTL_SECONDS,
)


@pytest.fixture
def clear_api_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset API settings so defaults are observable."""
    for name in _API_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_settings_defaults(clear_api_env: None) -> None:
    settings = load_api_settings()
    assert settings.serving.models_dir == Path("serving/models")
    assert settings.serving.intra_op_num_threads == 0
    assert settings.serving.format_overrides == {}
    assert settings.upload_limits.max_image_bytes == 5 * 1024 * 1024
    assert settings.upload_limits.min_image_side == 16
    assert settings.upload_limits.max_image_side == 4096
    assert settings.upload_limits.max_image_pixels == 89_478_485
    assert settings.upload_limits.max_batch_images == 100
    assert settings.upload_limits.max_batch_bytes == 50 * 1024 * 1024
    assert settings.legacy_api_key is None
    assert dict(settings.api_key_store) == {}
    assert settings.rate_limit.window_seconds == 60
    assert settings.rate_limit.tier_limits == {
        "free": 60,
        "pro": 600,
        "internal": 6000,
    }
    assert settings.rate_limit.redis_url == "redis://localhost:6379/0"
    assert settings.cache.enabled is True
    assert settings.cache.ttl_seconds == 3600


def test_cache_settings_from_env(
    clear_api_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_CACHE_ENABLED, "false")
    monkeypatch.setenv(ENV_CACHE_TTL_SECONDS, "90")
    settings = load_api_settings()
    assert settings.cache.enabled is False
    assert settings.cache.ttl_seconds == 90

    monkeypatch.setenv(ENV_CACHE_ENABLED, "")
    assert load_api_settings().cache.enabled is True


def test_settings_read_unchanged_env_names(
    clear_api_env: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    digest = hash_api_key("settings-key")
    keys_file = tmp_path / "keys.txt"
    keys_file.write_text(f"{digest}:pro\n")
    monkeypatch.setenv(ENV_MODELS_DIR, str(tmp_path / "bundles"))
    monkeypatch.setenv(ENV_INTRA_OP_THREADS, "2")
    monkeypatch.setenv(ENV_FORMAT_OVERRIDES, "yolov8n=int8")
    monkeypatch.setenv(ENV_MAX_IMAGE_BYTES, "2048  # comment kept by dotenv")
    monkeypatch.setenv(ENV_API_KEYS_FILE, str(keys_file))
    monkeypatch.setenv(ENV_REDIS_URL, "redis://redis:6379/1")
    monkeypatch.setenv(ENV_RATE_LIMIT_WINDOW_SECONDS, "30")
    monkeypatch.setenv(ENV_RATE_LIMIT_TIERS, "free:2,pro:3,internal:4")

    settings = load_api_settings()
    assert settings.serving.models_dir == tmp_path / "bundles"
    assert settings.serving.intra_op_num_threads == 2
    assert settings.serving.format_overrides == {"yolov8n": "int8"}
    assert settings.upload_limits.max_image_bytes == 2048
    assert settings.api_key_store[digest].tier == "pro"
    assert settings.rate_limit.redis_url == "redis://redis:6379/1"
    assert settings.rate_limit.window_seconds == 30
    assert settings.rate_limit.tier_limits["free"] == 2


@pytest.mark.parametrize(
    ("name", "value", "match"),
    [
        (ENV_INTRA_OP_THREADS, "-1", "SERVING_INTRA_OP_NUM_THREADS"),
        (ENV_INTRA_OP_THREADS, "nope", "SERVING_INTRA_OP_NUM_THREADS"),
        (ENV_FORMAT_OVERRIDES, "yolov8n", "SERVING_FORMAT_OVERRIDES"),
        (ENV_MAX_IMAGE_BYTES, "0", "API_MAX_IMAGE_BYTES"),
        (ENV_RATE_LIMIT_WINDOW_SECONDS, "0", "RATE_LIMIT_WINDOW_SECONDS"),
        (ENV_RATE_LIMIT_TIERS, "gold:1", "gold"),
        (ENV_API_KEY_DEFAULT_TIER, "gold", "API_KEY_DEFAULT_TIER"),
        (ENV_API_KEY_DEFAULT_ROLE, "root", "API_KEY_DEFAULT_ROLE.*'admin'"),
        (ENV_API_KEYS, "not-a-hash:free", "API_KEYS"),
        (ENV_CACHE_TTL_SECONDS, "0", "CACHE_TTL_SECONDS"),
        (ENV_CACHE_ENABLED, "maybe", "CACHE_ENABLED"),
        (ENV_MAX_IMAGE_BYTES, "lots  # per environment", "API_MAX_IMAGE_BYTES"),
        (ENV_FORMAT_OVERRIDES, "tiny=fp16", "SERVING_FORMAT_OVERRIDES"),
        (ENV_RATE_LIMIT_TIERS, "free", "tier:limit"),
        (ENV_RATE_LIMIT_TIERS, "free:lots", "'free' must be positive"),
        (ENV_RATE_LIMIT_TIERS, "free:0", "'free' must be positive"),
        (ENV_API_KEYS, "entry-without-tier", "Invalid API key entry"),
        (ENV_API_KEYS, f"{'a' * 64}:gold", "Unknown API key tier 'gold'"),
        (ENV_API_KEYS, f"{'a' * 64}:free:root", "Unknown API key role 'root'"),
        (ENV_API_KEYS, f"{'a' * 64}:free:", "Unknown API key role ''"),
        (ENV_API_KEYS, f"{'a' * 64}:free:admin:x", "Invalid API key entry"),
    ],
)
def test_invalid_settings_raise_clear_error(
    clear_api_env: None,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str,
    match: str,
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=match):
        load_api_settings()


@pytest.mark.parametrize(
    ("entry", "role"),
    [
        ("free", ApiKeyRole.INFERENCE),
        ("free:inference", ApiKeyRole.INFERENCE),
        (" Free : ADMIN ", ApiKeyRole.ADMIN),
    ],
)
def test_hashed_key_role_defaults_to_inference(
    clear_api_env: None, monkeypatch: pytest.MonkeyPatch, entry: str, role: ApiKeyRole
) -> None:
    digest = hash_api_key("settings-key")
    monkeypatch.setenv(ENV_API_KEYS, f"{digest}:{entry}")
    assert load_api_settings().api_key_store == {digest: ApiKeyGrant("free", role)}


@pytest.mark.parametrize(
    ("value", "role"),
    [
        (None, ApiKeyRole.ADMIN),
        ("", ApiKeyRole.ADMIN),
        ("Inference", ApiKeyRole.INFERENCE),
    ],
)
def test_legacy_key_role_defaults_to_admin(
    clear_api_env: None,
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
    role: ApiKeyRole,
) -> None:
    monkeypatch.setenv(ENV_API_KEY, "legacy-secret")
    if value is not None:
        monkeypatch.setenv(ENV_API_KEY_DEFAULT_ROLE, value)
    [grant] = load_api_settings().api_key_store.values()
    assert grant == ApiKeyGrant("free", role)


def test_settings_errors_do_not_show_the_api_key(
    clear_api_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_API_KEY, "plaintext-secret")
    monkeypatch.setenv(ENV_FORMAT_OVERRIDES, "yolov8n")
    with pytest.raises(ValueError, match="SERVING_FORMAT_OVERRIDES") as error:
        load_api_settings()
    assert "plaintext-secret" not in str(error.value)
    assert "plaintext-secret" not in str(error.value.__cause__)


def test_blank_and_comment_only_values_use_defaults(
    clear_api_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``KEY=`` or ``KEY=  # note`` lines in ``.env`` keep the default."""
    for name in (
        ENV_MODELS_DIR,
        ENV_INTRA_OP_THREADS,
        ENV_REDIS_URL,
        ENV_RATE_LIMIT_WINDOW_SECONDS,
    ):
        monkeypatch.setenv(name, "  ")
    monkeypatch.setenv(ENV_MAX_IMAGE_BYTES, "# set per environment")
    monkeypatch.setenv(ENV_RATE_LIMIT_TIERS, "free:5,,pro:50")

    settings = load_api_settings()

    assert settings.serving.models_dir == Path("serving/models")
    assert settings.serving.intra_op_num_threads == 0
    assert settings.rate_limit.redis_url == "redis://localhost:6379/0"
    assert settings.rate_limit.window_seconds == 60
    assert settings.upload_limits.max_image_bytes == 5 * 1024 * 1024
    assert settings.rate_limit.tier_limits == {
        "free": 5,
        "pro": 50,
        "internal": 6000,
    }


@pytest.mark.parametrize(
    "field", ["serving_intra_op_num_threads", "rate_limit_window_seconds"]
)
def test_booleans_are_not_accepted_as_integers(clear_api_env: None, field: str) -> None:
    """``True`` is an ``int`` in Python; a test override must not read it as 1."""
    with pytest.raises(ValueError, match="integer"):
        ApiSettings(**{field: True})


def test_missing_api_keys_file_fails_at_load(
    clear_api_env: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(ENV_API_KEYS_FILE, str(tmp_path / "missing-keys.txt"))
    with pytest.raises((FileNotFoundError, ValueError), match="API_KEYS_FILE"):
        load_api_settings()


@pytest.fixture
def redis_password_file(
    clear_api_env: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Path:
    """Point ``REDIS_PASSWORD_FILE`` at a password that needs URL encoding."""
    path = tmp_path / "redis_password"
    path.write_text("s3cr:t/@p%w\n")
    monkeypatch.setenv(ENV_REDIS_PASSWORD_FILE, str(path))
    return path


_ENCODED_REDIS_PASSWORD = "s3cr%3At%2F%40p%25w"


def test_redis_password_file_sets_the_url_password(
    redis_password_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_REDIS_URL, "redis://redis:6379/0")
    settings = load_api_settings()

    expected = f"redis://:{_ENCODED_REDIS_PASSWORD}@redis:6379/0"
    assert settings.redis_url == expected
    assert settings.rate_limit.redis_url == expected
    assert settings.batch.broker_url == expected
    assert settings.batch.result_backend == expected
    assert settings.celery_broker_url == ""

    pool = create_redis_pool(settings.redis_url)
    assert pool.connection_kwargs["password"] == "s3cr:t/@p%w"
    assert pool.connection_kwargs["host"] == "redis"
    store = batch_store_from_settings(settings)
    assert store.client.connection_pool.connection_kwargs["password"] == ("s3cr:t/@p%w")


def test_redis_password_file_covers_explicit_celery_urls(
    redis_password_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_REDIS_URL, "rediss://app:old@[::1]:6380/0?db=1")
    monkeypatch.setenv("CELERY_BROKER_URL", "redis://a:6379/1;redis://b:6379/1")
    monkeypatch.setenv("CELERY_RESULT_BACKEND", "redis://results:6379/2")
    settings = load_api_settings()

    secret = _ENCODED_REDIS_PASSWORD
    assert settings.redis_url == f"rediss://app:{secret}@[::1]:6380/0?db=1"
    assert settings.batch.broker_url == (
        f"redis://:{secret}@a:6379/1;redis://:{secret}@b:6379/1"
    )
    assert settings.batch.result_backend == f"redis://:{secret}@results:6379/2"


def test_redis_password_file_leaves_other_backends_alone(
    redis_password_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CELERY_BROKER_URL", "memory://")
    monkeypatch.setenv("CELERY_RESULT_BACKEND", "cache+memory://")
    batch = load_api_settings().batch
    assert (batch.broker_url, batch.result_backend) == ("memory://", "cache+memory://")


def test_celery_uses_the_redis_password_with_explicit_urls(
    redis_password_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Celery's own reading of the environment doesn't drop the password."""
    from celery import Celery

    from api.worker import (
        _celery_settings,
        _configure_from_settings,
        configure_celery_app,
    )

    monkeypatch.setenv("CELERY_BROKER_URL", "redis://broker:6379/0")
    monkeypatch.setenv("CELERY_RESULT_BACKEND", "redis://results:6379/1")
    app = Celery("password-test", set_as_current=False)
    _celery_settings(app)
    app.on_configure.connect(_configure_from_settings, weak=False)

    # The first lookup has to load the settings.
    reader = app.connection_for_read()
    writer = app.connection_for_write()
    assert writer.password == reader.password == "s3cr:t/@p%w"
    assert writer.hostname == "broker"
    assert app.backend.connparams["password"] == "s3cr:t/@p%w"

    monkeypatch.delenv(ENV_REDIS_PASSWORD_FILE)
    configure_celery_app(app, load_api_settings())
    assert app.conf.broker_url == "redis://broker:6379/0"


def test_redis_password_stays_out_of_reprs(
    redis_password_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CELERY_BROKER_URL", "redis://broker:6379/0")
    monkeypatch.setenv("CELERY_RESULT_BACKEND", "redis://results:6379/1")
    settings = load_api_settings()

    for shown in (
        repr(settings),
        str(settings),
        repr(settings.rate_limit),
        repr(settings.batch),
    ):
        assert "s3cr" not in shown
        assert ":***@" in shown
    assert "redis://:***@localhost:6379/0" in repr(settings)


def test_blank_redis_password_file_keeps_the_url(
    clear_api_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_REDIS_URL, "redis://:pw@redis:6379/0")
    monkeypatch.setenv(ENV_REDIS_PASSWORD_FILE, " ")
    assert load_api_settings().redis_url == "redis://:pw@redis:6379/0"


def test_missing_redis_password_file_fails_at_load(
    clear_api_env: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_REDIS_PASSWORD_FILE, str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match=ENV_REDIS_PASSWORD_FILE):
        load_api_settings()


@pytest.mark.parametrize("content", ["", "\n", "one\ntwo\n"])
def test_unusable_redis_password_fails_at_load(
    redis_password_file: Path, content: str
) -> None:
    redis_password_file.write_text(content)
    with pytest.raises(ValueError, match=ENV_REDIS_PASSWORD_FILE):
        load_api_settings()


def test_redis_password_needs_a_redis_url(
    redis_password_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_REDIS_URL, "localhost:6379")
    with pytest.raises(ValueError, match=ENV_REDIS_URL) as error:
        load_api_settings()
    assert "s3cr" not in str(error.value)


def test_invalid_settings_fail_at_startup_not_first_request(
    clear_api_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api.main import app

    monkeypatch.setenv(ENV_RATE_LIMIT_WINDOW_SECONDS, "-5")
    with pytest.raises(
        Exception, match="RATE_LIMIT_WINDOW_SECONDS|Invalid API settings"
    ):
        with TestClient(app):
            pass


def test_startup_checks_the_schema_when_migrations_are_off(
    clear_api_env: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The API refuses an unmigrated catalog, and serves a current one."""
    from api.main import app
    from models.db.migrate import SchemaRevisionError, upgrade_head_url
    from models.db.session import reset_engine

    url = f"sqlite:///{tmp_path / 'catalog.db'}"
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "true")
    monkeypatch.setenv(ENV_DATABASE_URL, url)
    monkeypatch.setenv(ENV_MIGRATE_ON_STARTUP, "false")
    monkeypatch.setenv(ENV_MODELS_DIR, str(tmp_path / "empty-serving"))
    monkeypatch.setenv(ENV_API_KEY, "settings-key")
    reset_engine()
    try:
        with pytest.raises(SchemaRevisionError, match="python -m models.db migrate"):
            with TestClient(app):
                pass
        upgrade_head_url(url)
        with TestClient(app, headers={"X-API-Key": "settings-key"}) as client:
            assert client.get("/api/v1/catalog/datasets").status_code == 200
    finally:
        reset_engine()


def test_get_settings_dependency_override() -> None:
    app = FastAPI()

    @app.get("/max-bytes")
    def max_bytes(
        settings: Annotated[ApiSettings, Depends(get_settings)],
    ) -> dict[str, int]:
        return {"max_image_bytes": settings.upload_limits.max_image_bytes}

    custom = load_api_settings().model_copy(update={"api_max_image_bytes": 1234})
    app.dependency_overrides[get_settings] = lambda: custom
    with TestClient(app) as client:
        response = client.get("/max-bytes")
    assert response.status_code == 200
    assert response.json() == {"max_image_bytes": 1234}


def test_lifespan_stores_settings_on_app_state(
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from api.main import app
    from models.db.session import reset_engine

    monkeypatch.setenv(ENV_MODELS_DIR, str(tmp_path / "empty-serving"))
    reset_engine()
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        assert client.get("/health").status_code in {200, 503}
        stored = app.state.settings
        assert stored.serving.models_dir == tmp_path / "empty-serving"
        assert app.state.database_settings.enabled is True
        response = client.get("/api/v1/catalog/datasets")
        assert response.status_code == 200
    reset_engine()
    _ = catalog_db
