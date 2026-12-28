"""Load ONNX serving bundles into ONNX Runtime sessions at startup.

Two kinds of bundle live under ``SERVING_MODELS_DIR/<name>/<version>/``:

* classifier and detector bundles, described by ``metadata.json``
  (``make serving-bundle``);
* similarity bundles (G14): the F5 index directory, described by
  ``index.json``, with the embedder graphs next to it. See "Serving contract
  for G14" in ``docs/plans/part1_remediation.md``.

Both load into :class:`LoadedBundle` sessions, so version resolution, the
INT8 → FP32 fallback, circuit breakers and ``GET /models`` treat them alike.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import onnxruntime as ort
import psutil

from api.services.circuit_breaker import BreakerSettings, CircuitBreaker
from api.services.serving_settings import ServingSettings, load_serving_settings
from models.serving_metadata import (
    FORMAT_FILENAMES,
    METADATA_FORMATS,
    METADATA_NAME,
    ServingMetadataError,
    validate_metadata,
    validate_preprocessing,
)
from models.similarity.index import (
    INDEX_MANIFEST_NAME,
    SimilarityIndex,
    load_similarity_index,
)

logger = logging.getLogger(__name__)

# The F5 index holds FP32 embeddings, so its queries default to the FP32
# embedder; ``SERVING_FORMAT_OVERRIDES=<name>=int8`` switches to the INT8 graph
# (F5 reports that pairing as ``int8_query_fp32_index``).
SIMILARITY_DEFAULT_FORMAT: Literal["fp32"] = "fp32"

ModelTask = Literal["classification", "object_detection", "similarity"]
ModelFormat = Literal["fp32", "int8"]
LoadState = Literal["loaded", "partial"]


@dataclass
class BundleSession:
    """One ONNX Runtime session for a model version and format."""

    format: ModelFormat
    path: Path
    session: ort.InferenceSession
    input_name: str


@dataclass(frozen=True)
class CatalogEntry:
    """Catalog row for a bundle, resolved once at startup (G5).

    Attributes:
        id: Catalog ``model_id``.
        name: Catalog model name.
        alias: Catalog alias at the time the row was resolved.
    """

    id: uuid.UUID
    name: str
    alias: str | None


def fallback_chain(default_format: ModelFormat) -> list[ModelFormat]:
    """Return the formats to try in order: the default, then FP32 after INT8.

    Only INT8 falls back, to FP32. FP32 never falls back to INT8, because
    on the target CPU INT8 loses 4.3 points of top-1 on ResNet-50 and 22.1
    on EfficientNet-B0 (Part 1 B4), a silent accuracy drop rather than a
    degradation.

    Args:
        default_format: The bundle's active default format.

    Returns:
        Formats in the order a request tries them.
    """
    if default_format == "int8":
        return ["int8", "fp32"]
    return [default_format]


@dataclass
class LoadedBundle:
    """In-memory serving bundle with sessions for each available format.

    ``load_errors`` records formats whose ONNX graph failed to load (or, for
    the default format, is missing). ``breakers`` holds one circuit breaker
    per format, and ``catalog`` the catalog row resolved at startup (G5).
    """

    name: str
    version: str
    task: ModelTask
    model_id: str
    class_labels: list[str]
    metadata: dict[str, Any]
    bundle_dir: Path
    default_format: ModelFormat
    sessions: dict[ModelFormat, BundleSession] = field(default_factory=dict)
    load_errors: dict[ModelFormat, str] = field(default_factory=dict)
    breaker_settings: BreakerSettings = field(default_factory=BreakerSettings)
    breakers: dict[ModelFormat, CircuitBreaker] = field(default_factory=dict)
    catalog: CatalogEntry | None = None

    def fallback_chain(self) -> list[ModelFormat]:
        """Return the formats a request tries, in order (see :func:`fallback_chain`)."""
        return fallback_chain(self.default_format)

    def breaker_for(self, fmt: ModelFormat) -> CircuitBreaker:
        """Return the circuit breaker for ``fmt``, creating it on first use.

        Args:
            fmt: Model format.

        Returns:
            The breaker shared by every request to this version and format.
        """
        breaker = self.breakers.get(fmt)
        if breaker is None:
            breaker = self.breakers.setdefault(
                fmt, CircuitBreaker(self.breaker_settings)
            )
        return breaker

    @property
    def preprocessing(self) -> dict[str, Any]:
        """Return the mapping holding ``input_size``, ``resize`` and ``normalize``.

        For classifier and detector bundles that is ``metadata.json`` itself.
        """
        return self.metadata

    @property
    def input_size(self) -> int:
        """Return the square model input size from the preprocessing terms."""
        return int(self.preprocessing["input_size"])

    @property
    def declared_formats(self) -> list[str]:
        """Return the formats ``metadata.json`` lists, in a stable order.

        Bundles written before ``formats`` was recorded fall back to every
        format the API knows how to load.
        """
        raw = self.metadata.get("formats")
        if isinstance(raw, list):
            declared = {str(item) for item in raw if str(item) in METADATA_FORMATS}
            if declared:
                return sorted(declared)
        return sorted(FORMAT_FILENAMES)

    @property
    def load_state(self) -> LoadState:
        """Return ``loaded`` when every declared format has a session.

        ``partial`` means at least one declared format has no ONNX graph on
        disk, so only the remaining formats can serve.
        """
        missing = set(self.declared_formats) - set(self.sessions)
        return "partial" if missing else "loaded"

    def session_for(self, fmt: ModelFormat | None = None) -> BundleSession:
        """Return the session for ``fmt`` or the bundle's default format.

        Args:
            fmt: Optional format override. Defaults to ``default_format``.

        Returns:
            Loaded ORT session wrapper.

        Raises:
            KeyError: The requested format was not loaded.
        """
        key = fmt or self.default_format
        if key not in self.sessions:
            raise KeyError(
                f"Format {key!r} is not loaded for {self.name}/{self.version}; "
                f"available={sorted(self.sessions)}"
            )
        return self.sessions[key]


@dataclass
class SimilarityBundle(LoadedBundle):
    """A similarity bundle: the embedder sessions plus the F5 cosine index.

    ``metadata`` is the index manifest (``index.json``); the query image goes
    through its ``preprocessing`` block, and ``class_labels`` are its
    ``class_names`` (empty when the index has none).
    """

    index: SimilarityIndex = field(kw_only=True)

    @property
    def preprocessing(self) -> dict[str, Any]:
        """Return the index's ``preprocessing`` block."""
        return self.index.preprocessing

    @property
    def declared_formats(self) -> list[str]:
        """Return the embedder graphs ``index.json`` lists under ``embedder.graphs``."""
        graphs = self.index.embedder.get("graphs")
        if isinstance(graphs, dict):
            declared = {str(key) for key in graphs if str(key) in METADATA_FORMATS}
            if declared:
                return sorted(declared)
        return sorted(FORMAT_FILENAMES)


@dataclass(frozen=True)
class VersionSummary:
    """Registry view of one loaded model version.

    Attributes:
        version: Bundle version string.
        model_id: Catalog ``model_id`` from ``metadata.json``.
        formats: Formats declared in ``metadata.json``.
        loaded_formats: Formats with an ONNX Runtime session.
        default_format: Format served when a request names none.
        input_size: Square model input size in pixels.
        num_classes: Number of class labels.
        load_state: ``loaded`` or ``partial`` (a declared format is missing).
        validate_metrics: Validate metrics copied from ``metadata.json``.
        is_default: Whether this version serves requests without a version.
    """

    version: str
    model_id: str
    formats: list[str]
    loaded_formats: list[str]
    default_format: str
    input_size: int
    num_classes: int
    load_state: LoadState
    validate_metrics: dict[str, Any]
    is_default: bool


@dataclass(frozen=True)
class ModelSummary:
    """Registry view of one model name and its loaded versions.

    Attributes:
        name: Bundle name.
        task: ``classification``, ``object_detection`` or ``similarity``.
        default_version: Version served when a request names none.
        pinned_version: Version pinned in ``SERVING_VERSION_PINS``, if any.
        versions: Loaded versions, oldest first.
    """

    name: str
    task: ModelTask
    default_version: str
    pinned_version: str | None
    versions: list[VersionSummary]


class ModelServiceError(RuntimeError):
    """Raised when serving bundles cannot be loaded or resolved."""


class BundleNotFound(ModelServiceError):
    """Raised when no loaded bundle matches the request."""


class AmbiguousBundleRequest(ModelServiceError):
    """Raised when the request does not pin a unique loaded bundle."""


class BadBundleMetadata(ModelServiceError):
    """Raised when a bundle's metadata or ONNX graph cannot be loaded."""


class ModelService:
    """Registry of ONNX bundles discovered under ``SERVING_MODELS_DIR``."""

    def __init__(
        self,
        settings: ServingSettings | None = None,
        *,
        load_similarity: bool = True,
    ):
        """Create an empty registry.

        Args:
            settings: Optional pre-loaded settings. When omitted, values are
                read from the environment at :meth:`load_all` time.
            load_similarity: Whether :meth:`load_all` loads similarity
                indexes. The batch worker turns it off: it serves only
                classify and detect, and an index holds every catalog
                embedding in memory.
        """
        self._settings = settings
        self._load_similarity = load_similarity
        self._bundles: dict[tuple[str, str], LoadedBundle] = {}

    @property
    def settings(self) -> ServingSettings:
        """Return the settings used for the last successful ``load_all``."""
        if self._settings is None:
            self._settings = load_serving_settings()
        return self._settings

    @property
    def bundles(self) -> list[LoadedBundle]:
        """Return loaded bundles sorted by name then version."""
        return [
            self._bundles[key]
            for key in sorted(self._bundles, key=lambda item: (item[0], item[1]))
        ]

    def load_all(self, settings: ServingSettings | None = None) -> None:
        """Scan the models directory and load every complete bundle.

        Args:
            settings: Optional settings override for this load.

        Raises:
            BadBundleMetadata: A bundle fails schema or ONNX load.
            ModelServiceError: Duplicate bundle names for one version, or a
                version pin names a version that is not loaded.
        """
        resolved = settings or load_serving_settings()
        self._settings = resolved
        root = resolved.models_dir
        if not root.is_dir():
            logger.warning(
                "Serving models directory not found: %s "
                "(set SERVING_MODELS_DIR or build bundles with make serving-bundle)",
                root,
            )
            self._bundles = {}
            return

        loaded: dict[tuple[str, str], LoadedBundle] = {}
        for bundle_dir, load in _discover_bundles(
            root, similarity=self._load_similarity
        ):
            bundle = load(bundle_dir, settings=resolved)
            key = (bundle.name, bundle.version)
            if key in loaded:
                raise ModelServiceError(
                    f"Duplicate serving bundle for {bundle.name}/{bundle.version}"
                )
            loaded[key] = bundle

        if not loaded:
            logger.warning(
                "No serving bundles found under %s "
                "(build with make serving-bundle MODEL=<name>)",
                root,
            )
        _check_version_pins(resolved.version_pins, loaded)
        self._bundles = loaded
        logger.info(
            "Loaded %s serving bundle(s) from %s",
            len(loaded),
            root,
        )

    def versions_of(self, name: str) -> list[LoadedBundle]:
        """Return the loaded versions of ``name``, oldest first.

        Args:
            name: Bundle name.

        Returns:
            Loaded bundles for ``name``; empty when none are loaded.
        """
        return sorted(
            (bundle for bundle in self._bundles.values() if bundle.name == name),
            key=_version_sort_key,
        )

    def default_version(self, name: str) -> LoadedBundle:
        """Return the version of ``name`` that serves requests without a version.

        The version pinned in ``SERVING_VERSION_PINS`` wins; otherwise the
        newest loaded version does.

        Args:
            name: Bundle name.

        Returns:
            The default loaded bundle for ``name``.

        Raises:
            BundleNotFound: No version of ``name`` is loaded.
        """
        versions = self.versions_of(name)
        if not versions:
            available = sorted({bundle.name for bundle in self._bundles.values()})
            raise BundleNotFound(
                f"No loaded bundle named {name!r}; available={available}"
            )
        return self._default_among(name, versions)

    def _default_among(self, name: str, bundles: list[LoadedBundle]) -> LoadedBundle:
        """Return the pinned version of ``name`` in ``bundles``, else the newest."""
        ordered = sorted(bundles, key=_version_sort_key)
        pinned = self.settings.version_pins.get(name)
        if pinned is not None:
            for bundle in ordered:
                if bundle.version == pinned:
                    return bundle
        return ordered[-1]

    def list_models(self) -> list[ModelSummary]:
        """Summarise every loaded model and its versions for ``GET /models``.

        Returns:
            One summary per model name, sorted by name.
        """
        summaries: list[ModelSummary] = []
        names = sorted({bundle.name for bundle in self._bundles.values()})
        for name in names:
            versions = self.versions_of(name)
            default = self.default_version(name)
            summaries.append(
                ModelSummary(
                    name=name,
                    task=default.task,
                    default_version=default.version,
                    pinned_version=self.settings.version_pins.get(name),
                    versions=[
                        _summarise_version(bundle, is_default=bundle is default)
                        for bundle in versions
                    ],
                )
            )
        return summaries

    def get(
        self,
        *,
        task: ModelTask,
        name: str | None = None,
        version: str | None = None,
        model_id: str | None = None,
    ) -> LoadedBundle:
        """Resolve one loaded bundle for an inference request.

        Args:
            task: Required task type (``classification``, ``object_detection``
                or ``similarity``).
            name: Optional bundle name.
            version: Optional registry version. Defaults to the version
                pinned in ``SERVING_VERSION_PINS`` for ``name``, else the
                newest loaded version.
            model_id: Optional catalog ``model_id`` from ``metadata.json``.

        Returns:
            The matching loaded bundle.

        Raises:
            BundleNotFound: No loaded bundle matches the request.
            AmbiguousBundleRequest: Several matches, or the request does not
                pin a unique model.
        """
        candidates = [bundle for bundle in self.bundles if bundle.task == task]
        model_id_v = (model_id or "").strip() or None
        name_v = (name or "").strip() or None
        version_v = (version or "").strip() or None

        if model_id_v:
            by_id = [bundle for bundle in candidates if bundle.model_id == model_id_v]
            if not by_id:
                available = sorted({bundle.name for bundle in candidates})
                raise BundleNotFound(
                    f"No loaded {task} bundle with model_id={model_id_v!r}; "
                    f"available={available}"
                )
            matches = by_id
            if name_v:
                matches = [bundle for bundle in matches if bundle.name == name_v]
            if version_v:
                matches = [bundle for bundle in matches if bundle.version == version_v]
            if not matches:
                available = sorted(
                    f"{bundle.name}/{bundle.version}" for bundle in by_id
                )
                raise BundleNotFound(
                    f"No loaded {task} bundle matching model_id={model_id_v!r} "
                    f"name={name_v!r} version={version_v!r}; available={available}"
                )
            if len(matches) > 1:
                raise AmbiguousBundleRequest(
                    f"Multiple {task} bundles for model_id={model_id_v!r}; "
                    "pass name and version"
                )
            return matches[0]

        if name_v:
            by_name = [bundle for bundle in candidates if bundle.name == name_v]
            if not by_name:
                available = sorted({bundle.name for bundle in candidates})
                raise BundleNotFound(
                    f"No loaded {task} bundle named {name_v!r}; available={available}"
                )
            return self._pick_version(name_v, by_name, version_v)

        if not candidates:
            raise BundleNotFound(f"No loaded {task} serving bundles")
        names = sorted({bundle.name for bundle in candidates})
        if len(names) > 1:
            if task == "similarity":
                # /similar takes only ``model`` (no model_id or legacy name).
                hint = "model"
            elif version_v:
                hint = "name with version"
            else:
                hint = "name or model_id"
            raise AmbiguousBundleRequest(
                f"Multiple {task} bundles loaded ({names}); pass {hint}"
            )
        only = names[0]
        return self._pick_version(
            only,
            [bundle for bundle in candidates if bundle.name == only],
            version_v,
        )

    def _pick_version(
        self,
        name: str,
        bundles: list[LoadedBundle],
        version: str | None,
    ) -> LoadedBundle:
        """Return ``version`` of ``name``, or its default when ``version`` is unset.

        Raises:
            BundleNotFound: ``version`` is not loaded; the message lists the
                loaded versions.
        """
        if version is None:
            return self._default_among(name, bundles)
        match = next((bundle for bundle in bundles if bundle.version == version), None)
        if match is None:
            versions = [
                bundle.version for bundle in sorted(bundles, key=_version_sort_key)
            ]
            raise BundleNotFound(
                f"No version {version!r} for {name!r}; available={versions}"
            )
        return match


def _version_sort_key(bundle: LoadedBundle) -> tuple[int, int, str]:
    """Order versions oldest first: numeric versions by value, then others.

    ``make serving-bundle`` writes catalog version numbers, so numeric
    versions compare as integers (``10`` is newer than ``9``). Non-numeric
    versions sort after numeric ones, by string.
    """
    try:
        return (0, int(bundle.version), "")
    except ValueError:
        return (1, 0, bundle.version)


def _summarise_version(bundle: LoadedBundle, *, is_default: bool) -> VersionSummary:
    """Build the ``GET /models`` view of one loaded bundle."""
    metrics = bundle.metadata.get("validate_metrics")
    return VersionSummary(
        version=bundle.version,
        model_id=bundle.model_id,
        formats=bundle.declared_formats,
        loaded_formats=sorted(bundle.sessions),
        default_format=bundle.default_format,
        input_size=bundle.input_size,
        num_classes=len(bundle.class_labels),
        load_state=bundle.load_state,
        validate_metrics=dict(metrics) if isinstance(metrics, dict) else {},
        is_default=is_default,
    )


def _check_version_pins(
    pins: dict[str, str],
    loaded: dict[tuple[str, str], LoadedBundle],
) -> None:
    """Fail startup when a pin names a version that is not loaded.

    A pin for a model with no loaded bundle at all only logs a warning, so
    a shared config can pin models that this instance does not serve.

    Raises:
        ModelServiceError: A pinned model is loaded but not at that version.
    """
    for name, version in sorted(pins.items()):
        versions = sorted(
            (
                bundle
                for (bundle_name, _), bundle in loaded.items()
                if bundle_name == name
            ),
            key=_version_sort_key,
        )
        if not versions:
            logger.warning(
                "SERVING_VERSION_PINS pins %s=%s but no %s bundle is loaded",
                name,
                version,
                name,
            )
            continue
        if all(bundle.version != version for bundle in versions):
            available = [bundle.version for bundle in versions]
            raise ModelServiceError(
                f"SERVING_VERSION_PINS pins {name}={version}, but that version is "
                f"not loaded; available={available}"
            )


def _as_model_task(value: object) -> ModelTask:
    """Narrow a validated metadata task string to :data:`ModelTask`."""
    if value == "classification":
        return "classification"
    if value == "object_detection":
        return "object_detection"
    raise BadBundleMetadata(f"unsupported task {value!r}")


BundleLoader = Callable[..., LoadedBundle]


def _discover_bundles(
    root: Path, *, similarity: bool = True
) -> list[tuple[Path, BundleLoader]]:
    """Return every ``<name>/<version>`` bundle directory and its loader.

    ``metadata.json`` marks a classifier or detector bundle, ``index.json`` a
    similarity bundle (G14).

    Args:
        root: Serving models directory.
        similarity: Whether to include similarity bundles.
    """
    found: list[tuple[Path, BundleLoader]] = [
        (path.parent, _load_bundle) for path in root.glob(f"*/*/{METADATA_NAME}")
    ]
    if similarity:
        found += [
            (path.parent, _load_similarity_bundle)
            for path in root.glob(f"*/*/{INDEX_MANIFEST_NAME}")
        ]
    return sorted(found, key=lambda item: item[0])


def _as_model_format(value: object) -> ModelFormat:
    """Narrow a format string to :data:`ModelFormat` after membership checks."""
    if value == "fp32":
        return "fp32"
    if value == "int8":
        return "int8"
    raise BadBundleMetadata(f"unsupported format {value!r}")


def _load_bundle(bundle_dir: Path, *, settings: ServingSettings) -> LoadedBundle:
    """Load metadata and ORT sessions for one bundle directory."""
    metadata_path = bundle_dir / METADATA_NAME
    try:
        payload = json.loads(metadata_path.read_text())
    except json.JSONDecodeError as exc:
        raise BadBundleMetadata(f"Invalid JSON in {metadata_path}: {exc}") from exc
    try:
        validate_metadata(payload)
    except ServingMetadataError as exc:
        raise BadBundleMetadata(f"{metadata_path}: {exc}") from exc

    name = str(payload.get("name") or bundle_dir.parent.name)
    version = str(payload.get("version") or bundle_dir.name)
    # validate_metadata already rejects unsupported tasks.
    task = _as_model_task(payload["task"])

    default_format = _resolve_default_format(
        name, str(payload["default_format"]), settings
    )
    sessions, load_errors = _load_sessions(
        bundle_dir,
        name=name,
        version=version,
        default_format=default_format,
        settings=settings,
    )

    return LoadedBundle(
        name=name,
        version=version,
        task=task,
        model_id=str(payload["model_id"]),
        class_labels=[str(item) for item in payload["class_labels"]],
        metadata=payload,
        bundle_dir=bundle_dir,
        default_format=default_format,
        sessions=sessions,
        load_errors=load_errors,
        breaker_settings=settings.breaker,
    )


def _load_similarity_bundle(
    bundle_dir: Path, *, settings: ServingSettings
) -> SimilarityBundle:
    """Load an F5 similarity index directory and its embedder sessions (G14).

    The index loads through :func:`models.similarity.index.load_similarity_index`
    (NumPy and scikit-learn only). Name and version come from the directory,
    as for bundles whose ``metadata.json`` omits them.
    """
    try:
        index = load_similarity_index(bundle_dir)
    except (OSError, ValueError) as exc:
        raise BadBundleMetadata(
            f"Invalid similarity index {bundle_dir}: {exc}"
        ) from exc
    try:
        validate_preprocessing(
            index.preprocessing, source=f"{INDEX_MANIFEST_NAME} preprocessing"
        )
    except ServingMetadataError as exc:
        raise BadBundleMetadata(f"{bundle_dir}: {exc}") from exc

    name = bundle_dir.parent.name
    version = bundle_dir.name
    default_format = _resolve_default_format(name, SIMILARITY_DEFAULT_FORMAT, settings)
    sessions, load_errors = _load_sessions(
        bundle_dir,
        name=name,
        version=version,
        default_format=default_format,
        settings=settings,
    )
    for session_wrap in sessions.values():
        _check_embedding_width(session_wrap, index.embedding_dim)
    return SimilarityBundle(
        name=name,
        version=version,
        task="similarity",
        model_id=str(index.embedder.get("model_id") or ""),
        class_labels=[str(item) for item in index.class_names or []],
        metadata=index.manifest(),
        bundle_dir=bundle_dir,
        default_format=default_format,
        sessions=sessions,
        load_errors=load_errors,
        breaker_settings=settings.breaker,
        index=index,
    )


def _check_embedding_width(session_wrap: BundleSession, embedding_dim: int) -> None:
    """Fail when an embedder graph's static output width differs from the index.

    Raises:
        BadBundleMetadata: The graph's last output dimension is a fixed size
            other than ``embedding_dim``. Dynamic widths are checked per query.
    """
    outputs = session_wrap.session.get_outputs()
    width = outputs[0].shape[-1] if outputs and outputs[0].shape else None
    if isinstance(width, int) and width != embedding_dim:
        raise BadBundleMetadata(
            f"Embedder graph {session_wrap.path} outputs {width} values per image, "
            f"but the similarity index holds {embedding_dim}-d embeddings"
        )


def _load_sessions(
    bundle_dir: Path,
    *,
    name: str,
    version: str,
    default_format: ModelFormat,
    settings: ServingSettings,
) -> tuple[dict[ModelFormat, BundleSession], dict[ModelFormat, str]]:
    """Create an ORT session for each ONNX graph in ``bundle_dir``.

    Returns:
        ``(sessions, load_errors)``. A graph that fails to load disables only
        its format (G5); a missing default format is recorded as an error.

    Raises:
        BadBundleMetadata: No graph loads, or neither the default format nor
            its fallback can serve.
    """
    sessions: dict[ModelFormat, BundleSession] = {}
    load_errors: dict[ModelFormat, str] = {}
    for fmt_name, filename in FORMAT_FILENAMES.items():
        onnx_path = bundle_dir / filename
        fmt = _as_model_format(fmt_name)
        if not onnx_path.is_file():
            if fmt == default_format:
                load_errors[fmt] = f"{filename} not found"
            continue
        try:
            sessions[fmt] = _create_session(
                onnx_path,
                fmt=fmt,
                intra_op_num_threads=settings.intra_op_num_threads,
            )
        except BadBundleMetadata as exc:
            # G5: a broken graph disables only its format; the fallback
            # chain decides below whether the bundle can still serve.
            load_errors[fmt] = str(exc)
            logger.warning("Serving bundle %s/%s: %s", name, version, exc)
    if not sessions:
        raise BadBundleMetadata(
            f"Bundle {bundle_dir} has no loadable ONNX graphs; errors={load_errors}"
        )
    chain = fallback_chain(default_format)
    if not any(fmt in sessions for fmt in chain):
        raise BadBundleMetadata(
            f"Bundle {name}/{version} default format {default_format!r} "
            f"is missing and has no fallback; available={sorted(sessions)}"
        )
    if default_format not in sessions:
        logger.warning(
            "Serving bundle %s/%s cannot load its default format %s; "
            "serving the fallback format, marked degraded",
            name,
            version,
            default_format,
        )
    return sessions, load_errors


def _resolve_default_format(
    name: str,
    declared: str,
    settings: ServingSettings,
) -> ModelFormat:
    """Pick the active default format, applying per-model env overrides.

    Args:
        name: Bundle name, the key of ``SERVING_FORMAT_OVERRIDES``.
        declared: The bundle's own default format.
        settings: Serving settings holding the overrides.
    """
    override = settings.format_overrides.get(name)
    if override is not None:
        if override not in METADATA_FORMATS:
            raise BadBundleMetadata(
                f"Format override for {name!r} is unsupported: {override!r}"
            )
        return _as_model_format(override)
    if declared not in METADATA_FORMATS:
        raise BadBundleMetadata(f"Unsupported default_format {declared!r} for {name}")
    return _as_model_format(declared)


def _create_session(
    onnx_path: Path,
    *,
    fmt: ModelFormat,
    intra_op_num_threads: int,
) -> BundleSession:
    """Create one CPU ORT session for an ONNX graph.

    ``0`` threads means one per physical core, set explicitly. ORT's own
    default uses as many, but pins its workers to cores, and the calling
    thread can then share a core with one: some processes ran 1.7x slower.
    """
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # psutil returns None where it can't tell; 0 keeps ORT's own default.
    so.intra_op_num_threads = (
        intra_op_num_threads or psutil.cpu_count(logical=False) or 0
    )
    try:
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:  # noqa: BLE001 — surface ORT load failures
        raise BadBundleMetadata(
            f"Failed to load ONNX graph {onnx_path}: {exc}"
        ) from exc
    inputs = session.get_inputs()
    if not inputs:
        raise BadBundleMetadata(f"ONNX graph {onnx_path} has no inputs")
    return BundleSession(
        format=fmt,
        path=onnx_path,
        session=session,
        input_name=inputs[0].name,
    )
