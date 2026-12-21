"""Load ONNX serving bundles into ONNX Runtime sessions at startup."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import onnxruntime as ort

from api.services.serving_settings import ServingSettings, load_serving_settings
from models.serving_metadata import (
    FORMAT_FILENAMES,
    METADATA_FORMATS,
    METADATA_NAME,
    METADATA_TASKS,
    ServingMetadataError,
    validate_metadata,
)

logger = logging.getLogger(__name__)

ModelTask = Literal["classification", "object_detection"]
ModelFormat = Literal["fp32", "int8"]


@dataclass
class BundleSession:
    """One ONNX Runtime session for a model version and format."""

    format: ModelFormat
    path: Path
    session: ort.InferenceSession
    input_name: str


@dataclass
class LoadedBundle:
    """In-memory serving bundle with sessions for each available format."""

    name: str
    version: str
    task: ModelTask
    model_id: str
    class_labels: list[str]
    metadata: dict[str, Any]
    bundle_dir: Path
    default_format: ModelFormat
    sessions: dict[ModelFormat, BundleSession] = field(default_factory=dict)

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


class ModelServiceError(RuntimeError):
    """Raised when serving bundles cannot be loaded or resolved."""


class ModelService:
    """Registry of ONNX bundles discovered under ``SERVING_MODELS_DIR``."""

    def __init__(self, settings: ServingSettings | None = None):
        """Create an empty registry.

        Args:
            settings: Optional pre-loaded settings. When omitted, values are
                read from the environment at :meth:`load_all` time.
        """
        self._settings = settings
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
            ModelServiceError: The models directory is missing, a bundle fails
                schema or ONNX load, or no bundles are found.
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
        for metadata_path in sorted(root.glob(f"*/*/{METADATA_NAME}")):
            bundle = _load_bundle(
                metadata_path.parent,
                settings=resolved,
            )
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
        self._bundles = loaded
        logger.info(
            "Loaded %s serving bundle(s) from %s",
            len(loaded),
            root,
        )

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
            task: Required task type (``classification`` or ``object_detection``).
            name: Optional bundle name.
            version: Optional registry version. Defaults to the newest version
                for ``name`` when omitted.
            model_id: Optional catalog ``model_id`` from ``metadata.json``.

        Returns:
            The matching loaded bundle.

        Raises:
            ModelServiceError: No match, or several matches when the request
                does not pin a unique model.
        """
        candidates = [bundle for bundle in self.bundles if bundle.task == task]
        model_id_v = (model_id or "").strip() or None
        name_v = (name or "").strip() or None
        version_v = (version or "").strip() or None

        if model_id_v:
            by_id = [bundle for bundle in candidates if bundle.model_id == model_id_v]
            if not by_id:
                raise ModelServiceError(
                    f"No loaded {task} bundle with model_id={model_id_v!r}"
                )
            if name_v:
                by_id = [bundle for bundle in by_id if bundle.name == name_v]
            if version_v:
                by_id = [bundle for bundle in by_id if bundle.version == version_v]
            if not by_id:
                raise ModelServiceError(
                    f"No loaded {task} bundle matching model_id={model_id_v!r} "
                    f"name={name_v!r} version={version_v!r}"
                )
            if len(by_id) > 1:
                raise ModelServiceError(
                    f"Multiple {task} bundles for model_id={model_id_v!r}; "
                    "pass name and version"
                )
            return by_id[0]

        if name_v:
            by_name = [bundle for bundle in candidates if bundle.name == name_v]
            if not by_name:
                available = sorted({bundle.name for bundle in candidates})
                raise ModelServiceError(
                    f"No loaded {task} bundle named {name_v!r}; available={available}"
                )
            if version_v:
                match = next(
                    (bundle for bundle in by_name if bundle.version == version_v),
                    None,
                )
                if match is None:
                    versions = sorted({bundle.version for bundle in by_name})
                    raise ModelServiceError(
                        f"No version {version_v!r} for {name_v!r}; available={versions}"
                    )
                return match
            return _newest_version(by_name)

        if version_v:
            raise ModelServiceError("version requires name or model_id")

        if not candidates:
            raise ModelServiceError(f"No loaded {task} serving bundles")
        names = sorted({bundle.name for bundle in candidates})
        if len(names) > 1:
            raise ModelServiceError(
                f"Multiple {task} bundles loaded ({names}); pass name or model_id"
            )
        return _newest_version(
            [bundle for bundle in candidates if bundle.name == names[0]]
        )


def _newest_version(bundles: list[LoadedBundle]) -> LoadedBundle:
    """Pick the newest version string (numeric when possible)."""

    def sort_key(bundle: LoadedBundle) -> tuple[int, str]:
        try:
            return (0, f"{int(bundle.version):020d}")
        except ValueError:
            return (1, bundle.version)

    return sorted(bundles, key=sort_key)[-1]


def _load_bundle(bundle_dir: Path, *, settings: ServingSettings) -> LoadedBundle:
    """Load metadata and ORT sessions for one bundle directory."""
    metadata_path = bundle_dir / METADATA_NAME
    try:
        payload = json.loads(metadata_path.read_text())
    except json.JSONDecodeError as exc:
        raise ModelServiceError(f"Invalid JSON in {metadata_path}: {exc}") from exc
    try:
        validate_metadata(payload)
    except ServingMetadataError as exc:
        raise ModelServiceError(f"{metadata_path}: {exc}") from exc

    name = str(payload.get("name") or bundle_dir.parent.name)
    version = str(payload.get("version") or bundle_dir.name)
    task = payload["task"]
    if task not in METADATA_TASKS:
        raise ModelServiceError(f"{metadata_path}: unsupported task {task!r}")

    default_format = _resolve_default_format(name, payload, settings)
    sessions: dict[ModelFormat, BundleSession] = {}
    for fmt, filename in FORMAT_FILENAMES.items():
        onnx_path = bundle_dir / filename
        if not onnx_path.is_file():
            continue
        sessions[fmt] = _create_session(  # type: ignore[index]
            onnx_path,
            fmt=fmt,  # type: ignore[arg-type]
            intra_op_num_threads=settings.intra_op_num_threads,
        )
    if not sessions:
        raise ModelServiceError(f"Bundle {bundle_dir} has no ONNX graphs")
    if default_format not in sessions:
        raise ModelServiceError(
            f"Bundle {name}/{version} default format {default_format!r} "
            f"is missing; available={sorted(sessions)}"
        )

    return LoadedBundle(
        name=name,
        version=version,
        task=task,  # type: ignore[arg-type]
        model_id=str(payload["model_id"]),
        class_labels=[str(item) for item in payload["class_labels"]],
        metadata=payload,
        bundle_dir=bundle_dir,
        default_format=default_format,
        sessions=sessions,
    )


def _resolve_default_format(
    name: str,
    payload: dict[str, Any],
    settings: ServingSettings,
) -> ModelFormat:
    """Pick the active default format, applying per-model env overrides."""
    override = settings.format_overrides.get(name)
    if override is not None:
        if override not in METADATA_FORMATS:
            raise ModelServiceError(
                f"Format override for {name!r} is unsupported: {override!r}"
            )
        return override  # type: ignore[return-value]
    raw = str(payload["default_format"])
    if raw not in METADATA_FORMATS:
        raise ModelServiceError(f"Unsupported default_format {raw!r} for {name}")
    return raw  # type: ignore[return-value]


def _create_session(
    onnx_path: Path,
    *,
    fmt: ModelFormat,
    intra_op_num_threads: int,
) -> BundleSession:
    """Create one CPU ORT session for an ONNX graph."""
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_op_num_threads > 0:
        so.intra_op_num_threads = int(intra_op_num_threads)
    try:
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:  # noqa: BLE001 — surface ORT load failures
        raise ModelServiceError(
            f"Failed to load ONNX graph {onnx_path}: {exc}"
        ) from exc
    inputs = session.get_inputs()
    if not inputs:
        raise ModelServiceError(f"ONNX graph {onnx_path} has no inputs")
    return BundleSession(
        format=fmt,
        path=onnx_path,
        session=session,
        input_name=inputs[0].name,
    )
