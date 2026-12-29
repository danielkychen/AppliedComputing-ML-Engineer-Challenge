"""ONNX inference unit tests: parity, NMS, format overrides, torch-free import."""

from __future__ import annotations

import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from packaging.markers import Marker, default_environment
from PIL import Image

from api.exceptions import APIError
from api.services.inference_service import (
    LetterboxInfo,
    decode_yolo_nms,
    preprocess_image,
    run_classify,
)
from api.services.model_service import LoadedBundle, ModelService
from api.services.serving_settings import ServingSettings, load_serving_settings
from tests.api.bundle_fixtures import (
    TinyClassifier,
    export_onnx,
    fixed_rgb_image,
    write_bundle,
)


def test_load_serving_settings_format_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SERVING_MODELS_DIR", "/tmp/serving-models")
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "2")
    monkeypatch.setenv("SERVING_FORMAT_OVERRIDES", "yolov8n=int8,resnet50=fp32")
    settings = load_serving_settings()
    assert settings.models_dir == Path("/tmp/serving-models")
    assert settings.intra_op_num_threads == 2
    assert settings.format_overrides == {"yolov8n": "int8", "resnet50": "fp32"}


def test_format_override_selects_int8_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_bundle(
        tmp_path / "models",
        name="tiny_yolo",
        version="1",
        task="object_detection",
        class_labels=["cone", "sign"],
        image_size=32,
        default_format="fp32",
    )
    monkeypatch.setenv("SERVING_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("SERVING_FORMAT_OVERRIDES", "tiny_yolo=int8")
    service = ModelService()
    service.load_all()
    bundle = service.get(task="object_detection", name="tiny_yolo")
    assert bundle.default_format == "int8"
    assert bundle.session_for().format == "int8"
    assert bundle.session_for().path.name == "model_int8.onnx"


def test_classifier_onnx_matches_pytorch_top1(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = TinyClassifier(outputs=2).eval()
    bundle_dir = write_bundle(
        tmp_path / "models",
        name="tiny_classifier",
        version="1",
        task="classification",
        class_labels=["cat", "dog"],
        image_size=32,
        fp32_model=model,
        int8_model=TinyClassifier(outputs=2),
    )
    # Re-export the same weights so ONNX matches the in-memory module.
    export_onnx(model, bundle_dir / "model_fp32.onnx", image_size=32)

    settings = ServingSettings(
        models_dir=tmp_path / "models",
        intra_op_num_threads=1,
        format_overrides={},
    )
    service = ModelService(settings)
    service.load_all(settings)
    bundle = service.get(task="classification", name="tiny_classifier")

    image = fixed_rgb_image(size=(40, 40), seed=7)
    prepared = preprocess_image(bundle, image)
    with torch.inference_mode():
        logits = model(torch.from_numpy(prepared.tensor))
        probs = F.softmax(logits.float(), dim=-1)[0]
        pytorch_top1 = int(torch.argmax(probs).item())

    prediction, confidence, _latency = run_classify(bundle, image, top_k=2)
    assert prediction["label"] == pytorch_top1
    assert confidence == pytest.approx(float(probs[pytorch_top1]), rel=1e-4, abs=1e-5)


def test_yolo_nms_returns_expected_boxes() -> None:
    # Two overlapping class-0 boxes and one distant class-1 box.
    # Channels: cx, cy, w, h, score0, score1 — shape (1, 6, 3).
    prediction = np.zeros((1, 6, 3), dtype=np.float32)
    prediction[0, :, 0] = [10.0, 10.0, 8.0, 8.0, 0.9, 0.1]
    prediction[0, :, 1] = [11.0, 10.0, 8.0, 8.0, 0.8, 0.05]
    prediction[0, :, 2] = [40.0, 40.0, 6.0, 6.0, 0.1, 0.95]
    letterbox = LetterboxInfo(
        scale=1.0,
        pad_x=0,
        pad_y=0,
        orig_width=64,
        orig_height=64,
        input_width=64,
        input_height=64,
    )
    detections = decode_yolo_nms(
        prediction,
        conf_thres=0.25,
        iou_thres=0.5,
        class_labels=["cone", "sign"],
        letterbox=letterbox,
    )
    # Overlapping class-0 boxes collapse to the higher-scoring one; class-1 kept.
    assert len(detections) == 2
    by_label = {det["label"]: det for det in detections}
    assert set(by_label) == {0, 1}
    assert by_label[0]["label_name"] == "cone"
    assert by_label[0]["confidence"] == pytest.approx(0.9)
    assert by_label[1]["label_name"] == "sign"
    assert by_label[1]["confidence"] == pytest.approx(0.95)


def _three_boxes(num_classes: int = 2) -> np.ndarray:
    """Return a ``(1, 4+nc, 3)`` YOLO output with two strong boxes."""
    prediction = np.zeros((1, 4 + num_classes, 3), dtype=np.float32)
    prediction[0, :6, 0] = [10.0, 10.0, 8.0, 8.0, 0.9, 0.1]
    prediction[0, :6, 1] = [40.0, 40.0, 6.0, 6.0, 0.1, 0.95]
    prediction[0, :6, 2] = [20.0, 20.0, 4.0, 4.0, 0.05, 0.05]
    return prediction


def test_yolo_decode_accepts_boxes_first_layout() -> None:
    channels_first = _three_boxes()
    boxes_first = np.transpose(channels_first, (0, 2, 1))
    kwargs = {"conf_thres": 0.25, "iou_thres": 0.5, "class_labels": ["cone", "sign"]}
    assert decode_yolo_nms(boxes_first, **kwargs) == decode_yolo_nms(
        channels_first, **kwargs
    )


def test_yolo_decode_with_too_few_labels_uses_the_longer_axis_for_boxes() -> None:
    """Metadata with fewer labels than the graph has classes still decodes."""
    prediction = np.zeros((1, 6, 8), dtype=np.float32)
    prediction[0, :, 0] = [10.0, 10.0, 8.0, 8.0, 0.1, 0.9]
    detections = decode_yolo_nms(
        prediction, conf_thres=0.5, iou_thres=0.5, class_labels=["cone"]
    )
    assert [(d["label"], d["label_name"]) for d in detections] == [(1, None)]


@pytest.mark.parametrize(
    ("prediction", "conf"),
    [(np.zeros((1, 6, 0), dtype=np.float32), 0.25), (_three_boxes(), 0.99)],
    ids=["no-boxes", "all-below-threshold"],
)
def test_yolo_decode_returns_no_detections(prediction: np.ndarray, conf: float) -> None:
    assert (
        decode_yolo_nms(
            prediction, conf_thres=conf, iou_thres=0.5, class_labels=["cone", "sign"]
        )
        == []
    )


@pytest.mark.parametrize(
    ("shape", "match"),
    [((1, 1, 6, 3), "Unexpected YOLO output shape"), ((1, 4, 8), "too few channels")],
)
def test_malformed_yolo_output_is_an_internal_error(
    shape: tuple[int, ...], match: str
) -> None:
    with pytest.raises(APIError, match=match) as excinfo:
        decode_yolo_nms(
            np.zeros(shape, dtype=np.float32),
            conf_thres=0.25,
            iou_thres=0.5,
            class_labels=["cone", "sign"],
        )
    assert (excinfo.value.status_code, excinfo.value.code) == (500, "internal_error")


@pytest.fixture(scope="module")
def classifier_bundle(tmp_path_factory: pytest.TempPathFactory) -> LoadedBundle:
    """One tiny three-class classifier, loaded once for the stubbed-ORT tests."""
    models_dir = tmp_path_factory.mktemp("models")
    write_bundle(
        models_dir,
        name="tiny_classifier",
        version="1",
        task="classification",
        class_labels=["cat", "dog", "bird"],
        image_size=32,
    )
    settings = ServingSettings(
        models_dir=models_dir, intra_op_num_threads=1, format_overrides={}
    )
    service = ModelService(settings)
    service.load_all(settings)
    return service.get(task="classification")


def _classify_with_logits(
    monkeypatch: pytest.MonkeyPatch,
    bundle: LoadedBundle,
    logits: list,
    *,
    top_k: int = 5,
) -> dict:
    """Run ``run_classify`` with ONNX Runtime replaced by fixed ``logits``."""
    ort_session = mock.Mock(spec=["run"])
    ort_session.run.return_value = [np.asarray(logits, dtype=np.float32)]
    monkeypatch.setattr(bundle.sessions["fp32"], "session", ort_session)
    prediction, _confidence, _latency = run_classify(
        bundle, fixed_rgb_image(), top_k=top_k
    )
    return prediction


def test_classify_flattens_extra_output_axes(
    monkeypatch: pytest.MonkeyPatch, classifier_bundle: LoadedBundle
) -> None:
    prediction = _classify_with_logits(
        monkeypatch, classifier_bundle, [[[0.1, 3.0, 0.2]]]
    )
    assert (prediction["label"], prediction["label_name"]) == (1, "dog")
    assert prediction["num_classes"] == 3


def test_classify_non_finite_logits_give_uniform_confidence(
    monkeypatch: pytest.MonkeyPatch, classifier_bundle: LoadedBundle
) -> None:
    """A NaN from the graph must not reach the client as a NaN confidence."""
    prediction = _classify_with_logits(
        monkeypatch, classifier_bundle, [[np.nan, 1.0, 2.0]]
    )
    assert [item["confidence"] for item in prediction["top_k"]] == pytest.approx(
        [1 / 3] * 3
    )


@pytest.mark.parametrize(("top_k", "expected"), [(10, 3), (0, 1)])
def test_classify_top_k_is_clamped_to_the_class_count(
    monkeypatch: pytest.MonkeyPatch,
    classifier_bundle: LoadedBundle,
    top_k: int,
    expected: int,
) -> None:
    prediction = _classify_with_logits(
        monkeypatch, classifier_bundle, [[0.1, 0.2, 0.3]], top_k=top_k
    )
    assert len(prediction["top_k"]) == expected


def test_classify_class_without_a_label_has_no_name(
    monkeypatch: pytest.MonkeyPatch, classifier_bundle: LoadedBundle
) -> None:
    prediction = _classify_with_logits(
        monkeypatch, classifier_bundle, [[0.1, 0.2, 0.3, 5.0]]
    )
    assert (prediction["label"], prediction["label_name"]) == (3, None)
    assert prediction["num_classes"] == 4


REPO_ROOT = Path(__file__).resolve().parents[2]
ML_API_DOCKERFILE = REPO_ROOT / "docker" / "ml-api" / "Dockerfile"
WORKER_DOCKERFILE = REPO_ROOT / "docker" / "worker" / "Dockerfile"
SERVE_GROUP = "serve"


def _canonical(name: str) -> str:
    """Normalise a distribution name as PEP 503 does."""
    return re.sub(r"[-_.]+", "-", name).lower()


def serve_group_distributions() -> frozenset[str]:
    """Return every distribution the image installs for the ``serve`` group.

    Walks ``uv.lock`` from the root project's ``serve`` group through each
    package's dependencies and requested extras, keeping only those whose
    markers hold on this interpreter, the same set that
    ``uv sync --frozen --only-group serve`` installs in the image.
    """
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    by_name: dict[str, list[dict]] = {}
    for package in lock["package"]:
        by_name.setdefault(_canonical(package["name"]), []).append(package)

    root_name = _canonical(project["project"]["name"])
    (root,) = by_name[root_name]
    environment = {**default_environment(), "extra": ""}

    seen: set[tuple[str, str]] = set()
    names: set[str] = set()
    stack: list[dict] = list(root["dev-dependencies"][SERVE_GROUP])
    while stack:
        dep = stack.pop()
        marker = dep.get("marker")
        if marker and not Marker(marker).evaluate(environment):
            continue
        name = _canonical(dep["name"])
        candidates = by_name[name]
        if "version" in dep:
            candidates = [p for p in candidates if p["version"] == dep["version"]]
        for extra in ("", *dep.get("extra", [])):
            if (name, extra) in seen:
                continue
            seen.add((name, extra))
            names.add(name)
            for package in candidates:
                if extra:
                    stack.extend(package.get("optional-dependencies", {})[extra])
                else:
                    stack.extend(package.get("dependencies", []))
    return frozenset(names)


def serve_group_import_names() -> frozenset[str]:
    """Return the top-level import names of the ``serve`` group's packages.

    Maps each distribution from :func:`serve_group_distributions` to the
    modules it installs in this environment (``Pillow`` gives ``PIL``,
    ``opencv-python-headless`` gives ``cv2`` and so on).
    """
    wanted = serve_group_distributions()
    imports: set[str] = set()
    for module, dists in importlib.metadata.packages_distributions().items():
        if any(_canonical(dist) in wanted for dist in dists):
            imports.add(module)
    return frozenset(imports)


def dockerfile_instructions(path: Path) -> list[tuple[str, str]]:
    """Return ``(INSTRUCTION, arguments)`` pairs of a Dockerfile.

    Comments and blank lines are dropped and backslash continuations joined,
    so a multi-line ``RUN`` or ``HEALTHCHECK`` comes back as one entry.
    """
    instructions: list[tuple[str, str]] = []
    pending = ""
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            pending += line[:-1] + " "
            continue
        keyword, _, args = (pending + line).partition(" ")
        instructions.append((keyword.upper(), " ".join(args.split())))
        pending = ""
    return instructions


def dockerfile_base_images(path: Path) -> list[str]:
    """Return each stage's ``FROM`` image with global ``ARG`` defaults expanded."""
    defaults: dict[str, str] = {}
    bases: list[str] = []
    for keyword, args in dockerfile_instructions(path):
        if keyword == "ARG" and not bases:
            name, _, value = args.partition("=")
            defaults[name] = value
        elif keyword == "FROM":
            image = args.split()[0]
            bases.append(re.sub(r"\$\{(\w+)\}", lambda m: defaults[m[1]], image))
    return bases


def dockerfile_installs(path: Path) -> list[str]:
    """Return the ``RUN`` arguments of a Dockerfile that install packages."""
    return [
        args
        for keyword, args in dockerfile_instructions(path)
        if keyword == "RUN" and re.search(r"\buv sync\b|\bpip install\b", args)
    ]


def dockerfile_app_copies(path: Path) -> list[str]:
    """Return the repo paths a Dockerfile copies into ``/app``."""
    copies = []
    for keyword, args in dockerfile_instructions(path):
        match = re.fullmatch(r"(\S+) /app/\S*", args)
        if keyword == "COPY" and match:
            copies.append(match.group(1).rstrip("/"))
    return copies


def ml_api_image_copies() -> list[str]:
    """Return the repo paths the ml-api Dockerfile copies into ``/app``."""
    return dockerfile_app_copies(ML_API_DOCKERFILE)


# Packages ``api.main`` may import: the locked ``serve`` group that the image
# installs with ``uv sync --frozen --only-group serve``. A package the API
# imports but the group lacks fails :func:`test_api_main_imports_without_torch`.
IMAGE_ALLOWED_IMPORTS = serve_group_import_names()


_API_MAIN_CHECKS = """
module = importlib.import_module("api.main")
assert hasattr(module, "app")
assert "torch" not in sys.modules
# The batch worker loads its config and the Redis transport.
worker = importlib.import_module("api.worker")
assert worker.celery_app.conf.broker_url.startswith("redis://")
importlib.import_module("kombu.transport.redis")
"""


def _run_in_image_copy(
    tmp_path: Path,
    *,
    checks: str,
    allowed_imports: frozenset[str] = IMAGE_ALLOWED_IMPORTS,
) -> subprocess.CompletedProcess[str]:
    """Run ``checks`` as if from the API image copy set, then print ``import-ok``.

    Blocks every non-stdlib, non-first-party top-level import that is not in
    ``allowed_imports`` so a missing Dockerfile package fails the check.
    """
    import textwrap

    repo = REPO_ROOT
    image_root = tmp_path / "image"
    # The same files the ml-api Dockerfile copies into /app.
    for src_rel in ml_api_image_copies():
        src = repo / src_rel
        dest = image_root / src_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dest)

    script = textwrap.dedent(
        f"""
        import importlib
        import importlib.abc
        import os
        import sys
        from pathlib import Path

        image_root = Path({str(image_root)!r})
        repo = Path({str(repo)!r})
        allowed = {set(allowed_imports)!r}
        first_party = {{"api", "models"}}
        stdlib = sys.stdlib_module_names
        os.environ["DATABASE_ENABLED"] = "false"
        os.environ["DATABASE_LOAD_DOTENV"] = "false"
        os.environ["SERVING_MODELS_DIR"] = {str(tmp_path / "empty-serving")!r}

        filtered = []
        for entry in sys.path:
            if entry in {{"", "."}}:
                continue
            try:
                if Path(entry).resolve() == repo.resolve():
                    continue
            except OSError:
                pass
            filtered.append(entry)
        sys.path[:] = [str(image_root), *filtered]

        class BlockNonImage(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                top = fullname.split(".", 1)[0]
                if top in stdlib or top in first_party or top.startswith("_"):
                    return None
                if top in allowed:
                    return None
                # ModuleNotFoundError so optional probes (ujson/orjson/…) still
                # catch the miss; ImportError would break those try/excepts.
                raise ModuleNotFoundError(f"{{fullname}} not in API image allowlist")

        sys.meta_path.insert(0, BlockNonImage())
        """
    )
    script += textwrap.dedent(checks) + 'print("import-ok")\n'
    return subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )


def test_api_main_imports_without_torch(tmp_path: Path) -> None:
    """``api.main`` must import with only the API image packages and files."""
    completed = _run_in_image_copy(tmp_path, checks=_API_MAIN_CHECKS)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "import-ok" in completed.stdout


def test_catalog_transfer_imports_only_what_the_image_has(tmp_path: Path) -> None:
    """``make prod-transfer`` runs ``models.db.transfer`` in the ml-api image."""
    completed = _run_in_image_copy(
        tmp_path,
        checks="""
        transfer = importlib.import_module("models.db.transfer")
        assert Path(transfer.__file__).is_relative_to(image_root)
        assert not {"torch", "mlflow"} & set(sys.modules)
        """,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "import-ok" in completed.stdout


def test_api_main_import_fails_without_redis_in_allowlist(tmp_path: Path) -> None:
    """Dropping ``redis`` from the image allowlist must fail the import check."""
    assert "redis" in IMAGE_ALLOWED_IMPORTS
    completed = _run_in_image_copy(
        tmp_path,
        checks=_API_MAIN_CHECKS,
        allowed_imports=IMAGE_ALLOWED_IMPORTS - {"redis"},
    )
    assert completed.returncode != 0
    combined = completed.stdout + completed.stderr
    assert "redis" in combined
    assert "import-ok" not in completed.stdout


def test_serve_group_holds_runtime_packages_and_no_torch() -> None:
    dists = serve_group_distributions()
    for required in (
        "fastapi",
        "uvicorn",
        "python-multipart",
        "onnxruntime",
        "numpy",
        "pillow",
        "opencv-python-headless",
        "prometheus-client",
        "pydantic-settings",
        "sqlmodel",
        "psycopg",
        "psycopg-binary",  # from the psycopg[binary] extra
        "pyyaml",
        "alembic",
        "redis",
        "limits",  # rate limiter
        "scikit-learn",  # similarity index
        "celery",  # batch worker
        "kombu",  # celery's Redis transport
        "uvloop",  # from the uvicorn[standard] extra
    ):
        assert required in dists, required
    for training_only in ("torch", "torchvision", "mlflow", "ultralytics"):
        assert training_only not in dists, training_only
    imports = serve_group_import_names()
    assert {
        "PIL",
        "cv2",
        "yaml",
        "multipart",
        "redis",
        "limits",
        "celery",
        "kombu",
        "sklearn",
    } <= imports
    assert "torch" not in imports


def test_ml_api_dockerfile_installs_serve_group_and_copies_api_files() -> None:
    text = ML_API_DOCKERFILE.read_text()
    assert f"uv sync --frozen --only-group {SERVE_GROUP}" in text
    assert sorted(ml_api_image_copies()) == sorted(
        [
            "alembic.ini",
            "alembic",
            "configs/database.yml",
            "models/__init__.py",
            "models/serving_metadata.py",
            "models/similarity/__init__.py",
            "models/similarity/index.py",
            "models/db",
            "api",
        ]
    )
    # The root Dockerfile builds the same image (``make api-up``, the brief).
    assert (REPO_ROOT / "Dockerfile").resolve() == ML_API_DOCKERFILE.resolve()
    # The BuildKit cache mount, which the worker image reuses through it.
    (install,) = dockerfile_installs(ML_API_DOCKERFILE)
    assert install.startswith("--mount=type=cache,target=/root/.cache/uv uv sync")
    # USER 10001:10001 names a real group (Celery warns on an unknown gid).
    run_lines = [a for k, a in dockerfile_instructions(ML_API_DOCKERFILE) if k == "RUN"]
    assert any("groupadd --system --gid 10001 appuser" in a for a in run_lines)
    assert ("USER", "10001:10001") in dockerfile_instructions(ML_API_DOCKERFILE)


def test_worker_dockerfile_reuses_ml_api_image_install_and_copies() -> None:
    """The worker image starts from ml-api, so it installs and copies the same."""
    assert dockerfile_base_images(WORKER_DOCKERFILE) == ["ml-api"]
    own = [keyword for keyword, _ in dockerfile_instructions(WORKER_DOCKERFILE)]
    assert not {"RUN", "COPY", "ADD"} & set(own)
    # So the image's one install is ml-api's serve-group sync and its /app files
    # are ml-api's, which the test above checks and the import test loads
    # ``api.worker`` from.
    installs = dockerfile_installs(ML_API_DOCKERFILE) + dockerfile_installs(
        WORKER_DOCKERFILE
    )
    (install,) = installs
    assert f"uv sync --frozen --only-group {SERVE_GROUP}" in install
    worker_copies = ml_api_image_copies() + dockerfile_app_copies(WORKER_DOCKERFILE)
    assert sorted(worker_copies) == sorted(ml_api_image_copies())


def test_worker_dockerfile_runs_celery_as_non_root_with_ping_healthcheck() -> None:
    instructions = dict(dockerfile_instructions(WORKER_DOCKERFILE))
    assert instructions["USER"] == "10001:10001"
    entrypoint = json.loads(instructions["ENTRYPOINT"])
    assert entrypoint[:4] == ["celery", "-A", "api.worker", "worker"]
    assert json.loads(instructions["CMD"]) == []
    healthcheck = instructions["HEALTHCHECK"]
    assert "CMD celery -A api.worker inspect ping" in healthcheck
    # Pings this container's node (Celery's default name), not any worker.
    assert '--destination "celery@${HOSTNAME}"' in healthcheck


def test_tiny_model_p50_latency_under_one_second(tmp_path: Path) -> None:
    write_bundle(
        tmp_path / "models",
        name="tiny_classifier",
        version="1",
        task="classification",
        class_labels=["cat", "dog"],
        image_size=32,
    )
    write_bundle(
        tmp_path / "models",
        name="tiny_yolo",
        version="1",
        task="object_detection",
        class_labels=["cone", "sign"],
        image_size=32,
    )
    settings = ServingSettings(
        models_dir=tmp_path / "models",
        intra_op_num_threads=1,
        format_overrides={},
    )
    service = ModelService(settings)
    service.load_all(settings)
    image = Image.fromarray(np.zeros((48, 48, 3), dtype=np.uint8), mode="RGB")

    from api.services.inference_service import run_detect

    samples: dict[str, list[float]] = {"tiny_classifier": [], "tiny_yolo": []}
    for _ in range(5):
        clf = service.get(task="classification", name="tiny_classifier")
        _pred, _conf, latency = run_classify(clf, image, top_k=2)
        samples["tiny_classifier"].append(latency)
        det = service.get(task="object_detection", name="tiny_yolo")
        _pred, _conf, latency = run_detect(det, image, conf=0.01, iou=0.5)
        samples["tiny_yolo"].append(latency)

    report_lines = ["tiny-model ONNX p50 latency (ms):"]
    for name, values in samples.items():
        ordered = sorted(values)
        p50 = ordered[len(ordered) // 2]
        report_lines.append(f"  {name}: p50={p50:.3f} values={values}")
        assert p50 < 1000.0, f"{name} p50 {p50}ms exceeds 1s"
    (tmp_path / "g3_tiny_model_p50.txt").write_text("\n".join(report_lines) + "\n")
    print("\n".join(report_lines))
