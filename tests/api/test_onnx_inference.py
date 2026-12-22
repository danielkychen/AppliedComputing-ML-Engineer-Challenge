"""ONNX inference unit tests: parity, NMS, format overrides, torch-free import."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from api.services.inference_service import (
    LetterboxInfo,
    decode_yolo_nms,
    preprocess_image,
    run_classify,
)
from api.services.model_service import ModelService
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


# Import names for packages the root Dockerfile installs, plus hard transitive
# imports needed to load ``api.main``. Keep ``redis`` here — removing it must
# make :func:`test_api_main_imports_without_torch` fail. I1 will switch this
# list to the locked ``serve`` group.
IMAGE_ALLOWED_IMPORTS = frozenset(
    {
        # Direct Dockerfile installs (import names).
        "fastapi",
        "uvicorn",
        "multipart",  # python-multipart
        "python_multipart",
        "onnxruntime",
        "numpy",
        "PIL",  # Pillow
        "cv2",  # opencv-python-headless
        "prometheus_client",
        "pydantic_settings",
        "sqlmodel",
        "psycopg",
        "yaml",  # pyyaml
        "alembic",
        "redis",
        "limits",
        "celery",  # G11; Redis transport uses redis and packaging
        "kombu",
        # Hard transitive imports of the packages above.
        "deprecated",  # limits
        "wrapt",  # limits, via deprecated
        "packaging",  # limits
        "starlette",
        "pydantic",
        "pydantic_core",
        "dotenv",  # pydantic-settings
        "annotated_types",
        "annotated_doc",
        "typing_extensions",
        "typing_inspection",
        "anyio",
        "sniffio",
        "sqlalchemy",
        "mako",
        "markupsafe",
        "greenlet",
        "opentelemetry",  # fastapi depends on opentelemetry-api
        "billiard",  # celery
        "vine",  # celery, kombu
        "amqp",  # kombu
        "click",  # celery
        "dateutil",  # celery (python-dateutil)
        "six",  # python-dateutil
        "tzlocal",  # celery
    }
)


def _run_api_main_image_import(
    tmp_path: Path,
    *,
    allowed_imports: frozenset[str],
) -> subprocess.CompletedProcess[str]:
    """Import ``api.main`` as if running from the API image copy set.

    Blocks every non-stdlib, non-first-party top-level import that is not in
    ``allowed_imports`` so a missing Dockerfile package fails the check.
    """
    import textwrap

    repo = Path(__file__).resolve().parents[2]
    image_root = tmp_path / "image"
    # Mirror the Dockerfile copy set (I1 / current root Dockerfile).
    copies = [
        ("api", image_root / "api"),
        ("models/__init__.py", image_root / "models" / "__init__.py"),
        (
            "models/serving_metadata.py",
            image_root / "models" / "serving_metadata.py",
        ),
        ("models/db", image_root / "models" / "db"),
        ("configs/database.yml", image_root / "configs" / "database.yml"),
        ("alembic.ini", image_root / "alembic.ini"),
        ("alembic", image_root / "alembic"),
    ]
    for src_rel, dest in copies:
        src = repo / src_rel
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
        module = importlib.import_module("api.main")
        assert hasattr(module, "app")
        assert "torch" not in sys.modules
        # The batch worker (G11) loads its config and the Redis transport.
        worker = importlib.import_module("api.worker")
        assert worker.celery_app.conf.broker_url.startswith("redis://")
        importlib.import_module("kombu.transport.redis")
        print("import-ok")
        """
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )


def test_api_main_imports_without_torch(tmp_path: Path) -> None:
    """``api.main`` must import with only the API image packages and files."""
    completed = _run_api_main_image_import(
        tmp_path,
        allowed_imports=IMAGE_ALLOWED_IMPORTS,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "import-ok" in completed.stdout


def test_api_main_import_fails_without_redis_in_allowlist(tmp_path: Path) -> None:
    """Dropping ``redis`` from the image allowlist must fail the import check."""
    assert "redis" in IMAGE_ALLOWED_IMPORTS
    completed = _run_api_main_image_import(
        tmp_path,
        allowed_imports=IMAGE_ALLOWED_IMPORTS - {"redis"},
    )
    assert completed.returncode != 0
    combined = completed.stdout + completed.stderr
    assert "redis" in combined
    assert "import-ok" not in completed.stdout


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
