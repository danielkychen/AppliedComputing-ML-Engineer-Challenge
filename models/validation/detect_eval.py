"""Detection inference for the validate release gate (Ultralytics)."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from models.architectures.yolo import YoloModel
from models.training.yolo_trainer import resolve_yolo_device
from models.validation.config import DetectValidateConfig
from models.validation.metrics import (
    MAP50,
    MAP50_95,
    MIN_PER_CLASS_AP50,
    PRECISION,
    RECALL,
)

_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def _metric_from_results(results: Any, *names: str) -> float | None:
    box = getattr(results, "box", None)
    if box is None:
        return None
    for name in names:
        value = getattr(box, name, None)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def yolo_eval_max_images(config: DetectValidateConfig) -> int | None:
    """Return the YOLO eval image cap derived from ``eval.max_batches``.

    Args:
        config: Detection validate config.

    Returns:
        ``max_batches * batch_size``, or ``None`` when ``max_batches`` is unset.
    """
    if config.eval.max_batches is None:
        return None
    return max(1, int(config.eval.max_batches) * int(config.eval.batch_size))


def materialize_yolo_eval_subset(
    data_yaml: str | Path,
    dest: Path,
    *,
    max_images: int,
) -> Path:
    """Write a YOLO ``data.yaml`` whose val split is the first ``max_images``.

    Images and labels are copied into ``dest`` so Ultralytics can score a
    cheap smoke subset without mutating the catalog dataset.

    Args:
        data_yaml: Source Ultralytics data YAML.
        dest: Directory that will hold ``images/``, ``labels/``, and YAML.
        max_images: Maximum number of val images to keep.

    Returns:
        Path to the subset ``data.yaml``.
    """
    source = Path(data_yaml).resolve()
    raw = yaml.safe_load(source.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"YOLO data YAML must be a mapping: {source}")
    pairs = list_yolo_val_pairs(source, max_images=max_images)
    if not pairs:
        raise FileNotFoundError(f"No YOLO val images found for {source}")

    images_dir = dest / "images"
    labels_dir = dest / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for image_path, label_path in pairs:
        shutil.copy2(image_path, images_dir / image_path.name)
        dest_label = labels_dir / f"{image_path.stem}.txt"
        if label_path.is_file():
            shutil.copy2(label_path, dest_label)
        else:
            dest_label.write_text("")

    payload = {
        "path": str(dest.resolve()),
        "train": "images",
        "val": "images",
        "names": raw.get("names") or {},
    }
    subset_yaml = dest / "data.yaml"
    subset_yaml.write_text(yaml.safe_dump(payload, sort_keys=False))
    return subset_yaml


def evaluate_detector(
    config: DetectValidateConfig,
    weights_path: str | Path,
) -> dict[str, Any]:
    """Run Ultralytics ``val`` for a ``.pt`` / ``.onnx`` weights path."""
    if not config.eval.yolo_data_yaml:
        raise ValueError("eval.yolo_data_yaml is required for detection validate")
    device = resolve_yolo_device(config.experiment.device)
    model = YoloModel(
        variant=config.model.variant,
        weights_path=str(weights_path),
        device=device,
    )
    data_yaml = Path(config.eval.yolo_data_yaml).resolve()
    max_images = yolo_eval_max_images(config)
    tmp: tempfile.TemporaryDirectory[str] | None = None
    try:
        if max_images is not None:
            tmp = tempfile.TemporaryDirectory(prefix="yolo-eval-")
            data_yaml = materialize_yolo_eval_subset(
                data_yaml,
                Path(tmp.name),
                max_images=max_images,
            )
        results = model.val(
            data=str(data_yaml),
            imgsz=config.eval.image_size,
            batch=config.eval.batch_size,
            device=device,
            workers=config.eval.num_workers,
            split="val",
            verbose=False,
        )
    finally:
        if tmp is not None:
            tmp.cleanup()
    map50 = _metric_from_results(results, "map50", "map_50")
    map50_95 = _metric_from_results(results, "map", "map50_95")
    precision = _metric_from_results(results, "mp", "precision")
    recall = _metric_from_results(results, "mr", "recall")

    ap_per_class: list[float] = []
    box = getattr(results, "box", None)
    if box is not None and getattr(box, "ap50", None) is not None:
        try:
            ap_per_class = [float(x) for x in list(box.ap50)]
        except (TypeError, ValueError):
            ap_per_class = []

    min_ap = float(min(ap_per_class)) if ap_per_class else None
    payload: dict[str, Any] = {
        MAP50: map50 if map50 is not None else 0.0,
        MAP50_95: map50_95 if map50_95 is not None else 0.0,
        PRECISION: precision if precision is not None else 0.0,
        RECALL: recall if recall is not None else 0.0,
        "map_per_class": ap_per_class,
        "score_histogram": {
            "n_bins": 0,
            "bin_edges": [],
            "counts": [],
            "n_samples": 0,
            "note": "Detection validate stores Ultralytics scalars; "
            "classification-style score histograms come from classify eval.",
        },
    }
    if min_ap is not None:
        payload[MIN_PER_CLASS_AP50] = min_ap
    return payload


def evaluate_pytorch_detector(
    config: DetectValidateConfig,
    weights_path: str | Path,
) -> dict[str, Any]:
    """Score a PyTorch YOLO checkpoint (alias of ``evaluate_detector``)."""
    return evaluate_detector(config, weights_path)


def evaluate_onnx_detector(
    config: DetectValidateConfig,
    onnx_path: str | Path,
) -> dict[str, Any]:
    """Score an ONNX YOLO export via Ultralytics ``val``."""
    return evaluate_detector(config, onnx_path)


def _image_to_label_path(image_path: Path) -> Path:
    """Map an image path to its YOLO label path (Ultralytics ``img2label``).

    Replaces the final ``/images/`` segment with ``/labels/`` and swaps the
    suffix to ``.txt``. If ``images`` is absent, places ``<stem>.txt`` beside
    the image (same fallback Ultralytics uses).
    """
    text = str(image_path)
    needle = f"{os.sep}images{os.sep}"
    repl = f"{os.sep}labels{os.sep}"
    if needle in text:
        label_text = repl.join(text.rsplit(needle, 1))
    else:
        label_text = text
    return Path(label_text).with_suffix(".txt")


def _resolve_yolo_image_paths(val_path: Path, *, root: Path) -> list[Path]:
    """Resolve ``data.yaml`` val/train entry to a sorted list of image paths."""
    if val_path.is_dir():
        return sorted(
            p
            for p in val_path.rglob("*")
            if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
        )
    if not val_path.is_file():
        raise ValueError(f"YOLO val path does not exist: {val_path}")
    suffix = val_path.suffix.lower()
    if suffix in _IMAGE_SUFFIXES:
        return [val_path]
    if suffix == ".txt":
        paths: list[Path] = []
        for line in val_path.read_text().splitlines():
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            img = Path(entry).expanduser()
            if not img.is_absolute():
                img = (root / img).resolve()
            else:
                img = img.resolve()
            if img.is_file() and img.suffix.lower() in _IMAGE_SUFFIXES:
                paths.append(img)
        return sorted(paths)
    raise ValueError(
        f"YOLO val entry must be an image dir, image file, or .txt list: {val_path}"
    )


def list_yolo_val_pairs(
    data_yaml: str | Path,
    *,
    max_images: int | None = None,
) -> list[tuple[Path, Path]]:
    """Return sorted ``(image, label)`` pairs for the YOLO val split.

    Labels follow the Ultralytics convention: replace ``/images/`` with
    ``/labels/`` (so ``images/val/a.jpg`` → ``labels/val/a.txt``).
    """
    yaml_path = Path(data_yaml).resolve()
    raw = yaml.safe_load(yaml_path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"YOLO data YAML must be a mapping: {yaml_path}")
    root = Path(str(raw.get("path") or yaml_path.parent)).expanduser()
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    else:
        root = root.resolve()
    val_rel = raw.get("val") or raw.get("train")
    if not val_rel:
        raise ValueError(f"YOLO data YAML missing val/train: {yaml_path}")
    val_path = Path(str(val_rel))
    if not val_path.is_absolute():
        val_path = (root / val_path).resolve()
    image_paths = _resolve_yolo_image_paths(val_path, root=root)
    pairs = [
        (image_path, _image_to_label_path(image_path)) for image_path in image_paths
    ]
    pairs.sort(key=lambda item: str(item[0]))
    if max_images is not None:
        pairs = pairs[: max(0, int(max_images))]
    return pairs


def _xywhn_to_xyxy(
    cx: float, cy: float, w: float, h: float, *, img_w: int, img_h: int
) -> list[float]:
    abs_w = w * img_w
    abs_h = h * img_h
    x1 = (cx * img_w) - abs_w / 2.0
    y1 = (cy * img_h) - abs_h / 2.0
    return [x1, y1, x1 + abs_w, y1 + abs_h]


def load_yolo_labels(
    label_path: Path, *, img_w: int, img_h: int
) -> tuple[np.ndarray, np.ndarray]:
    """Load YOLO txt labels as ``(xyxy float32[N,4], cls int64[N])``."""
    if not label_path.is_file():
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    boxes: list[list[float]] = []
    classes: list[int] = []
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx = float(parts[1])
        cy = float(parts[2])
        w = float(parts[3])
        h = float(parts[4])
        boxes.append(_xywhn_to_xyxy(cx, cy, w, h, img_w=img_w, img_h=img_h))
        classes.append(cls_id)
    if not boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    return (
        np.asarray(boxes, dtype=np.float32),
        np.asarray(classes, dtype=np.int64),
    )


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU for ``xyxy`` boxes; shape ``(len(a), len(b))``."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(br - tl, a_min=0.0, a_max=None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, a_min=1e-9, a_max=None)


def _average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """VOC-style AP via precision envelope + recall trapezoid."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def per_image_ap50(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_classes: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    *,
    iou_threshold: float = 0.5,
) -> float:
    """Mean AP@IoU over classes in GT or predictions (0 when GT empty + FP).

    Pred-only classes (wrong-class FPs) contribute AP=0 so they are not ignored
    when the image also has other GT classes.
    """
    pred_boxes = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
    pred_scores = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
    pred_classes = np.asarray(pred_classes, dtype=np.int64).reshape(-1)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
    gt_classes = np.asarray(gt_classes, dtype=np.int64).reshape(-1)

    if gt_boxes.shape[0] == 0 and pred_boxes.shape[0] == 0:
        return 1.0
    if gt_boxes.shape[0] == 0:
        return 0.0

    class_ids = sorted(set(gt_classes.tolist()) | set(pred_classes.tolist()))
    aps: list[float] = []
    for cls_id in class_ids:
        gt_mask = gt_classes == cls_id
        gt_cls_boxes = gt_boxes[gt_mask]
        pred_mask = pred_classes == cls_id
        if gt_cls_boxes.shape[0] == 0:
            # Predictions for a class with no GT are pure FPs.
            aps.append(0.0)
            continue
        if not np.any(pred_mask):
            aps.append(0.0)
            continue
        order = np.argsort(-pred_scores[pred_mask])
        boxes = pred_boxes[pred_mask][order]
        ious = box_iou_xyxy(boxes, gt_cls_boxes)
        matched = np.zeros(gt_cls_boxes.shape[0], dtype=bool)
        tp = np.zeros(boxes.shape[0], dtype=np.float64)
        fp = np.zeros(boxes.shape[0], dtype=np.float64)
        for i in range(boxes.shape[0]):
            j = int(np.argmax(ious[i]))
            if ious[i, j] >= iou_threshold and not matched[j]:
                matched[j] = True
                tp[i] = 1.0
            else:
                fp[i] = 1.0
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / float(gt_cls_boxes.shape[0])
        precisions = tp_cum / np.clip(tp_cum + fp_cum, a_min=1e-9, a_max=None)
        aps.append(_average_precision(recalls, precisions))
    return float(np.mean(aps)) if aps else 0.0


def collect_per_image_ap50(
    weights_path: str | Path,
    *,
    variant: str,
    data_yaml: str | Path,
    device: str = "cpu",
    image_size: int = 640,
    conf: float = 0.25,
    max_images: int | None = None,
) -> np.ndarray:
    """Per-image AP@0.5 on the fixed YOLO val split (paired A/B significance).

    This is a documented approximation: Ultralytics ``val`` only exposes global
    mAP, so detection A/B significance bootstraps these paired per-image scores
    instead of unpaired dataset-level scalars.
    """
    pairs = list_yolo_val_pairs(data_yaml, max_images=max_images)
    if not pairs:
        return np.zeros((0,), dtype=np.float64)

    yolo_device = resolve_yolo_device(device)
    model = YoloModel(
        variant=variant,
        weights_path=str(weights_path),
        device=yolo_device,
    )
    scores = np.empty(len(pairs), dtype=np.float64)
    for i, (image_path, label_path) in enumerate(pairs):
        with Image.open(image_path) as img:
            img_w, img_h = img.size
        gt_boxes, gt_classes = load_yolo_labels(label_path, img_w=img_w, img_h=img_h)
        results = model.predict(
            str(image_path),
            imgsz=int(image_size),
            conf=float(conf),
            verbose=False,
        )
        if not results:
            scores[i] = per_image_ap50(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                gt_boxes,
                gt_classes,
            )
            continue
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            pred_boxes = np.zeros((0, 4), dtype=np.float32)
            pred_scores = np.zeros((0,), dtype=np.float32)
            pred_classes = np.zeros((0,), dtype=np.int64)
        else:
            pred_boxes = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            pred_scores = boxes.conf.detach().cpu().numpy().astype(np.float32)
            pred_classes = boxes.cls.detach().cpu().numpy().astype(np.int64)
        scores[i] = per_image_ap50(
            pred_boxes,
            pred_scores,
            pred_classes,
            gt_boxes,
            gt_classes,
        )
    return scores
