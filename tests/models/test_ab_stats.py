"""Unit tests for pure A/B statistics (no MLflow / GPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from models.validation.ab import (
    bootstrap_macro_f1_ci,
    bootstrap_paired_delta_pvalue,
    bootstrap_scalar_delta_pvalue,
    decide_winner,
    mcnemar_pvalue,
    primary_metric_for_model_type,
)
from models.validation.detect_eval import box_iou_xyxy, per_image_ap50
from models.validation.gates import GateThresholds
from models.validation.metrics import MAP50_95, TOP1


def test_mcnemar_candidate_better():
    # Baseline wrong on first 8, candidate right; rest agree correct.
    n = 40
    baseline = np.zeros(n, dtype=bool)
    candidate = np.zeros(n, dtype=bool)
    baseline[8:] = True
    candidate[:] = True
    result = mcnemar_pvalue(baseline, candidate, alternative="greater")
    assert result.n01 == 8
    assert result.n10 == 0
    assert result.pvalue < 0.05


def test_mcnemar_identical_is_one():
    correct = np.array([True, False, True, True])
    result = mcnemar_pvalue(correct, correct)
    assert result.n01 == 0 and result.n10 == 0
    assert result.pvalue == 1.0


def test_bootstrap_macro_f1_ci_runs():
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1, 0, 0, 0, 1])
    ci = bootstrap_macro_f1_ci(
        y_true, y_pred, n_classes=2, n_resamples=50, random_state=1
    )
    assert 0.0 <= ci.low <= ci.estimate <= ci.high <= 1.0


def test_decide_winner_requires_all_three():
    baseline = {TOP1: 0.5, "macro_f1": 0.4}
    candidate = {TOP1: 0.6, "macro_f1": 0.5}
    gates = GateThresholds(min_top1=0.55)

    win = decide_winner(
        primary_metric=TOP1,
        baseline_metrics=baseline,
        candidate_metrics=candidate,
        pvalue_primary=0.01,
        alpha=0.05,
        gates=gates,
    )
    assert win.challenger_wins

    no_sig = decide_winner(
        primary_metric=TOP1,
        baseline_metrics=baseline,
        candidate_metrics=candidate,
        pvalue_primary=0.2,
        alpha=0.05,
        gates=gates,
    )
    assert not no_sig.challenger_wins

    no_improve = decide_winner(
        primary_metric=TOP1,
        baseline_metrics={TOP1: 0.7},
        candidate_metrics={TOP1: 0.6},
        pvalue_primary=0.01,
        alpha=0.05,
        gates=GateThresholds(),
    )
    assert not no_improve.challenger_wins


def test_bootstrap_scalar_delta_pvalue_never_claims_significance():
    # Unpaired globals still fail closed.
    assert bootstrap_scalar_delta_pvalue(0.1, 0.2) == 1.0
    assert bootstrap_scalar_delta_pvalue(0.2, 0.1) == 1.0
    assert bootstrap_scalar_delta_pvalue(0.5, 0.5) == 1.0


def test_bootstrap_paired_delta_pvalue_win():
    rng = np.random.default_rng(0)
    baseline = rng.uniform(0.1, 0.3, size=40)
    candidate = baseline + rng.uniform(0.2, 0.4, size=40)
    pvalue = bootstrap_paired_delta_pvalue(
        baseline, candidate, n_resamples=200, random_state=1
    )
    assert pvalue < 0.05


def test_bootstrap_paired_delta_pvalue_no_win():
    scores = np.linspace(0.2, 0.8, 30)
    pvalue = bootstrap_paired_delta_pvalue(
        scores, scores, n_resamples=100, random_state=2
    )
    assert pvalue == 1.0

    worse = scores - 0.15
    pvalue_worse = bootstrap_paired_delta_pvalue(
        scores, worse, n_resamples=100, random_state=3
    )
    assert pvalue_worse == 1.0


def test_decide_winner_detection_with_real_pvalue():
    win = decide_winner(
        primary_metric="map50_95",
        baseline_metrics={"map50_95": 0.4},
        candidate_metrics={"map50_95": 0.5},
        pvalue_primary=0.01,
        alpha=0.05,
        gates=GateThresholds(min_map50_95=0.0),
    )
    assert win.challenger_wins

    no_sig = decide_winner(
        primary_metric="map50_95",
        baseline_metrics={"map50_95": 0.4},
        candidate_metrics={"map50_95": 0.5},
        pvalue_primary=bootstrap_scalar_delta_pvalue(0.4, 0.5),
        alpha=0.05,
        gates=GateThresholds(min_map50_95=0.0),
    )
    assert not no_sig.challenger_wins


def test_per_image_ap50_perfect_and_miss():
    gt = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
    gt_cls = np.array([0], dtype=np.int64)
    pred = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
    scores = np.array([0.9], dtype=np.float32)
    classes = np.array([0], dtype=np.int64)
    assert per_image_ap50(pred, scores, classes, gt, gt_cls) == 1.0
    assert (
        per_image_ap50(
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            gt,
            gt_cls,
        )
        == 0.0
    )
    assert box_iou_xyxy(gt, pred)[0, 0] > 0.99


def test_per_image_ap50_penalizes_wrong_class_fps():
    """Correct class-0 hit must not ignore wrong-class FPs when GT is present."""
    gt = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
    gt_cls = np.array([0], dtype=np.int64)
    pred = np.array(
        [
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 4.0, 4.0],
            [5.0, 5.0, 9.0, 9.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.99, 0.9, 0.8], dtype=np.float32)
    classes = np.array([0, 1, 1], dtype=np.int64)
    # Mean of AP(class0)=1 and AP(class1)=0.
    assert per_image_ap50(pred, scores, classes, gt, gt_cls) == 0.5


def test_list_yolo_val_pairs_nested_and_txt_list(tmp_path):
    from PIL import Image

    from models.validation.detect_eval import list_yolo_val_pairs

    root = tmp_path / "ds"
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    img = root / "images" / "val" / "a.jpg"
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(img)
    (root / "labels" / "val" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")

    nested_yaml = root / "data_nested.yaml"
    nested_yaml.write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames: {0: a}\n"
    )
    pairs = list_yolo_val_pairs(nested_yaml)
    assert len(pairs) == 1
    assert pairs[0][0] == img.resolve()
    assert pairs[0][1] == (root / "labels" / "val" / "a.txt").resolve()

    list_txt = root / "val_list.txt"
    list_txt.write_text(f"{img}\n")
    list_yaml = root / "data_list.yaml"
    list_yaml.write_text(
        f"path: .\ntrain: images/train\nval: {list_txt.name}\nnames: {{0: a}}\n"
    )
    list_pairs = list_yolo_val_pairs(list_yaml)
    assert len(list_pairs) == 1
    assert list_pairs[0][1] == (root / "labels" / "val" / "a.txt").resolve()


def _write_yolo_pair(root: Path, name: str = "a.jpg"):
    from PIL import Image

    (root / "images" / "val").mkdir(parents=True, exist_ok=True)
    (root / "labels" / "val").mkdir(parents=True, exist_ok=True)
    img = root / "images" / "val" / name
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(img)
    label = root / "labels" / "val" / f"{Path(name).stem}.txt"
    label.write_text("0 0.5 0.5 0.2 0.2\n")
    return img, label


def test_list_yolo_val_pairs_single_image_relative_list_and_max_images(tmp_path):
    from models.validation.detect_eval import list_yolo_val_pairs

    root = tmp_path / "ds"
    img_a, _label_a = _write_yolo_pair(root, "a.jpg")
    img_b, _label_b = _write_yolo_pair(root, "b.jpg")

    image_yaml = root / "data_image.yaml"
    image_yaml.write_text(
        f"path: {root}\ntrain: images/val\nval: {img_a}\nnames: {{0: a}}\n"
    )
    image_pairs = list_yolo_val_pairs(image_yaml)
    assert image_pairs == [
        (img_a.resolve(), (root / "labels" / "val" / "a.txt").resolve())
    ]

    list_txt = root / "val_rel.txt"
    list_txt.write_text(
        "# skip me\n\nimages/val/b.jpg\nimages/val/missing.jpg\nnotes.md\n"
    )
    list_yaml = root / "data_rel.yaml"
    list_yaml.write_text("path: .\nval: val_rel.txt\nnames: {0: a}\n")
    rel_pairs = list_yolo_val_pairs(list_yaml, max_images=1)
    assert len(rel_pairs) == 1
    assert rel_pairs[0][0] == img_b.resolve()

    capped = list_yolo_val_pairs(image_yaml.parent / "data_rel.yaml", max_images=0)
    assert capped == []


def test_list_yolo_val_pairs_fallback_label_beside_image(tmp_path):
    from PIL import Image

    from models.validation.detect_eval import list_yolo_val_pairs

    root = tmp_path / "flat"
    root.mkdir()
    img = root / "solo.jpg"
    Image.new("RGB", (4, 4), color=(9, 8, 7)).save(img)
    yaml_path = root / "data.yaml"
    yaml_path.write_text("path: .\nval: .\nnames: {0: a}\n")
    pairs = list_yolo_val_pairs(yaml_path)
    assert len(pairs) == 1
    assert pairs[0][0] == img.resolve()
    assert pairs[0][1] == (root / "solo.txt").resolve()


def test_list_yolo_val_pairs_rejects_bad_yaml_and_paths(tmp_path):
    from models.validation.detect_eval import list_yolo_val_pairs

    not_mapping = tmp_path / "list.yaml"
    not_mapping.write_text("- images/val\n")
    with pytest.raises(ValueError, match="must be a mapping"):
        list_yolo_val_pairs(not_mapping)

    missing_split = tmp_path / "no_split.yaml"
    missing_split.write_text("path: .\nnames: {0: a}\n")
    with pytest.raises(ValueError, match="missing val/train"):
        list_yolo_val_pairs(missing_split)

    missing_path = tmp_path / "missing.yaml"
    missing_path.write_text("path: .\nval: images/val\nnames: {0: a}\n")
    with pytest.raises(ValueError, match="does not exist"):
        list_yolo_val_pairs(missing_path)

    bad_entry = tmp_path / "notes.yaml"
    notes = tmp_path / "notes.md"
    notes.write_text("not labels\n")
    bad_entry.write_text("path: .\nval: notes.md\nnames: {0: a}\n")
    with pytest.raises(ValueError, match="image dir, image file, or .txt list"):
        list_yolo_val_pairs(bad_entry)


def test_load_yolo_labels_converts_xywhn_and_skips_invalid_lines(tmp_path):
    from models.validation.detect_eval import load_yolo_labels

    missing_boxes, missing_cls = load_yolo_labels(
        tmp_path / "missing.txt", img_w=100, img_h=50
    )
    assert missing_boxes.shape == (0, 4)
    assert missing_cls.shape == (0,)

    empty = tmp_path / "empty.txt"
    empty.write_text("# no boxes\nbad line\n")
    empty_boxes, empty_cls = load_yolo_labels(empty, img_w=100, img_h=50)
    assert empty_boxes.shape == (0, 4)
    assert empty_cls.tolist() == []

    labels = tmp_path / "ok.txt"
    labels.write_text("0 0.5 0.5 0.2 0.4\n1 0.25 0.25 0.5 0.5\nshort\n")
    boxes, classes = load_yolo_labels(labels, img_w=100, img_h=50)
    assert classes.tolist() == [0, 1]
    np.testing.assert_allclose(boxes[0], [40.0, 15.0, 60.0, 35.0], atol=1e-5)
    np.testing.assert_allclose(boxes[1], [0.0, 0.0, 50.0, 25.0], atol=1e-5)


def test_primary_metric_for_model_type():
    assert primary_metric_for_model_type("classification") == TOP1
    assert primary_metric_for_model_type("detection") == MAP50_95
    with pytest.raises(ValueError, match="Unsupported"):
        primary_metric_for_model_type("diffusion")
