"""Held-out selection split: stratified, disjoint, and seed-stable."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from models.data.datasets import (
    build_dataset,
    classification_labels,
    classification_train_labels,
    hash_holdout_indices,
    infer_num_classes,
    stratified_holdout_indices,
)


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=color).save(path)


def _tiny_imagenet_train(root: Path, *, classes: int = 4, per_class: int = 10) -> Path:
    for class_id in range(classes):
        class_dir = root / "train" / f"n{class_id:08d}"
        for index in range(per_class):
            _write_image(
                class_dir / f"{index}.JPEG",
                color=(class_id * 40, index * 10, 80),
            )
    (root / "wnids.txt").write_text(
        "\n".join(f"n{class_id:08d}" for class_id in range(classes)) + "\n"
    )
    return root


def _image_folder(root: Path, *, classes: int = 3, per_class: int = 10) -> Path:
    for class_id in range(classes):
        for index in range(per_class):
            _write_image(
                root / f"c{class_id}" / f"{index}.jpg",
                color=(index * 8, class_id * 50, 20),
            )
    return root


def test_stratified_holdout_indices_are_disjoint_and_stable() -> None:
    labels = [0] * 20 + [1] * 20 + [2] * 20
    fit_a, hold_a = stratified_holdout_indices(labels, fraction=0.1, seed=42)
    fit_b, hold_b = stratified_holdout_indices(labels, fraction=0.1, seed=42)
    fit_c, hold_c = stratified_holdout_indices(labels, fraction=0.1, seed=7)

    assert fit_a == fit_b
    assert hold_a == hold_b
    assert set(fit_a).isdisjoint(hold_a)
    assert sorted(fit_a + hold_a) == list(range(len(labels)))
    assert hold_a != hold_c

    hold_labels = Counter(labels[i] for i in hold_a)
    fit_labels = Counter(labels[i] for i in fit_a)
    assert hold_labels == {0: 2, 1: 2, 2: 2}
    assert fit_labels == {0: 18, 1: 18, 2: 18}
    assert hash_holdout_indices(hold_a) == hash_holdout_indices(list(reversed(hold_a)))
    assert hash_holdout_indices(hold_a) != hash_holdout_indices(hold_c)


def test_tiny_imagenet_train_fit_and_holdout_partition(tmp_path: Path) -> None:
    root = _tiny_imagenet_train(tmp_path / "tiny")
    train = build_dataset("tiny_imagenet", "train", root=str(root))
    fit = build_dataset(
        "tiny_imagenet", "train_fit", root=str(root), fraction=0.1, seed=42
    )
    holdout = build_dataset(
        "tiny_imagenet", "holdout", root=str(root), fraction=0.1, seed=42
    )

    assert len(train) == 40
    assert len(fit) + len(holdout) == len(train)
    assert set(fit.indices).isdisjoint(holdout.indices)
    assert infer_num_classes(fit) == 4
    assert infer_num_classes(holdout) == 4

    labels = classification_train_labels("tiny_imagenet", str(root))
    expected_fit, expected_hold = stratified_holdout_indices(
        labels, fraction=0.1, seed=42
    )
    assert list(fit.indices) == expected_fit
    assert list(holdout.indices) == expected_hold
    assert Counter(classification_labels(holdout)) == {0: 1, 1: 1, 2: 1, 3: 1}


def test_image_folder_holdout_uses_selection_seed(tmp_path: Path) -> None:
    root = _image_folder(tmp_path / "folder")
    hold_a = build_dataset(
        "image_folder", "holdout", root=str(root), fraction=0.2, seed=1
    )
    hold_b = build_dataset(
        "image_folder", "holdout", root=str(root), fraction=0.2, seed=1
    )
    hold_c = build_dataset(
        "image_folder", "holdout", root=str(root), fraction=0.2, seed=2
    )
    assert list(hold_a.indices) == list(hold_b.indices)
    assert list(hold_a.indices) != list(hold_c.indices)


def test_holdout_split_rejects_bad_fraction() -> None:
    with pytest.raises(ValueError, match="fraction"):
        stratified_holdout_indices([0, 1, 0, 1], fraction=1.0, seed=42)
