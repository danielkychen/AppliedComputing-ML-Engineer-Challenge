"""Unit tests for COCO sample prep helpers (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from scripts.download_datasets import (
    DatasetDownloader,
    build_yolo_label_lines,
    coco_bbox_to_yolo,
    coco_sample_needs_split,
    prepare_coco_sample_from_annotations,
    split_coco_sample,
    write_coco_sample_data_yaml,
)


def test_coco_bbox_to_yolo_normalized():
    result = coco_bbox_to_yolo([50.0, 50.0, 100.0, 100.0], 200.0, 200.0)
    assert result is not None
    xc, yc, w, h = result
    assert abs(xc - 0.5) < 1e-6
    assert abs(yc - 0.5) < 1e-6
    assert abs(w - 0.5) < 1e-6
    assert abs(h - 0.5) < 1e-6


def test_coco_bbox_to_yolo_rejects_empty():
    assert coco_bbox_to_yolo([0.0, 0.0, 0.0, 10.0], 100.0, 100.0) is None


def test_build_yolo_label_lines_skips_crowd():
    anns = [
        {
            "category_id": 1,
            "bbox": [0.0, 0.0, 50.0, 50.0],
            "iscrowd": 0,
        },
        {
            "category_id": 1,
            "bbox": [10.0, 10.0, 20.0, 20.0],
            "iscrowd": 1,
        },
    ]
    lines = build_yolo_label_lines(anns, img_w=100, img_h=100)
    assert len(lines) == 1
    assert lines[0].startswith("0 ")


def test_prepare_coco_sample_from_annotations(tmp_path: Path):
    images_dir = tmp_path / "val2017"
    images_dir.mkdir()
    for idx, name in enumerate(["a.jpg", "b.jpg", "c.jpg"], start=1):
        Image.new("RGB", (20, 20), color=(idx * 40, 0, 0)).save(images_dir / name)

    annotations = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 20, "height": 20},
            {"id": 2, "file_name": "b.jpg", "width": 20, "height": 20},
            {"id": 3, "file_name": "c.jpg", "width": 20, "height": 20},
        ],
        "annotations": [
            {
                "id": 10,
                "image_id": 1,
                "category_id": 1,
                "bbox": [1.0, 1.0, 5.0, 5.0],
                "iscrowd": 0,
            },
            {
                "id": 11,
                "image_id": 2,
                "category_id": 3,
                "bbox": [2.0, 2.0, 4.0, 4.0],
                "iscrowd": 0,
            },
        ],
        "categories": [],
    }
    ann_path = tmp_path / "instances_val2017.json"
    ann_path.write_text(json.dumps(annotations))

    sample_root = tmp_path / "coco-sample"
    data_yaml = prepare_coco_sample_from_annotations(
        images_dir=images_dir,
        annotations_json=ann_path,
        sample_root=sample_root,
        sample_size=2,
        seed=0,
    )

    assert data_yaml.exists()
    assert data_yaml == sample_root / "data.yaml"
    assert len(list((sample_root / "images").glob("*.jpg"))) == 2
    assert len(list((sample_root / "labels").glob("*.txt"))) == 2
    payload = data_yaml.read_text()
    assert "names:" in payload
    assert "person" in payload
    train, val = _read_split(sample_root)
    assert len(train) == len(val) == 1
    assert not set(train) & set(val)


def test_write_coco_sample_data_yaml(tmp_path: Path):
    sample_root = tmp_path / "coco-sample"
    sample_root.mkdir()
    path = write_coco_sample_data_yaml(sample_root)
    assert path.exists()
    assert str(sample_root.resolve()) in path.read_text()


def _read_split(sample_root: Path) -> tuple[list[str], list[str]]:
    """Return the train and val entries listed for a prepared sample."""
    payload = yaml.safe_load((sample_root / "data.yaml").read_text())
    return tuple(
        (sample_root / payload[split]).read_text().splitlines()
        for split in ("train", "val")
    )


def _write_unsplit_sample(sample_root: Path, *, n_images: int = 10) -> Path:
    """Create a sample whose train and val both point at ``images/``."""
    (sample_root / "images").mkdir(parents=True)
    (sample_root / "labels").mkdir()
    for index in range(n_images):
        stem = f"{index:012d}"
        Image.new("RGB", (32, 32), color=(index * 20, 8, 16)).save(
            sample_root / "images" / f"{stem}.jpg"
        )
        (sample_root / "labels" / f"{stem}.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    (sample_root / "data.yaml").write_text(
        "path: .\ntrain: images\nval: images\nnames: {0: person}\n"
    )
    return sample_root


def test_split_coco_sample_is_disjoint_and_complete(tmp_path: Path):
    root = _write_unsplit_sample(tmp_path / "coco-sample")
    split_coco_sample(root)
    train, val = _read_split(root)
    assert (len(train), len(val)) == (8, 2)
    assert not set(train) & set(val)
    assert {Path(entry).name for entry in train + val} == {
        path.name for path in (root / "images").iterdir()
    }


def test_split_coco_sample_is_stable_and_seeded(tmp_path: Path):
    first = _write_unsplit_sample(tmp_path / "a")
    second = _write_unsplit_sample(tmp_path / "b")
    split_coco_sample(first)
    split_coco_sample(second)
    assert _read_split(first) == _read_split(second)
    split_coco_sample(second, seed=7)
    assert _read_split(first) != _read_split(second)


def test_split_coco_sample_rejects_bad_input(tmp_path: Path):
    root = _write_unsplit_sample(tmp_path / "one", n_images=1)
    with pytest.raises(ValueError, match="at least 2 images"):
        split_coco_sample(root)
    with pytest.raises(ValueError, match="val_fraction"):
        split_coco_sample(root, val_fraction=1.0)


def test_download_splits_existing_sample_without_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root = _write_unsplit_sample(tmp_path / "coco-sample")
    downloader = DatasetDownloader(tmp_path)

    def no_network(*_args, **_kwargs):
        raise AssertionError("must not download")

    monkeypatch.setattr(downloader, "download_with_progress", no_network)
    assert coco_sample_needs_split(root / "data.yaml")
    downloader.download_dataset("coco_sample")
    assert not coco_sample_needs_split(root / "data.yaml")
    before = (root / "val.txt").read_bytes()
    downloader.download_dataset("coco_sample")
    assert (root / "val.txt").read_bytes() == before


def test_every_consumer_reads_the_matching_split(tmp_path: Path):
    """Ultralytics, the image dataset, and eval must agree on each split."""
    from ultralytics.data.base import BaseDataset
    from ultralytics.data.utils import check_det_dataset

    from models.data.datasets import YoloImageDataset
    from models.validation.detect_eval import list_yolo_val_pairs

    root = _write_unsplit_sample(tmp_path / "coco-sample")
    data_yaml = split_coco_sample(root)
    train, val = _read_split(root)
    expected = {
        "train": {Path(entry).name for entry in train},
        "val": {Path(entry).name for entry in val},
    }

    resolved = check_det_dataset(str(data_yaml))
    reader = BaseDataset.__new__(BaseDataset)
    reader.prefix, reader.fraction = "", 1.0
    for split, names in expected.items():
        files = reader.get_img_files(resolved[split])
        assert {Path(path).name for path in files} == names
        assert all(Path(path).is_file() for path in files)
        dataset = YoloImageDataset(root, split=split)
        assert {path.name for path in dataset.samples} == names

    pairs = list_yolo_val_pairs(data_yaml)
    assert {image.name for image, _label in pairs} == expected["val"]
    assert all(label.is_file() for _image, label in pairs)
