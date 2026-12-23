"""Dataset builders for challenge data under ``datasets/``."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import yaml
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import datasets

# Default roots relative to the repo (after ``make download_all_datasets``).
DEFAULT_DATASET_ROOTS: dict[str, str] = {
    "cifar100": "datasets/cifar-100-python",
    "tiny_imagenet": "datasets/tiny-imagenet-200/tiny-imagenet-200",
    "image_folder": "datasets",
    "coco_sample": "datasets/coco-sample",
    "yolo": "datasets/coco-sample",
}

DEFAULT_SELECTION_FRACTION = 0.1
DEFAULT_SELECTION_SEED = 42
_SELECTION_SPLITS = frozenset({"train_fit", "holdout"})
_YOLO_IMAGE_SUFFIXES = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)


def resolve_dataset_root(name: str, root: str | None = None) -> Path:
    """Resolve a dataset root path.

    Args:
        name: Dataset name (``cifar100``, ``tiny_imagenet``, ``image_folder``).
        root: Optional override path from config.

    Returns:
        Absolute path to the dataset root.
    """
    if root:
        path = Path(root)
    elif name in DEFAULT_DATASET_ROOTS:
        path = Path(DEFAULT_DATASET_ROOTS[name])
    else:
        raise ValueError(
            f"Unknown dataset '{name}' and no root provided. "
            f"Known defaults: {list(DEFAULT_DATASET_ROOTS)}"
        )
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset root not found: {path}. "
            "Run `make download_all_datasets` or set data.*.root in the config."
        )
    return path.resolve()


class TinyImageNetVal(Dataset):
    """Tiny ImageNet validation set using ``val_annotations.txt``.

    Official val images are flat under ``val/images/`` with labels in
    ``val/val_annotations.txt``, so ``ImageFolder`` cannot load them directly.
    """

    def __init__(self, root: str | Path, transform=None):
        """Load Tiny ImageNet val images and labels.

        Args:
            root: Path to the ``tiny-imagenet-200`` directory (contains train/val).
            transform: Optional torchvision transform.
        """
        self.root = Path(root)
        self.transform = transform
        self.val_dir = self.root / "val"
        self.images_dir = self.val_dir / "images"
        wnids_path = self.root / "wnids.txt"
        ann_path = self.val_dir / "val_annotations.txt"

        if not wnids_path.exists():
            raise FileNotFoundError(f"Missing wnids.txt at {wnids_path}")
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing val annotations at {ann_path}")
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Missing val images at {self.images_dir}")

        # Match ImageFolder's alphabetical class order used by TinyImageNetTrain.
        train_dir = self.root / "train"
        if train_dir.exists():
            wnids = sorted(
                p.name
                for p in train_dir.iterdir()
                if p.is_dir() and not p.name.startswith(".")
            )
        else:
            wnids = sorted(
                line.strip()
                for line in wnids_path.read_text().splitlines()
                if line.strip()
            )
        self.class_to_idx = {wnid: i for i, wnid in enumerate(wnids)}
        self.classes = wnids

        self.samples: list[tuple[Path, int]] = []
        for line in ann_path.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            filename, wnid = parts[0], parts[1]
            if wnid not in self.class_to_idx:
                continue
            path = self.images_dir / filename
            if path.exists():
                self.samples.append((path, self.class_to_idx[wnid]))

        if not self.samples:
            raise RuntimeError(f"No validation samples found under {self.images_dir}")

    def __len__(self) -> int:
        """Number of validation images."""
        return len(self.samples)

    def __getitem__(self, index: int):
        """Return ``(image_tensor_or_pil, label)``."""
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class TinyImageNetTrain(Dataset):
    """Tiny ImageNet train set via ImageFolder-compatible class layout."""

    def __init__(self, root: str | Path, transform=None):
        """Wrap torchvision ImageFolder on ``root/train``.

        Args:
            root: Path to the ``tiny-imagenet-200`` directory.
            transform: Optional torchvision transform.
        """
        self.root = Path(root)
        train_dir = self.root / "train"
        if not train_dir.exists():
            raise FileNotFoundError(f"Missing train directory: {train_dir}")
        self.dataset = datasets.ImageFolder(str(train_dir), transform=transform)
        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx

    def __len__(self) -> int:
        """Number of training images."""
        return len(self.dataset)

    def __getitem__(self, index: int):
        """Return ``(image, label)``."""
        return self.dataset[index]


class ClassificationSubset(Subset):
    """``Subset`` that keeps class metadata used by trainers and eval."""

    def __init__(self, dataset: Dataset, indices: Sequence[int]):
        """Wrap ``dataset`` and copy class labels onto the subset.

        Args:
            dataset: Full classification dataset.
            indices: Sample indices to keep.
        """
        super().__init__(dataset, list(indices))
        classes = getattr(dataset, "classes", None)
        class_to_idx = getattr(dataset, "class_to_idx", None)
        if classes is not None:
            self.classes = list(classes)
        if class_to_idx is not None:
            self.class_to_idx = dict(class_to_idx)
        labels = classification_labels(dataset)
        self.targets = [labels[i] for i in self.indices]


def classification_labels(dataset: Dataset) -> list[int]:
    """Return integer class labels for every sample in ``dataset``.

    Args:
        dataset: CIFAR-100, Tiny ImageNet, ImageFolder, or a subset wrapper.

    Returns:
        Label for each index in ``range(len(dataset))``.

    Raises:
        ValueError: Labels cannot be read from the dataset.
    """
    targets = getattr(dataset, "targets", None)
    if targets is not None:
        return [int(label) for label in targets]
    inner = getattr(dataset, "dataset", None)
    if inner is not None:
        return classification_labels(inner)
    samples = getattr(dataset, "samples", None)
    if samples is not None:
        return [int(label) for _path, label in samples]
    raise ValueError("Could not read classification labels from dataset")


def classification_sample_paths(dataset: Dataset) -> list[Path] | None:
    """Return the image file behind every index of ``dataset``, if it has files.

    Args:
        dataset: Tiny ImageNet, ImageFolder, or a ``Subset`` of one.

    Returns:
        One path per index in ``range(len(dataset))``, or ``None`` for
        in-memory datasets such as CIFAR-100.
    """
    if isinstance(dataset, Subset):
        inner = classification_sample_paths(dataset.dataset)
        return None if inner is None else [inner[i] for i in dataset.indices]
    samples = getattr(dataset, "samples", None)
    if samples is not None:
        return [Path(path) for path, _label in samples]
    inner_dataset = getattr(dataset, "dataset", None)
    if inner_dataset is not None:
        return classification_sample_paths(inner_dataset)
    return None


def classification_train_labels(name: str, root: str | None = None) -> list[int]:
    """Load official train labels without applying transforms.

    Args:
        name: ``cifar100``, ``tiny_imagenet``, or ``image_folder``.
        root: Optional dataset root override.

    Returns:
        Train-split labels in dataset index order.
    """
    dataset = build_dataset(name, "train", root=root, transform=None)
    return classification_labels(dataset)


def stratified_holdout_indices(
    labels: Sequence[int],
    *,
    fraction: float = DEFAULT_SELECTION_FRACTION,
    seed: int = DEFAULT_SELECTION_SEED,
) -> tuple[list[int], list[int]]:
    """Split sample indices into train-fit and holdout, stratified by class.

    Each class is shuffled with ``random.Random`` seeded from ``seed`` and the
    class id. Holdout size is ``round(n_class * fraction)``, at least 1 when
    the class has more than one image, and at most ``n_class - 1``.

    Args:
        labels: Class id for every train index.
        fraction: Holdout share in ``(0, 1)``.
        seed: Split seed.

    Returns:
        ``(train_fit_indices, holdout_indices)``, each sorted ascending.

    Raises:
        ValueError: ``fraction`` is outside ``(0, 1)`` or ``labels`` is empty.
    """
    if not 0.0 < float(fraction) < 1.0:
        raise ValueError("selection.fraction must be in (0, 1)")
    if not labels:
        raise ValueError("Cannot split an empty label list")

    by_class: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        by_class[int(label)].append(index)

    train_fit: list[int] = []
    holdout: list[int] = []
    for class_id in sorted(by_class):
        indices = list(by_class[class_id])
        rng = random.Random(f"{int(seed)}:{class_id}")
        rng.shuffle(indices)
        n_class = len(indices)
        if n_class <= 1:
            train_fit.extend(indices)
            continue
        n_holdout = int(round(n_class * float(fraction)))
        n_holdout = min(max(n_holdout, 1), n_class - 1)
        holdout.extend(indices[:n_holdout])
        train_fit.extend(indices[n_holdout:])
    return sorted(train_fit), sorted(holdout)


def stratified_sample_indices(
    labels: Sequence[int],
    num_samples: int,
    seed: int = DEFAULT_SELECTION_SEED,
) -> list[int]:
    """Return a class-stratified subset of sample indices.

    Each class is shuffled with ``random.Random`` seeded from ``seed`` and the
    class id. Per-class quotas use the largest-remainder method so the sample
    stays proportional to class frequency. When ``num_samples`` is at least the
    dataset size, every index is returned.

    Args:
        labels: Class id for every sample index.
        num_samples: Maximum number of indices to keep.
        seed: Sampler seed.

    Returns:
        Sorted indices into ``labels``, length ``min(num_samples, len(labels))``.

    Raises:
        ValueError: ``num_samples`` is not positive or ``labels`` is empty.
    """
    cap = int(num_samples)
    if cap <= 0:
        raise ValueError("num_samples must be > 0")
    if not labels:
        raise ValueError("Cannot sample an empty label list")

    n_total = len(labels)
    target = min(cap, n_total)
    if target == n_total:
        return list(range(n_total))

    by_class: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        by_class[int(label)].append(index)

    quotas: dict[int, int] = {}
    remainders: list[tuple[float, int]] = []
    for class_id in sorted(by_class):
        n_class = len(by_class[class_id])
        exact = target * n_class / n_total
        floor = min(int(exact), n_class)
        quotas[class_id] = floor
        remainders.append((exact - int(exact), class_id))

    leftover = target - sum(quotas.values())
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _frac, class_id in remainders:
        if leftover <= 0:
            break
        if quotas[class_id] < len(by_class[class_id]):
            quotas[class_id] += 1
            leftover -= 1
    if leftover > 0:
        for class_id in sorted(by_class):
            room = len(by_class[class_id]) - quotas[class_id]
            take = min(room, leftover)
            quotas[class_id] += take
            leftover -= take
            if leftover <= 0:
                break

    chosen: list[int] = []
    for class_id in sorted(by_class):
        indices = list(by_class[class_id])
        rng = random.Random(f"{int(seed)}:{class_id}")
        rng.shuffle(indices)
        chosen.extend(indices[: quotas[class_id]])
    return sorted(chosen)


def hash_holdout_indices(indices: Sequence[int]) -> str:
    """Return a stable SHA-256 hex digest of holdout indices.

    Args:
        indices: Holdout sample indices into the official train split.

    Returns:
        64-character hex digest of the sorted index list.
    """
    payload = ",".join(str(int(index)) for index in sorted(indices))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _selection_subset(
    dataset: Dataset,
    split: str,
    *,
    fraction: float,
    seed: int,
) -> Dataset:
    """Return the train-fit or holdout view of an official train dataset."""
    labels = classification_labels(dataset)
    train_fit, holdout = stratified_holdout_indices(
        labels, fraction=fraction, seed=seed
    )
    indices = train_fit if split == "train_fit" else holdout
    return ClassificationSubset(dataset, indices)


def cap_classification_dataset(
    dataset: Dataset,
    max_samples: int | None,
    *,
    seed: int = DEFAULT_SELECTION_SEED,
) -> Dataset:
    """Return a seeded subset of ``dataset`` with at most ``max_samples`` rows.

    Args:
        dataset: Classification dataset or subset wrapper.
        max_samples: Cap on the number of samples. ``None`` leaves ``dataset``
            unchanged.
        seed: RNG seed used to choose which rows to keep.

    Returns:
        ``dataset`` when no cap applies, otherwise a ``ClassificationSubset``.

    Raises:
        ValueError: ``max_samples`` is set and is not a positive integer.
    """
    if max_samples is None:
        return dataset
    cap = int(max_samples)
    if cap <= 0:
        raise ValueError("max_samples must be > 0")
    n_rows = len(dataset)
    if cap >= n_rows:
        return dataset
    indices = list(range(n_rows))
    random.Random(int(seed)).shuffle(indices)
    chosen = sorted(indices[:cap])
    return ClassificationSubset(dataset, chosen)


def build_dataset(
    name: str,
    split: str,
    root: str | None = None,
    transform=None,
    *,
    fraction: float = DEFAULT_SELECTION_FRACTION,
    seed: int = DEFAULT_SELECTION_SEED,
) -> Dataset:
    """Build a PyTorch dataset for a named challenge split.

    Args:
        name: ``cifar100``, ``tiny_imagenet``, ``image_folder``, or ``yolo``.
        split: Split name (``train`` / ``test`` / ``val`` for official sets;
            ``train_fit`` / ``holdout`` carve a stratified subset from train).
            ``image_folder`` uses the folder itself unless the split is
            ``train_fit`` or ``holdout``. ``yolo`` loads images only from
            ``data.yaml`` and ignores detection labels.
        root: Optional dataset root override.
        transform: Optional torchvision transform.
        fraction: Holdout fraction used by ``train_fit`` and ``holdout``.
        seed: Split seed used by ``train_fit`` and ``holdout``.

    Returns:
        A ``torch.utils.data.Dataset``.
    """
    name = name.lower()
    split = split.lower()
    dataset_root = resolve_dataset_root(name, root)

    if name == "cifar100":
        allowed = {"train", "test", "val", "train_fit", "holdout"}
        if split not in allowed:
            raise ValueError(
                "cifar100 split must be train, test, val, train_fit, or holdout"
            )
        # CIFAR-100 has no official val split; treat val as the test set.
        if split in _SELECTION_SPLITS:
            train_ds = datasets.CIFAR100(
                root=str(dataset_root),
                train=True,
                download=False,
                transform=transform,
            )
            return _selection_subset(
                train_ds, split, fraction=fraction, seed=seed
            )
        train = split == "train"
        return datasets.CIFAR100(
            root=str(dataset_root),
            train=train,
            download=False,
            transform=transform,
        )

    if name == "tiny_imagenet":
        if split == "train":
            return TinyImageNetTrain(dataset_root, transform=transform)
        if split in _SELECTION_SPLITS:
            train_ds = TinyImageNetTrain(dataset_root, transform=transform)
            return _selection_subset(
                train_ds, split, fraction=fraction, seed=seed
            )
        if split in {"val", "test"}:
            return TinyImageNetVal(dataset_root, transform=transform)
        raise ValueError(
            "tiny_imagenet split must be train, val, test, train_fit, or holdout"
        )

    if name == "image_folder":
        # ``root`` should point directly at a class-folder directory.
        folder = datasets.ImageFolder(str(dataset_root), transform=transform)
        if split in _SELECTION_SPLITS:
            return _selection_subset(folder, split, fraction=fraction, seed=seed)
        return folder

    if name in {"yolo", "coco_sample"}:
        return YoloImageDataset(dataset_root, split=split, transform=transform)

    raise ValueError(
        f"Unsupported dataset '{name}'. "
        "Use cifar100, tiny_imagenet, image_folder, or yolo (images only)."
    )


def _yolo_data_yaml_path(root: Path) -> Path:
    if root.suffix.lower() in {".yml", ".yaml"}:
        return root
    return root / "data.yaml"


def _resolve_yolo_split_path(
    yaml_path: Path, payload: dict[str, object], split: str
) -> Path:
    """Return the filesystem path named by a YOLO ``data.yaml`` split key."""
    key = split
    if key not in payload:
        if split == "test" and "val" in payload:
            key = "val"
        elif split in _SELECTION_SPLITS and "train" in payload:
            key = "train"
        else:
            raise ValueError(
                f"YOLO data YAML {yaml_path} has no split {split!r}; "
                f"keys: {sorted(k for k in payload if k in {'train', 'val', 'test'})}"
            )
    raw = payload[key]
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"YOLO data YAML {yaml_path} split {key!r} must be a path")
    split_path = Path(raw.strip())
    if split_path.is_absolute():
        return split_path
    base = payload.get("path")
    if isinstance(base, str) and base.strip():
        base_path = Path(base.strip())
        if not base_path.is_absolute():
            base_path = yaml_path.parent / base_path
    else:
        base_path = yaml_path.parent
    return (base_path / split_path).resolve()


def _collect_yolo_image_paths(split_path: Path) -> list[Path]:
    """List image files for a YOLO split directory or image-list text file."""
    if split_path.is_file():
        paths: list[Path] = []
        for line in split_path.read_text().splitlines():
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            image_path = Path(value)
            if not image_path.is_absolute():
                image_path = split_path.parent / image_path
            if image_path.is_file():
                paths.append(image_path.resolve())
        return sorted(paths)
    if not split_path.is_dir():
        raise FileNotFoundError(f"YOLO split path not found: {split_path}")
    return sorted(
        path.resolve()
        for path in split_path.rglob("*")
        if path.is_file() and path.suffix.lower() in _YOLO_IMAGE_SUFFIXES
    )


class YoloImageDataset(Dataset):
    """Images-only view of a YOLO / Ultralytics dataset.

    Detection boxes are ignored. Each item is ``(image, 0)`` so classification
    embedders and eval loaders can iterate COCO-style trees.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "val",
        transform=None,
    ):
        """Load image paths from ``root/data.yaml`` (or ``root`` if it is YAML).

        Args:
            root: YOLO dataset root containing ``data.yaml``, or the YAML file.
            split: Split key in ``data.yaml`` (``train`` / ``val`` / ``test``).
            transform: Optional callable applied to each PIL image.
        """
        self.root = Path(root)
        self.split = split.lower()
        self.transform = transform
        yaml_path = _yolo_data_yaml_path(self.root)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"YOLO data YAML not found: {yaml_path}")
        payload = yaml.safe_load(yaml_path.read_text())
        if not isinstance(payload, dict):
            raise ValueError(f"YOLO data YAML must be a mapping: {yaml_path}")
        split_path = _resolve_yolo_split_path(yaml_path, payload, self.split)
        self.samples = _collect_yolo_image_paths(split_path)
        if not self.samples:
            raise RuntimeError(f"No YOLO images found for split {self.split!r}")

    def __len__(self) -> int:
        """Number of images in the split."""
        return len(self.samples)

    def __getitem__(self, index: int):
        """Return ``(image_tensor_or_pil, dummy_label)``."""
        image = Image.open(self.samples[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, 0


def infer_num_classes(dataset: Dataset) -> int:
    """Infer class count from a dataset when possible."""
    if hasattr(dataset, "classes"):
        return len(dataset.classes)
    if hasattr(dataset, "class_to_idx"):
        return len(dataset.class_to_idx)
    # CIFAR100 exposes class list via .classes after construction.
    targets = getattr(dataset, "targets", None)
    if targets is not None:
        return int(max(targets)) + 1
    raise ValueError("Could not infer num_classes from dataset")
