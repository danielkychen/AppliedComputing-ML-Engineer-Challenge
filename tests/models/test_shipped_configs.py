"""Load every shipped job YAML under ``configs/`` against a seeded catalog.

CI uses this suite so an unknown key or broken ``dataset_id`` pin fails before
merge. Dataset roots are stubbed under the SQLite catalog fixture so CI does
not need a full ``make download_all_datasets`` beforehand.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from models.data.transforms import list_transform_recipes, resolve_recipe_version
from models.optimization.config import load_optimize_config
from models.similarity.config import load_similarity_config
from models.training.config import load_train_config
from models.validation.ab_config import load_ab_test_config
from models.validation.config import load_validate_config
from models.validation.drift_config import load_drift_config
from models.validation.regression_config import load_regression_config

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS = _REPO_ROOT / "configs"

_JOB_LOADERS = {
    "train": load_train_config,
    "optimize": load_optimize_config,
    "validate": load_validate_config,
    "ab_test": load_ab_test_config,
    "drift": load_drift_config,
    "regression": load_regression_config,
    "similarity": load_similarity_config,
}


def _job_yaml_paths() -> list[tuple[str, Path]]:
    paths: list[tuple[str, Path]] = []
    for stage, _loader in _JOB_LOADERS.items():
        directory = _CONFIGS / stage
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.yml")):
            paths.append((stage, path))
    return paths


_JOB_YAML_PATHS = _job_yaml_paths()
_JOB_YAML_IDS = [f"{stage}:{path.name}" for stage, path in _JOB_YAML_PATHS]


@pytest.mark.parametrize(("stage", "path"), _JOB_YAML_PATHS, ids=_JOB_YAML_IDS)
def test_shipped_job_yaml_loads(
    stage: str, path: Path, seeded_catalog: dict[str, str]
) -> None:
    assert seeded_catalog
    loader = _JOB_LOADERS[stage]
    config = loader(path)
    assert config.source_path is not None
    assert Path(config.source_path).resolve() == path.resolve()


@pytest.mark.parametrize(("stage", "path"), _JOB_YAML_PATHS, ids=_JOB_YAML_IDS)
def test_shipped_job_yaml_rejects_unknown_key(
    stage: str, path: Path, tmp_path: Path, seeded_catalog: dict[str, str]
) -> None:
    """Acceptance lock: unknown keys on every shipped job YAML fail at load."""
    assert seeded_catalog
    payload = yaml.safe_load(path.read_text())
    assert isinstance(payload, dict)
    payload["typo_extra"] = True
    bad_path = tmp_path / path.name
    bad_path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="Unknown config key"):
        _JOB_LOADERS[stage](bad_path)


def test_each_shipped_model_has_validation_job_configs() -> None:
    """D1: every Part 1 model ships validate, A/B, drift, and regression YAML."""
    expected = {
        "validate": (
            "efficientnet_b0_tiny_imagenet.yml",
            "resnet50_cifar100.yml",
            "yolov8n.yml",
        ),
        "ab_test": (
            "efficientnet_b0_tiny_imagenet.yml",
            "resnet50_cifar100.yml",
            "yolov8n.yml",
        ),
        "drift": (
            "efficientnet_b0_tiny_imagenet.yml",
            "resnet50_cifar100.yml",
            "yolov8n.yml",
        ),
        "regression": (
            "efficientnet_b0_tiny_imagenet.yml",
            "resnet50_cifar100.yml",
            "yolov8n.yml",
        ),
    }
    for stage, names in expected.items():
        present = {path.name for path in (_CONFIGS / stage).glob("*.yml")}
        missing = [name for name in names if name not in present]
        assert not missing, f"{stage} missing {missing}"


def test_shipped_transform_recipes_resolve() -> None:
    recipes = list_transform_recipes()
    assert recipes
    for (name, version), path in recipes.items():
        resolved = resolve_recipe_version(name, version)
        assert resolved == path
        assert path.is_file()
        raw = yaml.safe_load(path.read_text())
        assert raw["name"] == name
        assert str(raw["version"]) == str(version)
    imagenet_v2 = resolve_recipe_version("imagenet_classify", "2")
    cifar_v2 = resolve_recipe_version("cifar100_classify", "2")
    assert imagenet_v2.name == "imagenet_classify_v2.yml"
    assert cifar_v2.name == "cifar100_classify_v2.yml"


@pytest.mark.parametrize(
    "path",
    sorted((_CONFIGS / "database.yml", _CONFIGS / "mlflow.yml")),
    ids=["database.yml", "mlflow.yml"],
)
def test_shipped_settings_yaml_parses(path: Path) -> None:
    payload = yaml.safe_load(path.read_text())
    assert isinstance(payload, dict)
