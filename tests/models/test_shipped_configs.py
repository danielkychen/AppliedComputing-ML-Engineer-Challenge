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


@pytest.mark.parametrize(
    ("stage", "path"),
    _job_yaml_paths(),
    ids=[f"{stage}:{path.name}" for stage, path in _job_yaml_paths()],
)
def test_shipped_job_yaml_loads(
    stage: str, path: Path, seeded_catalog: dict[str, str]
) -> None:
    assert seeded_catalog
    loader = _JOB_LOADERS[stage]
    config = loader(path)
    assert config.source_path is not None
    assert Path(config.source_path).resolve() == path.resolve()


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


@pytest.mark.parametrize(
    "path",
    sorted((_CONFIGS / "database.yml", _CONFIGS / "mlflow.yml")),
    ids=["database.yml", "mlflow.yml"],
)
def test_shipped_settings_yaml_parses(path: Path) -> None:
    payload = yaml.safe_load(path.read_text())
    assert isinstance(payload, dict)


def test_unknown_key_in_train_yaml_fails_ci_contract(
    tmp_path: Path, seeded_catalog: dict[str, str]
) -> None:
    """Acceptance lock: an unknown train YAML key must raise at load time."""
    assert seeded_catalog
    source = _CONFIGS / "train" / "resnet50_cifar100.yml"
    payload = yaml.safe_load(source.read_text())
    payload["data"]["typo_extra"] = True
    path = tmp_path / "bad_train.yml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="Unknown config key"):
        load_train_config(path)
