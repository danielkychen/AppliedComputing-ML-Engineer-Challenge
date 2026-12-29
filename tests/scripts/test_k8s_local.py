"""Checks for ``make k8s-local`` with a fake command runner."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml

from scripts import k8s_local
from scripts.k8s_local import LocalCluster, LocalClusterError, Runner


class FakeRunner(Runner):
    """Records commands and answers the ones whose output is read."""

    def __init__(self, *, clusters: str = "", models: int = 0) -> None:
        self.clusters = clusters
        self.models = models
        self.commands: list[list[str]] = []
        self.inputs: list[bytes | None] = []
        self.releases: list[dict] = []

    def run(
        self,
        command: Sequence[str],
        *,
        stdin: bytes | None = None,
        capture: bool = False,
    ) -> bytes:
        command = list(command)
        self.commands.append(command)
        self.inputs.append(stdin)
        if command[:3] == ["kind", "get", "clusters"]:
            return self.clusters.encode()
        if command[:2] == ["docker", "compose"]:
            return b"local-dump"
        if command[0] == "helm":
            last = len(command) - 1 - command[::-1].index("-f")
            self.releases.append(yaml.safe_load(Path(command[last + 1]).read_text()))
        if command[-1] == k8s_local._COUNT_MODELS:
            return f"{self.models}\n".encode()
        if "--dry-run=client" in command:
            return b"kind: Secret\n"
        return b""

    def pipe(self, source: Sequence[str], target: Sequence[str]) -> None:
        self.run(source)
        self.run(target)

    def find(self, *words: str) -> list[list[str]]:
        return [c for c in self.commands if all(w in c for w in words)]


@pytest.fixture
def bundles(tmp_path: Path) -> Path:
    bundle = tmp_path / "models" / "model" / "1"
    bundle.mkdir(parents=True)
    (bundle / "metadata.json").write_text("{}")
    return tmp_path / "models"


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(k8s_local, "DEFAULT_CATALOG_DUMP", tmp_path / "missing.dump")
    monkeypatch.setattr(
        k8s_local,
        "secret_files",
        lambda env: {name: tmp_path / name for name in k8s_local.SECRET_FILES},
    )


def test_fresh_cluster_is_built_and_seeded(bundles: Path) -> None:
    runner = FakeRunner()
    env = {"SERVING_MODELS_HOST_DIR": str(bundles), "SERVING_VERSION_PINS": "model=1"}
    k8s_local.bring_up(LocalCluster("demo", runner), env, None)

    assert runner.find("kind", "create", "demo")
    for command in runner.commands:
        if command[0] == "kubectl":
            assert command[1:3] == ["--context", "kind-demo"]
        if command[0] == "helm":
            assert command[command.index("--kube-context") + 1] == "kind-demo"

    (create,) = runner.find("create", "secret")
    files = [arg.split("=")[1] for arg in create if arg.startswith("--from-file=")]
    assert files == list(k8s_local.SECRET_FILES)

    restore = runner.commands.index(runner.find(k8s_local._RESTORE)[0])
    assert runner.inputs[restore] == b"local-dump"
    first, second = runner.releases
    assert first["config"] == {"SERVING_VERSION_PINS": "model=1"}
    assert first["image"]["tag"] == second["image"]["tag"]
    assert first["bundles"]["revision"] != second["bundles"]["revision"]
    upgrades = [i for i, c in enumerate(runner.commands) if c[0] == "helm"]
    assert upgrades[0] < restore < upgrades[1]
    assert "rollout" in runner.commands[-1]


def test_existing_cluster_keeps_its_catalog(bundles: Path) -> None:
    runner = FakeRunner(clusters="demo\n", models=3)
    k8s_local.bring_up(
        LocalCluster("demo", runner), {"SERVING_MODELS_HOST_DIR": str(bundles)}, None
    )
    assert not runner.find("kind", "create")
    assert not runner.find("docker", "compose")
    assert not runner.find(k8s_local._RESTORE)


def test_given_catalog_dump_is_used(bundles: Path, tmp_path: Path) -> None:
    dump = tmp_path / "catalog.dump"
    dump.write_bytes(b"given")
    runner = FakeRunner()
    k8s_local.bring_up(
        LocalCluster("demo", runner), {"SERVING_MODELS_HOST_DIR": str(bundles)}, dump
    )
    assert b"given" in runner.inputs
    assert not runner.find("docker", "compose")


def test_missing_bundles_stop_early(tmp_path: Path) -> None:
    runner = FakeRunner()
    with pytest.raises(LocalClusterError, match="No serving bundles"):
        k8s_local.bring_up(
            LocalCluster("demo", runner),
            {"SERVING_MODELS_HOST_DIR": str(tmp_path)},
            None,
        )
    assert runner.commands == []


def test_missing_catalog_dump_stops_before_the_cluster(
    bundles: Path, tmp_path: Path
) -> None:
    runner = FakeRunner()
    with pytest.raises(LocalClusterError, match="Catalog dump not found"):
        k8s_local.bring_up(
            LocalCluster("demo", runner),
            {"SERVING_MODELS_HOST_DIR": str(bundles)},
            tmp_path / "nope.dump",
        )
    assert not runner.find("kind", "create")


def test_loader_pod_is_removed_after_a_failure(bundles: Path) -> None:
    class Failing(FakeRunner):
        def pipe(self, source: Sequence[str], target: Sequence[str]) -> None:
            raise LocalClusterError("copy failed")

    runner = Failing()
    with pytest.raises(LocalClusterError):
        LocalCluster("demo", runner).copy_bundles(bundles)
    assert runner.commands[-1][5:8] == ["delete", "pod", k8s_local.LOADER_POD]


def test_bundle_swap_replaces_old_bundles(tmp_path: Path) -> None:
    volume = tmp_path / "volume"
    (volume / "old" / "1").mkdir(parents=True)
    (volume / ".incoming" / "new" / "2").mkdir(parents=True)
    subprocess.run(
        ["sh", "-c", k8s_local._SWAP.replace("/bundles", str(volume))], check=True
    )
    assert [p.name for p in volume.iterdir()] == ["new"]


def test_names_match_the_chart_values() -> None:
    kind = yaml.safe_load(k8s_local.KIND_VALUES.read_text())
    values = yaml.safe_load((k8s_local.CHART / "values.yaml").read_text())
    assert kind["bundles"]["volume"]["claimName"] == k8s_local.BUNDLES_CLAIM
    assert values["secrets"]["name"] == k8s_local.SECRET_NAME
    keys = {e["key"] for e in values["secrets"].values() if isinstance(e, dict)}
    assert keys == set(k8s_local.SECRET_FILES)
    json.dumps(k8s_local.loader_pod())


def test_secret_files_follow_secrets_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.undo()
    monkeypatch.setattr(k8s_local.make_secrets, "main", lambda argv: 0)
    files = k8s_local.secret_files({"SECRETS_DIR": str(tmp_path)})
    assert files == {name: tmp_path / name for name in k8s_local.SECRET_FILES}


def test_main_names_missing_tools(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(k8s_local.shutil, "which", lambda tool: None)
    assert k8s_local.main([]) == 1
    assert "kind" in capsys.readouterr().err


def test_runner_reports_failures() -> None:
    with pytest.raises(LocalClusterError, match="exit code"):
        Runner().run(["false"])
    Runner().pipe(["true"], ["cat"])
    with pytest.raises(LocalClusterError):
        Runner().pipe(["false"], ["cat"])


def test_make_target_passes_its_options() -> None:
    if shutil.which("make") is None:
        pytest.skip("make not found")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"MAKEFLAGS", "MFLAGS", "K8S_CLUSTER", "K8S_CATALOG_DUMP"}
    }
    result = subprocess.run(
        ["make", "--no-print-directory", "-n", "k8s-local", "K8S_CATALOG_DUMP=c.dump"],
        cwd=k8s_local.REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == (
        'uv run python -m scripts.k8s_local --cluster "ml-api" --catalog-dump "c.dump"'
    )
