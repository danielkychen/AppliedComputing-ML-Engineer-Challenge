"""Checks for published images: ``compose/images.yml`` and the release workflow.

The override is rendered on the production stack, where it has to replace every
build. The workflow tests keep its image list in step with the override, and
hold it to the rules that make a published image trustworthy.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.api.compose_helpers import (
    COMPOSE_FILE,
    ENV_EXAMPLE,
    PROD_COMPOSE_FILE,
    REPO_ROOT,
    compose_extra,
    docker_compose,
    render_compose_extra,
    undocumented_extra_variables,
)

_REGISTRY = "ghcr.io/danielkychen/appliedcomputing-ml-engineer-challenge"
_TAG = "0123456789abcdef0123456789abcdef01234567"
_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"
# Which published image each service runs.
_IMAGES = {
    "gateway": "gateway",
    "ml-api": "ml-api",
    "worker": "worker",
    "migrate": "ml-api",
}


@pytest.fixture
def services(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    """Return the production services with the override, monitoring included."""
    monkeypatch.delenv("IMAGE_REGISTRY", raising=False)
    monkeypatch.setenv("IMAGE_TAG", _TAG)
    model = render_compose_extra("images", prod=True, profiles=("monitoring",))
    return model["services"]


@pytest.fixture(scope="module")
def workflow() -> dict[str, Any]:
    """Return the parsed release workflow."""
    return yaml.safe_load(_WORKFLOW.read_text())


def _steps(job: dict[str, Any], action: str) -> list[dict[str, Any]]:
    """Return a job's steps that use ``action``, at any version."""
    return [
        step for step in job["steps"] if step.get("uses", "").startswith(f"{action}@")
    ]


def _validate(*stack: Path) -> subprocess.CompletedProcess[str]:
    """Run ``docker compose config`` for the ``stack`` files plus the override."""
    args = ["--env-file", str(ENV_EXAMPLE)]
    for file in (*stack, compose_extra("images")):
        args += ["-f", str(file)]
    return docker_compose(*args, "config", "--quiet")


def test_every_variable_is_documented() -> None:
    assert undocumented_extra_variables("images") == []


def test_production_builds_nothing(services: dict[str, dict[str, Any]]) -> None:
    for name, service in services.items():
        assert "build" not in service, name
        assert service["image"], name


def test_services_run_the_published_images(
    services: dict[str, dict[str, Any]],
) -> None:
    for name, image in _IMAGES.items():
        assert services[name]["image"] == f"{_REGISTRY}/{image}:{_TAG}", name


def test_registry_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMAGE_TAG", "v1.2.0")
    monkeypatch.setenv("IMAGE_REGISTRY", "registry.example.com/ml")
    services = render_compose_extra("images", prod=True)["services"]
    for name, image in _IMAGES.items():
        assert (
            services[name]["image"] == f"registry.example.com/ml/{image}:v1.2.0"
        ), name


@pytest.mark.parametrize("tag", [None, ""], ids=["unset", "blank"])
def test_image_tag_is_required(tag: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    if tag is None:
        monkeypatch.delenv("IMAGE_TAG", raising=False)
    else:
        monkeypatch.setenv("IMAGE_TAG", tag)
    result = _validate(COMPOSE_FILE, PROD_COMPOSE_FILE)
    assert result.returncode != 0
    assert "IMAGE_TAG" in result.stderr
    assert "docs/ops/images.md" in result.stderr


def test_local_stack_refuses_the_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """It fails before any container starts, not with a stray ``migrate``."""
    monkeypatch.setenv("IMAGE_TAG", _TAG)
    result = _validate(COMPOSE_FILE)
    assert result.returncode != 0
    assert '"migrate" refers to undefined secret' in result.stderr


def test_workflow_handles_every_image(workflow: dict[str, Any]) -> None:
    """Every image the override runs is built, scanned and published."""
    images = set(_IMAGES.values())
    build, publish = workflow["jobs"]["build"], workflow["jobs"]["publish"]
    (bake,) = _steps(build, "docker/bake-action")
    assert set(bake["with"]["targets"].split(",")) == images
    scanned = {
        step["with"]["input"] for step in _steps(build, "aquasecurity/trivy-action")
    }
    assert scanned == {f"images/{image}" for image in images}
    assert set(publish["strategy"]["matrix"]["image"]) == images


def test_findings_fail_the_scan(workflow: dict[str, Any]) -> None:
    build = workflow["jobs"]["build"]
    assert build["env"]["TRIVY_EXIT_CODE"] == "1"
    assert build["env"]["TRIVY_SEVERITY"] == "HIGH,CRITICAL"
    assert not any(step.get("continue-on-error") for step in build["steps"])


def test_only_publish_can_write_and_never_for_a_pull_request(
    workflow: dict[str, Any],
) -> None:
    assert workflow["permissions"] == {"contents": "read"}
    build, publish = workflow["jobs"]["build"], workflow["jobs"]["publish"]
    assert "permissions" not in build
    assert publish["permissions"] == {"packages": "write"}
    assert publish["if"] == "${{ github.event_name != 'pull_request' }}"
    # Needing the build job means a failed scan stops the push.
    assert publish["needs"] == "build"
    assert not _steps(build, "docker/login-action")


def test_actions_are_pinned_to_commits() -> None:
    uses = re.findall(r"uses:\s*(.+)", _WORKFLOW.read_text())
    assert uses
    for action in uses:
        assert re.fullmatch(r"\S+@[0-9a-f]{40} # v\d+\.\d+\.\d+", action), action


def test_scripts_interpolate_no_expressions(workflow: dict[str, Any]) -> None:
    """Values reach shell scripts as variables, so none can inject a command."""
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            assert "${{" not in step.get("run", ""), step["name"]
