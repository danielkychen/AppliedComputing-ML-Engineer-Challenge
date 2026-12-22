"""A thin ``docker compose`` wrapper for the end-to-end tests (H4).

The tests drive the Compose CLI through ``subprocess`` rather than a Python
Docker client, so they exercise exactly the commands a person runs and add no
dependency.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"
_PROBE_TIMEOUT_S = 30
_DOWN_TIMEOUT_S = 300
_LOG_TAIL_LINES = 200


def docker_unavailable_reason() -> str | None:
    """Return why the Docker engine or Compose plugin can't be used, if so.

    Returns:
        A skip reason, or ``None`` when ``docker info`` and
        ``docker compose version`` both succeed.
    """
    if shutil.which("docker") is None:
        return "the docker CLI is not installed"
    for command in (["docker", "info"], ["docker", "compose", "version"]):
        try:
            probe = subprocess.run(
                command, capture_output=True, text=True, timeout=_PROBE_TIMEOUT_S
            )
        except subprocess.TimeoutExpired:
            return f"`{' '.join(command)}` timed out"
        if probe.returncode != 0:
            detail = (probe.stderr or probe.stdout).strip().splitlines()
            return f"`{' '.join(command)}` failed: {detail[-1] if detail else ''}"
    return None


@dataclass(frozen=True)
class ComposeProject:
    """One Compose project: a name, its settings and the profiles it enables.

    Build one with :meth:`create`, which writes ``env`` to ``env_file``.
    That file replaces the developer's ``.env`` as Compose's interpolation
    source. The same values also go into the CLI's process environment,
    because Compose lets shell variables win over the env file and a
    developer's shell may export some of them.

    Attributes:
        name: Compose project name; it prefixes containers, networks and
            volumes, so this project never touches another project's state.
        env: Variables ``docker-compose.yml`` interpolates.
        env_file: The written ``env``; keep it to rerun commands by hand.
        profiles: Compose profiles to enable.
    """

    name: str
    env: Mapping[str, str]
    env_file: Path
    profiles: tuple[str, ...] = ()

    @classmethod
    def create(
        cls,
        name: str,
        env: Mapping[str, str],
        *,
        workdir: Path,
        profiles: tuple[str, ...] = (),
    ) -> ComposeProject:
        """Write ``env`` to ``workdir/<name>.env`` and return the project.

        Args:
            name: Compose project name.
            env: Variables ``docker-compose.yml`` interpolates.
            workdir: Directory for the env file.
            profiles: Compose profiles to enable.

        Returns:
            The project.
        """
        env_file = workdir / f"{name}.env"
        env_file.write_text("".join(f"{key}={value}\n" for key, value in env.items()))
        return cls(name=name, env=dict(env), env_file=env_file, profiles=profiles)

    def command(self, *args: str) -> list[str]:
        """Return the full ``docker compose`` command line for ``args``.

        Args:
            args: Compose subcommand and its arguments.

        Returns:
            Argument vector for ``subprocess``.
        """
        base = [
            "docker",
            "compose",
            "--project-name",
            self.name,
            "--project-directory",
            str(REPO_ROOT),
            "--file",
            str(COMPOSE_FILE),
            "--env-file",
            str(self.env_file),
        ]
        for profile in self.profiles:
            base += ["--profile", profile]
        return [*base, *args]

    def run(self, *args: str, timeout_s: float) -> subprocess.CompletedProcess[str]:
        """Run a Compose subcommand and return its captured output.

        Args:
            args: Compose subcommand and its arguments.
            timeout_s: Seconds before the command is killed.

        Returns:
            The finished process.

        Raises:
            subprocess.CalledProcessError: When the command exits non-zero.
            subprocess.TimeoutExpired: When it runs past ``timeout_s``.
        """
        return subprocess.run(
            self.command(*args),
            cwd=REPO_ROOT,
            env={**os.environ, **self.env},
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        )

    def up(self, *services: str, build: bool = False, timeout_s: float) -> None:
        """Start ``services`` (all when empty) and wait until they are healthy.

        Args:
            services: Services to start, with their dependencies.
            build: Build the images first.
            timeout_s: Seconds for the build and the wait together.
        """
        flags = ["--build"] if build else []
        self.run("up", "--detach", "--wait", *flags, *services, timeout_s=timeout_s)

    def down(self) -> None:
        """Remove the project's containers, networks and volumes.

        Images stay, so the next run reuses them and the build cache.
        """
        self.run(
            "down",
            "--volumes",
            "--remove-orphans",
            "--timeout",
            "10",
            timeout_s=_DOWN_TIMEOUT_S,
        )

    def logs(self, *services: str, tail: int = _LOG_TAIL_LINES) -> str:
        """Return recent logs of ``services`` (all when empty), never raising.

        Args:
            services: Services to read.
            tail: Lines per service.

        Returns:
            Combined log text, or the reason the logs could not be read.
        """
        try:
            return self.run(
                "logs", "--no-color", "--tail", str(tail), *services, timeout_s=60
            ).stdout
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            return f"<could not read compose logs: {exc}>"
