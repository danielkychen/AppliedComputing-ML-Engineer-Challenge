"""Checks for the retention override in ``compose/`` and the script it runs.

The Compose tests read the merged model on the local and the production stack.
The script tests run ``docker/retention/retention.sh`` itself, with stand-ins
on ``PATH`` for ``python`` and ``sleep``, so they need no database or container.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.engine import make_url

from models.db.__main__ import build_parser
from tests.api.compose_helpers import (
    REPO_ROOT,
    render_compose_extra,
    undocumented_extra_variables,
)

_SCRIPT = REPO_ROOT / "docker" / "retention" / "retention.sh"
_PASSWORD_SECRET = "/run/secrets/postgres_password"

both_stacks = pytest.mark.parametrize("prod", [False, True], ids=["local", "prod"])


# --- Compose files ---------------------------------------------------------


def _retention(*, prod: bool) -> dict[str, Any]:
    """Return the merged ``retention`` service of one stack."""
    return render_compose_extra("retention", prod=prod)["services"]["retention"]


@pytest.mark.parametrize("name", ["retention", "retention.prod"])
def test_every_variable_is_documented(name: str) -> None:
    assert undocumented_extra_variables(name) == []


@both_stacks
def test_service_is_hardened(prod: bool) -> None:
    """Both stacks follow the production rules."""
    service = _retention(prod=prod)
    assert service["restart"] == ("always" if prod else "unless-stopped")
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert "cap_add" not in service
    assert service["security_opt"] == ["no-new-privileges:true"]
    # The image's own user, which isn't root.
    assert "user" not in service
    assert service["init"] is True
    assert set(service["logging"]["options"]) == {"max-size", "max-file"}
    limits = service["deploy"]["resources"]["limits"]
    assert float(limits["cpus"]) > 0
    assert int(limits["memory"]) > 0
    assert limits["pids"] > 0
    assert service["healthcheck"]["test"][-1] == "health"
    assert "ports" not in service
    assert "volumes" not in service
    assert set(service["networks"]) == {"backend"}


@both_stacks
def test_runs_the_api_image_after_the_schema_exists(prod: bool) -> None:
    services = render_compose_extra("retention", prod=prod)["services"]
    assert services["retention"]["build"] == services["ml-api"]["build"]
    conditions = {
        name: dependency["condition"]
        for name, dependency in services["retention"]["depends_on"].items()
    }
    assert conditions == {"postgres": "service_healthy", "ml-api": "service_healthy"}


@both_stacks
def test_window_has_no_default(prod: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blank reaches the script, which then refuses to start."""
    monkeypatch.delenv("PREDICTION_RETENTION_DAYS", raising=False)
    environment = _retention(prod=prod)["environment"]
    assert environment["PREDICTION_RETENTION_DAYS"] == ""
    monkeypatch.setenv("PREDICTION_RETENTION_DAYS", "90")
    environment = _retention(prod=prod)["environment"]
    assert environment["PREDICTION_RETENTION_DAYS"] == "90"


def test_local_stack_connects_as_the_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_PASSWORD", "local-password")
    services = render_compose_extra("retention")["services"]
    url = make_url(services["retention"]["environment"]["DATABASE_URL"])
    owner = services["postgres"]["environment"]
    assert (url.host, url.username, url.password, url.database) == (
        "postgres",
        owner["POSTGRES_USER"],
        "local-password",
        owner["POSTGRES_DB"],
    )
    assert "secrets" not in services["retention"]


def test_production_connects_as_the_owner_through_the_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a password left in the shell or ``.env`` stays out of the container."""
    monkeypatch.setenv("POSTGRES_PASSWORD", "left-in-dotenv")
    services = render_compose_extra("retention", prod=True)["services"]
    retention, migrate = services["retention"], services["migrate"]
    for variable in ("DATABASE_URL", "DATABASE_PASSWORD_FILE"):
        assert retention["environment"][variable] == migrate["environment"][variable]
    assert "left-in-dotenv" not in str(retention)
    assert [secret["target"] for secret in retention["secrets"]] == [_PASSWORD_SECRET]


# --- retention.sh ----------------------------------------------------------

# Logs its arguments, then exits with the next code in EXIT_CODES, or its last.
_PYTHON_STUB = """\
#!/bin/bash
printf '%s\\n' "$*" >>"$STUB_LOG.python"
codes=($EXIT_CODES)
calls=$(wc -l <"$STUB_LOG.python")
((calls < ${#codes[@]})) || calls=${#codes[@]}
exit "${codes[calls - 1]}"
"""
# Skips the first FAST_SLEEPS waits.
_SLEEP_STUB = """\
#!/bin/bash
printf '%s\\n' "$*" >>"$STUB_LOG.sleep"
(($(wc -l <"$STUB_LOG.sleep") <= FAST_SLEEPS)) || exec /bin/sleep "$1"
"""


class ScriptRunner:
    """Runs ``retention.sh`` against stand-ins, in a throwaway directory.

    Attributes:
        env: Environment for the script; tests change it.
        last_success: File that marks a successful run.
    """

    def __init__(self, root: Path) -> None:
        """Create the stand-ins and a valid default environment.

        Args:
            root: Empty directory to work in.
        """
        self._root = root
        for name, body in (("python", _PYTHON_STUB), ("sleep", _SLEEP_STUB)):
            stub = root / name
            stub.write_text(body)
            stub.chmod(0o755)
        self.last_success = root / "last-success"
        self.env = {
            "PATH": f"{root}{os.pathsep}{os.environ['PATH']}",
            "TMPDIR": str(root),
            "STUB_LOG": str(root / "calls"),
            "EXIT_CODES": "0",
            "FAST_SLEEPS": "0",
            "PREDICTION_RETENTION_DAYS": "90",
            "PREDICTION_RETENTION_INTERVAL_SECONDS": "3600",
        }

    def run(self, command: str) -> subprocess.CompletedProcess[str]:
        """Run one script command to its end."""
        return subprocess.run(
            ["bash", str(_SCRIPT), command],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def run_schedule(self, until: Callable[[], bool]) -> tuple[int, str, float]:
        """Run ``schedule`` until a condition holds, then stop it with SIGTERM.

        Args:
            until: Condition to wait for, for at most 10 seconds.

        Returns:
            The exit code, the log and how many seconds the stop took.
        """
        log = self._root / "schedule.log"
        with log.open("w") as stream:
            process = subprocess.Popen(
                ["bash", str(_SCRIPT), "schedule"],
                env=self.env,
                stderr=stream,
                start_new_session=True,
            )
        try:
            deadline = time.monotonic() + 10
            while not until():
                assert time.monotonic() < deadline, log.read_text()
                time.sleep(0.02)
            stopping = time.monotonic()
            process.terminate()
            code = process.wait(timeout=10)
            return code, log.read_text(), time.monotonic() - stopping
        finally:
            # In a container the script's children end with it; here they don't.
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()

    def calls(self, name: str) -> list[str]:
        """Return the arguments of each call to a stand-in."""
        log = self._root / f"calls.{name}"
        return log.read_text().splitlines() if log.exists() else []

    def finish_run(self, age_seconds: int) -> None:
        """Pretend that a run succeeded ``age_seconds`` ago."""
        finished = time.time() - age_seconds
        self.last_success.touch()
        os.utime(self.last_success, (finished, finished))


@pytest.fixture
def runner(tmp_path: Path) -> ScriptRunner:
    """Return a script runner, or skip where the script can't run."""
    if shutil.which("bash") is None:
        pytest.skip("bash not found")
    return ScriptRunner(tmp_path)


def test_schedule_prunes_at_start_and_then_every_interval(
    runner: ScriptRunner,
) -> None:
    runner.env["FAST_SLEEPS"] = "1"
    code, log, _ = runner.run_schedule(lambda: len(runner.calls("sleep")) == 2)
    assert code == 0
    assert "ERROR" not in log
    assert runner.calls("sleep") == ["3600", "3600"]
    first, second = runner.calls("python")
    assert first == second
    # The real parser takes the command that the script runs.
    module, *argv = first.removeprefix("-m ").split()
    assert module == "models.db"
    args = build_parser().parse_args(argv)
    assert (args.task, args.days, args.dry_run) == ("prune-predictions", 90, False)
    assert runner.run("health").returncode == 0


def test_failed_run_is_logged_unhealthy_and_tried_again(runner: ScriptRunner) -> None:
    runner.env |= {"EXIT_CODES": "0 1", "FAST_SLEEPS": "1"}
    code, log, _ = runner.run_schedule(lambda: len(runner.calls("sleep")) == 2)
    assert code == 0
    assert "ERROR: the run failed; trying again in 3600 s" in log
    health = runner.run("health")
    assert health.returncode != 0
    assert "the last run failed" in health.stderr

    # The next run that works makes it healthy again.
    runner.env["EXIT_CODES"] = "0"
    runner.run_schedule(lambda: runner.last_success.exists())
    assert runner.run("health").returncode == 0


@pytest.mark.parametrize("age", [0, 5300])
def test_health_allows_half_an_interval_for_a_slow_run(
    runner: ScriptRunner, age: int
) -> None:
    runner.finish_run(age)
    assert runner.run("health").returncode == 0


def test_health_fails_when_a_run_is_overdue_or_none_has_finished(
    runner: ScriptRunner,
) -> None:
    assert runner.run("health").returncode != 0
    runner.finish_run(5500)
    overdue = runner.run("health")
    assert overdue.returncode != 0
    assert "the last successful run was" in overdue.stderr


@pytest.mark.parametrize("busy", ["pruning", "waiting"])
def test_schedule_stops_at_once(runner: ScriptRunner, busy: str) -> None:
    if busy == "pruning":
        (Path(runner.env["TMPDIR"]) / "python").write_text(
            '#!/bin/bash\necho >>"$STUB_LOG.python"\nexec /bin/sleep 60\n'
        )
    stub = "python" if busy == "pruning" else "sleep"
    code, log, seconds = runner.run_schedule(lambda: bool(runner.calls(stub)))
    assert code == 0
    assert "stopping" in log
    assert seconds < 5


@pytest.mark.parametrize("window", [{}, {"PREDICTION_RETENTION_DAYS": ""}])
def test_missing_window_stops_before_anything_runs(
    runner: ScriptRunner, window: dict[str, str]
) -> None:
    del runner.env["PREDICTION_RETENTION_DAYS"]
    runner.env |= window
    result = runner.run("schedule")
    assert result.returncode != 0
    assert "set PREDICTION_RETENTION_DAYS" in result.stderr
    assert runner.calls("python") == []


def test_refused_window_stops_the_service(runner: ScriptRunner) -> None:
    """The command checks the days; a bad value isn't tried again and again."""
    runner.env |= {"EXIT_CODES": "2", "PREDICTION_RETENTION_DAYS": "-30 --dry-run"}
    result = runner.run("schedule")
    assert result.returncode != 0
    assert "PREDICTION_RETENTION_DAYS was refused" in result.stderr
    assert runner.calls("sleep") == []
    assert not runner.last_success.exists()


@pytest.mark.parametrize(
    "value", ["", "0", "59", "-60", "1.5", "1d", "060", " 60", "999999999", "a[0]"]
)
def test_bad_interval_stops_before_anything_runs(
    runner: ScriptRunner, value: str
) -> None:
    runner.env["PREDICTION_RETENTION_INTERVAL_SECONDS"] = value
    result = runner.run("schedule")
    assert result.returncode != 0
    assert "PREDICTION_RETENTION_INTERVAL_SECONDS must be" in result.stderr
    assert runner.calls("python") == []
