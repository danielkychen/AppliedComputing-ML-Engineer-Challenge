"""Checks for the backup overrides in ``compose/`` and the scripts they run.

The Compose tests read the merged model on the local and the production stack.
The script tests run ``docker/backup/backup.sh`` and ``upload.sh`` themselves,
with stand-ins on ``PATH`` for the Postgres tools and rclone, so they need no
database, container or network.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from sqlmodel import SQLModel

import models.db.tables  # noqa: F401  (registers the catalog tables)
from tests.api.compose_helpers import (
    REPO_ROOT,
    docker_compose,
    render_compose_extra,
    undocumented_extra_variables,
)

_BACKUP_SCRIPT = REPO_ROOT / "docker" / "backup" / "backup.sh"
_UPLOAD_SCRIPT = REPO_ROOT / "docker" / "backup" / "upload.sh"
_PASSWORD_SECRET = "/run/secrets/postgres_password"

both_stacks = pytest.mark.parametrize("prod", [False, True], ids=["local", "prod"])
both_overrides = pytest.mark.parametrize("name", ["backup", "backup-upload"])


# --- Compose files ---------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["backup", "backup.prod", "backup-upload", "backup-upload.prod"]
)
def test_every_variable_is_documented(name: str) -> None:
    assert undocumented_extra_variables(name) == []


@both_stacks
@both_overrides
def test_service_is_hardened(name: str, prod: bool) -> None:
    """Both stacks follow the production rules; each service has its own name."""
    service = render_compose_extra(name, prod=prod)["services"][name]
    assert service["restart"] == ("always" if prod else "unless-stopped")
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert "cap_add" not in service
    assert service["security_opt"] == ["no-new-privileges:true"]
    assert service["user"] not in {"root", "0"}
    assert service["init"] is True
    assert set(service["logging"]["options"]) == {"max-size", "max-file"}
    limits = service["deploy"]["resources"]["limits"]
    assert float(limits["cpus"]) > 0
    assert int(limits["memory"]) > 0
    assert limits["pids"] > 0
    assert service["healthcheck"]["test"][-1] == "health"
    assert "ports" not in service
    assert re.search(r":\d+(\.\d+)*$", service["image"])
    assert [volume["type"] for volume in service["volumes"]] == ["volume"]
    assert [volume["source"] for volume in service["volumes"]] == ["backups"]


@both_stacks
def test_dump_client_matches_the_server(prod: bool) -> None:
    services = render_compose_extra("backup", prod=prod)["services"]
    assert services["backup"]["image"] == services["postgres"]["image"]


@both_stacks
def test_backup_connects_as_the_owner_on_backend_only(prod: bool) -> None:
    services = render_compose_extra("backup", prod=prod)["services"]
    backup = services["backup"]
    assert set(backup["networks"]) == {"backend"}
    owner = services["postgres"]["environment"]
    assert backup["environment"]["PGHOST"] == "postgres"
    assert backup["environment"]["PGUSER"] == owner["POSTGRES_USER"]
    assert backup["environment"]["PGDATABASE"] == owner["POSTGRES_DB"]


def test_local_password_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_PASSWORD", "local-password")
    services = render_compose_extra("backup")["services"]
    assert services["backup"]["environment"]["PGPASSWORD"] == "local-password"
    assert services["postgres"]["environment"]["POSTGRES_PASSWORD"] == "local-password"
    assert "secrets" not in services["backup"]


def test_production_password_comes_from_the_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a password left in the shell or ``.env`` stays out of the container."""
    monkeypatch.setenv("POSTGRES_PASSWORD", "left-in-dotenv")
    backup = render_compose_extra("backup", prod=True)["services"]["backup"]
    assert "PGPASSWORD" not in backup["environment"]
    assert "left-in-dotenv" not in str(backup)
    assert backup["environment"]["POSTGRES_PASSWORD_FILE"] == _PASSWORD_SECRET
    assert [secret["target"] for secret in backup["secrets"]] == [_PASSWORD_SECRET]


@both_stacks
def test_upload_is_off_by_default(prod: bool) -> None:
    """Local backups need neither the service nor an rclone config file."""
    model = render_compose_extra("backup", prod=prod, profiles=("*",))
    assert "backup-upload" not in model["services"]
    assert "rclone_conf" not in model.get("secrets", {})


@both_stacks
def test_upload_can_reach_storage_but_not_the_database(prod: bool) -> None:
    model = render_compose_extra("backup-upload", prod=prod)
    upload = model["services"]["backup-upload"]
    assert set(upload["networks"]) == {"frontend"}
    assert not model["networks"]["frontend"].get("internal")
    assert upload["volumes"][0]["read_only"] is True
    assert [secret["source"] for secret in upload["secrets"]] == ["rclone_conf"]
    assert not any(key.startswith(("PG", "POSTGRES")) for key in upload["environment"])


def _make_dry_run(*args: str) -> subprocess.CompletedProcess[str]:
    """Run ``make -n`` with ``args``, without the caller's own settings."""
    if shutil.which("make") is None:
        pytest.skip("make not found")
    ignored = {"COMPOSE_EXTRAS", "PROD_PROJECT", "STACK", "MAKEFLAGS", "MFLAGS"}
    return subprocess.run(
        ["make", "--no-print-directory", "-n", *args],
        cwd=REPO_ROOT,
        env={key: value for key, value in os.environ.items() if key not in ignored},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("command", ["now", "verify"])
@pytest.mark.parametrize(
    ("args", "files"),
    [
        ((), "-f docker-compose.yml -f compose/backup.yml"),
        (
            ("STACK=prod",),
            "-p ml-prod -f docker-compose.yml -f docker-compose.prod.yml "
            "-f compose/backup.yml -f compose/backup.prod.yml",
        ),
    ],
    ids=["local", "prod"],
)
def test_make_targets_select_the_stack(
    command: str, args: tuple[str, ...], files: str
) -> None:
    result = _make_dry_run(f"backup-{command}", *args)
    assert result.stdout.strip() == (
        f"docker compose {files} exec -T backup bash /usr/local/bin/backup.sh {command}"
    )


def test_make_targets_refuse_an_unknown_stack() -> None:
    result = _make_dry_run("backup-now", "STACK=production")
    assert result.returncode != 0
    assert "STACK must be local or prod" in result.stderr


@both_stacks
def test_overrides_combine(prod: bool) -> None:
    """``COMPOSE_EXTRAS=backup,backup-upload`` renders with one shared volume."""
    target = "prod-up" if prod else "api-up"
    command = _make_dry_run(target, "COMPOSE_EXTRAS=backup,backup-upload").stdout
    files = command.split(" up ", 1)[0].split()[2:]
    result = docker_compose(
        "--env-file", ".env.example", *files, "config", "--services"
    )
    assert result.returncode == 0, result.stderr
    assert {"backup", "backup-upload"} <= set(result.stdout.split())


# --- backup.sh -------------------------------------------------------------

_LISTING = """\
;
; Archive created at 2026-12-29 12:00:00 UTC
;
215; 1259 16389 TABLE public {table} mlops
3400; 0 16389 TABLE DATA public {table} mlops
"""
# Each stand-in logs its name, PGDATABASE and arguments, then fails if
# FAIL_<name> is set.
_STUB_HEADER = """\
#!/usr/bin/env bash
printf '%s|%s|%s\\n' "${0##*/}" "${PGDATABASE:-}" "$*" >>"$STUB_LOG"
fail=FAIL_${0##*/}
"""
_STUBS = {
    "pg_dump": """\
env >"$STUB_LOG.env"
[[ -z ${PGPASSFILE:-} ]] || cp "$PGPASSFILE" "$STUB_LOG.pgpass"
for arg in "$@"; do
  [[ $arg == --file=* ]] || continue
  echo archive >"${arg#--file=}"
  touch --date="${DUMP_DATE:-now}" "${arg#--file=}"
done
[[ -z ${!fail:-} ]] || { echo "pg_dump: error: no connection" >&2; exit 1; }
""",
    "pg_restore": """\
if [[ $1 == --list ]]; then
  [[ -z ${FAIL_list:-} ]] || exit 1
  cat "$STUB_LISTING"
else
  [[ -z ${!fail:-} ]] || exit 1
fi
""",
    "psql": """\
[[ -z ${!fail:-} ]] || exit 1
awk '$4 == "TABLE" && $5 != "DATA" { print $6 }' "$STUB_LISTING"
""",
    "createdb": "[[ -z ${!fail:-} ]] || exit 1\n",
    # Fails from the call number in FAIL_dropdb on.
    "dropdb": """\
calls=$(grep -c '^dropdb' "$STUB_LOG")
[[ -z ${!fail:-} ]] || ((calls < ${!fail})) || exit 1
""",
    # Skips the first FAST_SLEEPS waits.
    "sleep": """\
calls=$(grep -c '^sleep' "$STUB_LOG")
((calls <= ${FAST_SLEEPS:-0})) || PATH=/usr/bin:/bin exec sleep "$1"
""",
    "rclone": "[[ -z ${!fail:-} ]] || exit 1\n",
}
_LIVE_DB = "live_catalog"
_SCRATCH_DB = "backup_verify"


def _expected_tables() -> set[str]:
    return set(SQLModel.metadata.tables) | {"alembic_version"}


class ScriptRunner:
    """Runs a backup script against stand-ins, in a throwaway directory.

    Attributes:
        dumps: The directory standing in for the ``backups`` volume.
        env: Environment for the script; tests change it.
        listing: File that the ``pg_restore --list`` stand-in prints.
    """

    def __init__(self, root: Path) -> None:
        """Create the stand-ins and a valid default environment.

        Args:
            root: Empty directory to work in.
        """
        self.dumps = root / "dumps"
        self.tmp = root / "tmp"
        self.listing = root / "listing"
        self._log = root / "calls"
        self._bin = root / "bin"
        for directory in (self.dumps, self.tmp, self._bin):
            directory.mkdir()
        self._log.touch()
        self.set_tables(_expected_tables())
        for name, body in _STUBS.items():
            stub = self._bin / name
            stub.write_text(_STUB_HEADER + body)
            stub.chmod(0o755)
        self.env = {
            "PATH": f"{self._bin}{os.pathsep}{os.environ['PATH']}",
            "TMPDIR": str(self.tmp),
            "STUB_LOG": str(self._log),
            "STUB_LISTING": str(self.listing),
            "BACKUP_DIR": str(self.dumps),
            "BACKUP_KEEP": "2",
            "BACKUP_INTERVAL_SECONDS": "3600",
            "BACKUP_UPLOAD_DEST": "offsite:bucket/path",
            "BACKUP_UPLOAD_INTERVAL_SECONDS": "3600",
            "PGHOST": "postgres",
            "PGUSER": "mlops",
            "PGPASSWORD": "local-password",
            "PGDATABASE": _LIVE_DB,
        }

    def set_tables(self, tables: set[str]) -> None:
        """Set the tables that the stand-in dump and database contain."""
        self.listing.write_text(
            "".join(_LISTING.format(table=table) for table in sorted(tables))
        )

    def add_dump(self, stamp: str, age_seconds: int = 0) -> Path:
        """Create a finished dump named after ``stamp`` with the given age."""
        dump = self.dumps / f"catalog-{stamp}.dump"
        dump.write_text("old")
        modified = time.time() - age_seconds
        os.utime(dump, (modified, modified))
        return dump

    def run(
        self, command: str, script: Path = _BACKUP_SCRIPT
    ) -> subprocess.CompletedProcess[str]:
        """Run one script command to its end."""
        return subprocess.run(
            [_shell(script), str(script), command],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def run_schedule(
        self, until: Callable[[], bool], script: Path = _BACKUP_SCRIPT
    ) -> tuple[int, str, float]:
        """Run ``schedule`` until a condition holds, then stop it with SIGTERM.

        Args:
            until: Condition to wait for, for at most 10 seconds.
            script: Script to run.

        Returns:
            The exit code, the log and how many seconds the stop took.
        """
        log = self._log.with_suffix(".schedule")
        with log.open("w") as stream:
            process = subprocess.Popen(
                [_shell(script), str(script), "schedule"],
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

    def calls(self, name: str | None = None) -> list[tuple[str, str, str]]:
        """Return the logged ``(name, PGDATABASE, arguments)`` calls."""
        rows = [row.split("|", 2) for row in self._log.read_text().splitlines()]
        return [(r[0], r[1], r[2]) for r in rows if name in (None, r[0])]

    def recorded(self, suffix: str) -> str:
        """Return what the ``pg_dump`` stand-in saved as ``env`` or ``pgpass``."""
        return Path(f"{self._log}.{suffix}").read_text()

    def names(self) -> list[str]:
        """Return the file names in the volume, except the lock."""
        return sorted(p.name for p in self.dumps.iterdir() if p.name != ".lock")


def _shell(script: Path) -> str:
    return "bash" if script == _BACKUP_SCRIPT else "sh"


@pytest.fixture
def runner(tmp_path: Path) -> ScriptRunner:
    """Return a script runner, or skip where the scripts can't run."""
    if shutil.which("bash") is None or shutil.which("flock") is None:
        pytest.skip("bash or flock (util-linux) not found")
    return ScriptRunner(tmp_path)


def test_script_expects_every_catalog_table() -> None:
    script = _BACKUP_SCRIPT.read_text()
    block = re.search(r"EXPECTED_TABLES=\(([^)]*)\)", script)
    assert block
    assert set(block.group(1).split()) == _expected_tables()


def test_now_checks_the_dump_before_naming_it(runner: ScriptRunner) -> None:
    result = runner.run("now")
    assert result.returncode == 0, result.stderr
    (name,) = runner.names()
    assert re.fullmatch(r"catalog-\d{8}T\d{6}Z\.dump", name)
    assert (runner.dumps / name).stat().st_mode & 0o077 == 0
    dump, check = runner.calls()
    assert dump[:2] == ("pg_dump", _LIVE_DB)
    assert "--format=custom" in dump[2]
    partial = re.search(r"--file=(\S+)", dump[2])
    assert partial
    assert check == ("pg_restore", _LIVE_DB, f"--list {partial.group(1)}")
    assert Path(partial.group(1)).name != name


def test_now_keeps_only_the_newest_dumps(runner: ScriptRunner) -> None:
    for day in range(1, 5):
        runner.add_dump(f"2026010{day}T000000Z")
    (runner.dumps / "notes.txt").write_text("mine")
    (runner.dumps / "catalog-by-hand.dump").write_text("mine")
    result = runner.run("now")
    assert result.returncode == 0, result.stderr
    dumps = [n for n in runner.names() if re.search(r"-\d{8}T", n)]
    assert len(dumps) == 2
    assert dumps[0] == "catalog-20260104T000000Z.dump"
    assert {"notes.txt", "catalog-by-hand.dump"} <= set(runner.names())


def test_dumps_from_before_a_clock_change_count_as_the_oldest(
    runner: ScriptRunner,
) -> None:
    """A dump dated in the future must not outlive or hide the ones after it."""
    future = runner.add_dump("29990101T000000Z", age_seconds=-90000)
    older = runner.add_dump("20260101T000000Z", age_seconds=7200)
    newer = runner.add_dump("20260102T000000Z", age_seconds=5000)
    assert runner.run("verify").returncode == 0
    assert runner.calls("pg_restore")[0][2].endswith(str(newer))

    result = runner.run("now")
    assert result.returncode == 0, result.stderr
    assert not future.exists()
    assert not older.exists()
    assert newer.exists()
    assert len(runner.names()) == 2


def test_schedule_resumes_when_every_dump_is_from_the_future(
    runner: ScriptRunner,
) -> None:
    runner.add_dump("29990101T000000Z", age_seconds=-90000)
    result = runner.run("health")
    assert result.returncode != 0
    assert "from the future" in result.stderr
    runner.run_schedule(lambda: bool(runner.calls("sleep")))
    assert len(runner.calls("pg_dump")) == 1
    assert runner.run("health").returncode == 0


@pytest.mark.parametrize("keep", [1, 2])
def test_new_dump_survives_a_clock_that_moves_back_meanwhile(
    runner: ScriptRunner, keep: int
) -> None:
    runner.env |= {"BACKUP_KEEP": str(keep), "DUMP_DATE": "+1 day"}
    for day in range(1, 4):
        runner.add_dump(f"2026010{day}T000000Z", age_seconds=600 - day)
    result = runner.run("now")
    assert result.returncode == 0, result.stderr
    contents = [(runner.dumps / name).read_text() for name in runner.names()]
    assert sorted(contents) == ["archive\n"] + ["old"] * (keep - 1)


@pytest.mark.parametrize("failure", ["pg_dump", "list", "no tables"])
def test_failed_dump_deletes_nothing(runner: ScriptRunner, failure: str) -> None:
    runner.env["BACKUP_KEEP"] = "1"
    for day in range(1, 4):
        runner.add_dump(f"2026010{day}T000000Z")
    before = runner.names()
    if failure == "no tables":
        runner.set_tables({"unrelated"})
    else:
        runner.env[f"FAIL_{failure}"] = "1"
    result = runner.run("now")
    assert result.returncode != 0
    # Not even the partial file is left behind.
    assert runner.names() == before


@pytest.mark.parametrize("command", ["schedule", "now", "verify", "health"])
@pytest.mark.parametrize("setting", ["BACKUP_KEEP", "BACKUP_INTERVAL_SECONDS"])
@pytest.mark.parametrize(
    "value", ["", "0", "00", "-1", "1.5", "7d", "08", " 7", "999999999", "a[0]"]
)
def test_bad_settings_stop_before_anything_runs(
    runner: ScriptRunner, command: str, setting: str, value: str
) -> None:
    runner.add_dump("20260101T000000Z")
    runner.add_dump("20260102T000000Z")
    runner.add_dump("20260103T000000Z")
    runner.env[setting] = value
    result = runner.run(command)
    assert result.returncode != 0
    assert f"{setting} must be a whole number" in result.stderr
    assert runner.calls() == []
    assert len(runner.names()) == 3


def test_interval_has_a_floor(runner: ScriptRunner) -> None:
    runner.env["BACKUP_INTERVAL_SECONDS"] = "59"
    result = runner.run("now")
    assert result.returncode != 0
    assert "at least 60" in result.stderr


def test_password_file_reaches_libpq_privately(
    runner: ScriptRunner, tmp_path: Path
) -> None:
    secret = tmp_path / "postgres_password"
    secret.write_text("pa:ss\\word\n")
    runner.env["POSTGRES_PASSWORD_FILE"] = str(secret)
    result = runner.run("now")
    assert result.returncode == 0, result.stderr
    # `:` and `\` are escaped, as libpq's password file requires.
    assert runner.recorded("pgpass") == "*:*:*:*:pa\\:ss\\\\word\n"
    assert "PGPASSWORD" not in runner.recorded("env")
    seen = runner.recorded("env") + str(runner.calls()) + result.stdout + result.stderr
    assert "pa:ss" not in seen
    assert "pa\\:ss" not in seen
    assert list(runner.tmp.iterdir()) == []


def test_empty_password_file_is_an_error(runner: ScriptRunner, tmp_path: Path) -> None:
    secret = tmp_path / "postgres_password"
    secret.write_text("\n")
    runner.env["POSTGRES_PASSWORD_FILE"] = str(secret)
    result = runner.run("now")
    assert result.returncode != 0
    assert "is empty" in result.stderr
    assert runner.calls() == []


@pytest.mark.parametrize(
    ("age", "healthy"), [(None, False), (0, True), (5000, True), (5500, False)]
)
def test_health_follows_the_newest_dump(
    runner: ScriptRunner, age: int | None, healthy: bool
) -> None:
    """Unhealthy once the newest dump is one and a half intervals (5,400 s) old."""
    if age is not None:
        runner.add_dump("20260101T000000Z", age_seconds=90000)
        runner.add_dump("20260102T000000Z", age_seconds=age)
    result = runner.run("health")
    assert (result.returncode == 0) is healthy, result.stderr


def test_schedule_dumps_at_once_and_stops_promptly(runner: ScriptRunner) -> None:
    runner.add_dump("20260101T000000Z", age_seconds=4000)
    code, log, stop_seconds = runner.run_schedule(lambda: bool(runner.calls("sleep")))
    assert code == 0
    assert stop_seconds < 2
    assert len(runner.calls("pg_dump")) == 1
    assert "wrote catalog-" in log


def test_schedule_waits_for_the_rest_of_the_interval(runner: ScriptRunner) -> None:
    """A restart neither dumps again nor puts off the next dump."""
    runner.add_dump("20260101T000000Z", age_seconds=600)
    runner.run_schedule(lambda: bool(runner.calls("sleep")))
    assert runner.calls("pg_dump") == []
    assert 2990 <= int(runner.calls("sleep")[0][2]) <= 3000


def test_schedule_retries_a_failed_dump_at_the_next_interval(
    runner: ScriptRunner,
) -> None:
    runner.add_dump("20260101T000000Z", age_seconds=9000)
    runner.env |= {"FAIL_pg_dump": "1", "FAST_SLEEPS": "1"}
    code, log, stop_seconds = runner.run_schedule(
        lambda: len(runner.calls("sleep")) == 2
    )
    assert code == 0
    assert stop_seconds < 2
    assert [call[0] for call in runner.calls()] == ["pg_dump", "sleep"] * 2
    assert {call[2] for call in runner.calls("sleep")} == {"3600"}
    assert log.count("ERROR: the dump failed; older dumps are kept") == 2
    assert runner.names() == ["catalog-20260101T000000Z.dump"]


def _assert_only_scratch_was_touched(runner: ScriptRunner) -> None:
    """Every call names the scratch database, and none can fall back to live."""
    calls = runner.calls()
    assert calls
    for name, default_database, arguments in calls:
        assert default_database == _SCRATCH_DB, name
        assert _SCRATCH_DB in arguments.replace("=", " ").split(), (name, arguments)
        assert _LIVE_DB not in arguments, name
        # With --create, pg_restore would use the database named in the dump.
        assert "--create" not in arguments, name


def test_verify_restores_the_newest_dump_into_scratch(runner: ScriptRunner) -> None:
    runner.add_dump("20260101T000000Z")
    newest = runner.add_dump("20260102T000000Z")
    result = runner.run("verify")
    assert result.returncode == 0, result.stderr
    assert [call[0] for call in runner.calls()] == [
        "dropdb",
        "createdb",
        "pg_restore",
        "psql",
        "dropdb",
    ]
    assert runner.calls("pg_restore")[0][2].endswith(str(newest))
    _assert_only_scratch_was_touched(runner)


@pytest.mark.parametrize("failure", ["createdb", "pg_restore", "psql", "no tables"])
def test_verify_drops_scratch_after_a_failure(
    runner: ScriptRunner, failure: str
) -> None:
    runner.add_dump("20260101T000000Z")
    if failure == "no tables":
        runner.set_tables(_expected_tables() - {"predictions"})
    else:
        runner.env[f"FAIL_{failure}"] = "1"
    result = runner.run("verify")
    assert result.returncode != 0
    if failure == "no tables":
        assert "the restored database has no table: predictions" in result.stderr
    assert runner.calls()[-1][0] == "dropdb"
    assert len(runner.calls("dropdb")) == 2
    _assert_only_scratch_was_touched(runner)


def test_verify_fails_if_scratch_cannot_be_dropped(runner: ScriptRunner) -> None:
    runner.add_dump("20260101T000000Z")
    runner.env["FAIL_dropdb"] = "2"
    result = runner.run("verify")
    assert result.returncode != 0
    assert "could not drop the scratch database" in result.stderr


def test_verify_refuses_a_live_database_with_the_scratch_name(
    runner: ScriptRunner,
) -> None:
    runner.add_dump("20260101T000000Z")
    runner.env["PGDATABASE"] = _SCRATCH_DB
    result = runner.run("verify")
    assert result.returncode != 0
    assert "is the live database" in result.stderr
    assert runner.calls() == []


def test_scratch_name_cannot_come_from_the_environment(runner: ScriptRunner) -> None:
    runner.add_dump("20260101T000000Z")
    runner.env["SCRATCH_DB"] = _LIVE_DB
    assert runner.run("verify").returncode == 0
    _assert_only_scratch_was_touched(runner)


def test_verify_without_a_dump_is_an_error(runner: ScriptRunner) -> None:
    result = runner.run("verify")
    assert result.returncode != 0
    assert "there is no dump to verify" in result.stderr
    assert runner.calls() == []


# --- upload.sh -------------------------------------------------------------


@pytest.mark.parametrize("dest", ["", "bucket/path", "offsite:", ":s3:bucket", "/x"])
def test_upload_refuses_a_bad_destination(runner: ScriptRunner, dest: str) -> None:
    runner.env["BACKUP_UPLOAD_DEST"] = dest
    result = runner.run("schedule", _UPLOAD_SCRIPT)
    assert result.returncode != 0
    assert "BACKUP_UPLOAD_DEST must look like" in result.stderr
    assert runner.calls() == []


@pytest.mark.parametrize("value", ["", "0", "59", "1h", "-60", "060", "9999999999"])
def test_upload_refuses_a_bad_interval(runner: ScriptRunner, value: str) -> None:
    runner.env["BACKUP_UPLOAD_INTERVAL_SECONDS"] = value
    result = runner.run("schedule", _UPLOAD_SCRIPT)
    assert result.returncode != 0
    assert "BACKUP_UPLOAD_INTERVAL_SECONDS must be" in result.stderr
    assert runner.calls() == []


def test_upload_copies_only_finished_dumps(runner: ScriptRunner) -> None:
    assert runner.run("health", _UPLOAD_SCRIPT).returncode != 0
    code, _, stop_seconds = runner.run_schedule(
        lambda: bool(runner.calls("sleep")), _UPLOAD_SCRIPT
    )
    assert code == 0
    assert stop_seconds < 2
    ((_, _, arguments),) = runner.calls("rclone")
    # `copy`, unlike `sync`, never deletes from the destination.
    assert arguments.startswith(f"copy {runner.dumps} offsite:bucket/path ")
    assert "--include catalog-*.dump" in arguments
    assert runner.run("health", _UPLOAD_SCRIPT).returncode == 0


def test_failed_upload_is_logged_and_unhealthy(runner: ScriptRunner) -> None:
    runner.env |= {"FAIL_rclone": "1", "FAST_SLEEPS": "1"}
    code, log, _ = runner.run_schedule(
        lambda: len(runner.calls("sleep")) == 2, _UPLOAD_SCRIPT
    )
    assert code == 0
    assert log.count("ERROR: the upload failed") == 2
    assert runner.run("health", _UPLOAD_SCRIPT).returncode != 0
