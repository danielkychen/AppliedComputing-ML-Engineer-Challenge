"""Run the OpenBao vault of ``compose/vault.yml`` for the production secrets.

``make vault-up`` and ``make vault-seed`` run ``python -m scripts.vault``. The
secrets and their files come from ``docker-compose.prod.yml`` through
:mod:`scripts.make_secrets`.

- ``up`` starts OpenBao, initialises it the first time and unseals it. The
  unseal key and root token are kept in ``.vault/<project>/``.
- ``seed`` stores each secret that OpenBao doesn't have yet: the current file
  if there is one, otherwise a value from :func:`generate_secret`.

Both then have the OpenBao agent render the stored secrets and write the
missing files into ``SECRETS_DIR``. An existing secret is never replaced
unless ``VAULT_REPLACE`` names it.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import contextlib
import fcntl
import io
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts.make_secrets import (
    API_KEYS_SECRET,
    FILE_MODE,
    FOLDER_MODE,
    PASSWORD_SUFFIX,
    PROD_COMPOSE_FILE,
    REPO_ROOT,
    Outcome,
    SecretFile,
    SecretResult,
    SecretsError,
    _display,
    _ensure_folder,
    _is_device,
    _print_api_keys,
    compose_environment,
    generate_secret,
    interpolate,
    load_secret_files,
)

MOUNT = "ml-api"
VALUE_KEY = "value_b64"
AGENT_POLICY = "ml-api-render"
AGENT_TOKEN_TTL = "5m"
STATE_ROOT = REPO_ROOT / ".vault"
STATE_FILE = "init.json"
DATABASE_SECRET = "postgres_password"
DATABASE_VOLUME = "pgdata"
VAULT_SCRIPT = "/usr/local/bin/vault.sh"
COMPOSE_FILES = (
    "docker-compose.yml",
    "docker-compose.prod.yml",
    "compose/vault.yml",
    "compose/vault.prod.yml",
)

_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_PROJECT = re.compile(r"[a-z0-9][a-z0-9_-]*")
_POLICY = f'path "{MOUNT}/data/*" {{\n  capabilities = ["read"]\n}}\n'


class VaultError(Exception):
    """The vault can't be started, read or written."""


@dataclass(frozen=True)
class Credentials:
    """What OpenBao returned when it was initialised.

    Attributes:
        unseal_key: The single unseal key.
        root_token: The root token.
    """

    unseal_key: str = field(repr=False)
    root_token: str = field(repr=False)


@dataclass(frozen=True)
class Stored:
    """One secret as OpenBao holds it.

    Attributes:
        value: The secret's bytes.
        version: Its KV version.
    """

    value: bytes = field(repr=False)
    version: int


def encode_value(value: bytes) -> str:
    """Return the form in which a secret is stored in OpenBao.

    Args:
        value: The secret's bytes.

    Returns:
        Base64 text, which ``docker/vault/secret.tmpl`` decodes again.
    """
    return base64.b64encode(value).decode("ascii")


def decode_value(name: str, encoded: object) -> bytes:
    """Return the bytes of a stored secret.

    Args:
        name: The secret's name, for errors.
        encoded: The stored ``value_b64`` field.

    Returns:
        The original bytes.

    Raises:
        VaultError: ``encoded`` isn't base64 text.
    """
    if not isinstance(encoded, str):
        raise VaultError(f"Secret {name}: OpenBao holds no {VALUE_KEY} field")
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise VaultError(f"Secret {name}: {VALUE_KEY} isn't base64") from None


class Compose:
    """Runs Docker Compose for the production project with the vault override."""

    def __init__(self, project: str, project_dir: Path = REPO_ROOT) -> None:
        """Prepare the Compose command.

        Args:
            project: Compose project name.
            project_dir: Repository root that holds the Compose files.
        """
        self.project = project
        self.project_dir = project_dir
        self.command = ["docker", "compose", "-p", project]
        for file in COMPOSE_FILES:
            self.command += ["-f", file]

    def _run(
        self, args: Sequence[str], stdin: bytes | None = None, *, capture: bool = True
    ) -> subprocess.CompletedProcess[bytes]:
        """Run one command, reporting a missing Docker CLI as a vault error."""
        try:
            return subprocess.run(
                list(args),
                cwd=self.project_dir,
                input=stdin,
                capture_output=capture,
                check=False,
            )
        except FileNotFoundError:
            raise VaultError("Docker CLI not found") from None

    def start(self) -> None:
        """Start the ``vault`` service alone and wait until it answers."""
        result = self._run(
            [*self.command, "up", "-d", "--wait", "--no-deps", "vault"],
            capture=False,
        )
        if result.returncode:
            raise VaultError("Couldn't start the vault service")

    def stop(self) -> None:
        """Stop the ``vault`` service and keep its volume."""
        if self._run([*self.command, "stop", "vault"], capture=False).returncode:
            raise VaultError("Couldn't stop the vault service")

    def cli(
        self, args: Sequence[str], token: str = "", body: bytes = b""
    ) -> subprocess.CompletedProcess[bytes]:
        """Run ``bao`` inside the ``vault`` container.

        Args:
            args: Arguments for ``bao``.
            token: Token for the request, sent on stdin.
            body: Data for ``bao``'s stdin.

        Returns:
            The finished process.
        """
        return self._run(
            [*self.command, "exec", "-T", "vault", "sh", VAULT_SCRIPT, "cli", *args],
            token.encode() + b"\n" + body,
        )

    def render(self, token: str, names: Sequence[str]) -> bytes:
        """Run the ``vault-agent`` service once.

        Args:
            token: Read-only token for the agent, sent on stdin.
            names: Secrets to render.

        Returns:
            A tar archive of the rendered files.
        """
        lines = "".join(f"{line}\n" for line in (token, *names))
        result = self._run(
            [*self.command, "run", "--rm", "--no-deps", "-T", "vault-agent"],
            lines.encode(),
        )
        if result.returncode:
            detail = result.stderr.decode(errors="replace").replace(token, "***")
            raise VaultError(f"The vault agent failed:\n{detail.strip()}")
        return result.stdout

    def volume_exists(self, volume: str) -> bool:
        """Return whether the project already has the named volume."""
        name = f"{self.project}_{volume}"
        result = self._run(["docker", "volume", "ls", "-q", "--filter", f"name={name}"])
        if result.returncode:
            raise VaultError("Couldn't list Docker volumes")
        return name in result.stdout.decode().split()


def unpack(archive: bytes, names: Sequence[str]) -> dict[str, bytes]:
    """Read the agent's tar archive.

    Args:
        archive: Output of ``docker/vault/agent.sh``.
        names: Secrets that were asked for.

    Returns:
        The rendered bytes of each secret.

    Raises:
        VaultError: The archive is damaged or holds other files.
    """
    rendered: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            for member in tar:
                handle = tar.extractfile(member) if member.isfile() else None
                if handle is None or member.name in rendered:
                    raise VaultError("The vault agent returned an unexpected archive")
                rendered[member.name] = handle.read()
    except tarfile.TarError:
        raise VaultError("The vault agent returned a damaged archive") from None
    if set(rendered) != set(names):
        raise VaultError("The vault agent didn't render the requested secrets")
    return rendered


class Vault:
    """OpenBao operations for the production secrets."""

    def __init__(self, compose: Compose) -> None:
        """Use ``compose`` to reach OpenBao.

        Args:
            compose: Transport to the ``vault`` and ``vault-agent`` services.
        """
        self.compose = compose
        self.token = ""
        self._hidden: list[str] = []

    def hide(self, *values: str) -> None:
        """Keep ``values`` out of error messages."""
        self._hidden += [value for value in values if value]

    def _error(self, what: str, result: subprocess.CompletedProcess[bytes]) -> str:
        """Describe a failed ``bao`` call from its stderr alone."""
        detail = result.stderr.decode(errors="replace").strip()
        for value in self._hidden:
            detail = detail.replace(value, "***")
        return f"{what} failed: {detail or f'exit code {result.returncode}'}"

    def _call(
        self,
        *args: str,
        body: Mapping[str, Any] | str | None = None,
        token: str | None = None,
        what: str | None = None,
    ) -> bytes:
        """Run ``bao`` and return its stdout, or raise :class:`VaultError`."""
        data = b""
        if isinstance(body, str):
            data = body.encode()
        elif body is not None:
            data = json.dumps(body).encode()
        result = self.compose.cli(args, self.token if token is None else token, data)
        if result.returncode:
            raise VaultError(self._error(what or f"bao {' '.join(args)}", result))
        return result.stdout

    def _json(self, *args: str, **kwargs: Any) -> Any:
        """Run ``bao -format=json`` and parse its output."""
        command, rest = args[0], args[1:]
        if command in {"operator", "secrets", "token"}:
            command, rest = f"{command} {rest[0]}", rest[1:]
        output = self._call(*command.split(), "-format=json", *rest, **kwargs)
        try:
            return json.loads(output)
        except ValueError:
            raise VaultError(f"bao {command} returned no JSON") from None

    def status(self) -> dict[str, Any]:
        """Return the server's seal status."""
        result = self.compose.cli(["status", "-format=json"])
        if result.returncode not in (0, 2):
            raise VaultError(
                self._error("Reaching the vault", result)
                + "\nStart it with `make vault-up`."
            )
        try:
            status = json.loads(result.stdout)
        except ValueError:
            raise VaultError("The vault returned no status") from None
        return status

    def initialise(self) -> Credentials:
        """Initialise OpenBao with a single unseal key."""
        result = self._json("operator", "init", "-key-shares=1", "-key-threshold=1")
        credentials = Credentials(result["unseal_keys_b64"][0], result["root_token"])
        self.hide(credentials.unseal_key, credentials.root_token)
        return credentials

    def unseal(self, key: str) -> None:
        """Unseal OpenBao and wait until it is active."""
        self.hide(key)
        result = self._json("write", "sys/unseal", "-", body={"key": key}, token="")
        if result["data"]["sealed"]:
            raise VaultError("OpenBao is still sealed after the unseal key")
        deadline = time.monotonic() + 30
        while True:
            status = self.status()
            if not status["sealed"] and not status.get("standby", False):
                return
            if time.monotonic() > deadline:
                raise VaultError("OpenBao didn't become active after unsealing")
            time.sleep(0.5)

    def login(self, credentials: Credentials) -> None:
        """Use the root token for later calls."""
        self.hide(credentials.unseal_key, credentials.root_token)
        self.token = credentials.root_token

    def configure(self) -> None:
        """Create the secrets mount and the agent's read-only policy."""
        mounts = self._json("secrets", "list")
        mount = mounts.get(f"{MOUNT}/")
        if mount is None:
            self._call("secrets", "enable", f"-path={MOUNT}", "kv-v2")
        elif (
            mount.get("type") != "kv"
            or (mount.get("options") or {}).get("version") != "2"
        ):
            raise VaultError(f"{MOUNT}/ in OpenBao isn't a KV version 2 mount")
        self._call("policy", "write", AGENT_POLICY, "-", body=_POLICY)

    def names(self) -> set[str]:
        """Return the names of the stored secrets."""
        args = ["list", "-format=json", f"{MOUNT}/metadata"]
        result = self.compose.cli(args, self.token)
        if result.returncode == 2 and result.stdout.strip() == b"{}":
            return set()
        if result.returncode:
            raise VaultError(self._error("Listing the secrets", result))
        return set(json.loads(result.stdout))

    def get(self, name: str) -> Stored:
        """Read one stored secret."""
        data = self._json("read", f"{MOUNT}/data/{name}")["data"]
        if data.get("data") is None:
            raise VaultError(
                f"Secret {name} was deleted in OpenBao. Restore it there; "
                "it won't be generated again."
            )
        value = decode_value(name, data["data"].get(VALUE_KEY))
        self.hide(data["data"][VALUE_KEY])
        return Stored(value, int(data["metadata"]["version"]))

    def put(self, name: str, value: bytes, version: int = 0) -> None:
        """Store one secret if its current version is ``version``.

        Args:
            name: The secret's name.
            value: Its bytes.
            version: Version being replaced; 0 means it must not exist yet.
        """
        encoded = encode_value(value)
        self.hide(encoded)
        body = {"data": {VALUE_KEY: encoded}, "options": {"cas": version}}
        self._call("write", f"{MOUNT}/data/{name}", "-", body=body)

    def render(self, names: Sequence[str]) -> dict[str, bytes]:
        """Have the agent render ``names`` with a short-lived read-only token."""
        if not names:
            return {}
        created = self._json(
            "token", "create", f"-policy={AGENT_POLICY}", f"-ttl={AGENT_TOKEN_TTL}"
        )
        token = created["auth"]["client_token"]
        self.hide(token)
        try:
            return unpack(self.compose.render(token, names), names)
        finally:
            with contextlib.suppress(VaultError):
                self._call("token", "revoke", "-self", token=token)


def load_credentials(state_dir: Path) -> Credentials | None:
    """Read the saved unseal key and root token, if any.

    Args:
        state_dir: Folder that holds ``init.json``.

    Returns:
        The credentials, or ``None`` before the vault is initialised.

    Raises:
        VaultError: The file exists but can't be used.
    """
    path = state_dir / STATE_FILE
    if not os.path.lexists(path):
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        credentials = Credentials(saved["unseal_key"], saved["root_token"])
    except (OSError, ValueError, KeyError, TypeError):
        raise VaultError(f"Can't read the unseal key in {path}") from None
    if not all(isinstance(v, str) and v for v in vars(credentials).values()):
        raise VaultError(f"Can't read the unseal key in {path}")
    return credentials


def _write_private(path: Path, content: bytes, mode: int) -> bool:
    """Create ``path`` with ``content`` unless something is already there.

    The content is complete before the name appears, so an interrupted write
    leaves no partial file.

    Returns:
        ``False`` when ``path`` already exists.
    """
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".vault-")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fchmod(handle.fileno(), mode)
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            return False
        return True
    finally:
        os.unlink(temporary)


def save_credentials(state_dir: Path, credentials: Credentials) -> None:
    """Save the unseal key and root token, readable only by the owner.

    Args:
        state_dir: Folder for ``init.json``.
        credentials: What to save.

    Raises:
        VaultError: The file can't be created.
    """
    path = state_dir / STATE_FILE
    content = json.dumps(vars(credentials), indent=2).encode() + b"\n"
    try:
        created = _write_private(path, content, 0o600)
    except OSError as exc:
        raise VaultError(
            f"OpenBao was initialised, but its unseal key couldn't be saved "
            f"in {path}: {exc.strerror}"
        ) from None
    if not created:
        raise VaultError(f"{path} already exists")


@contextlib.contextmanager
def locked_state(state_dir: Path) -> Iterator[None]:
    """Create the private state folder and hold its lock.

    Args:
        state_dir: Folder for the unseal key.

    Yields:
        Nothing, while no other vault command for this project runs.
    """
    _ensure_folder(state_dir)
    state_dir.chmod(FOLDER_MODE)
    descriptor = os.open(state_dir, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _user_supplied(name: str) -> bool:
    """Return whether the user has to supply the value of ``name``."""
    return name != API_KEYS_SECRET and not name.endswith(PASSWORD_SUFFIX)


def _read_file(secret: SecretFile, path: Path) -> bytes | None:
    """Return the bytes of a secret file, or ``None`` if it doesn't exist."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(mode):
        raise VaultError(f"Secret {secret.name}: {path} isn't a regular file")
    return path.read_bytes()


@dataclass
class Entry:
    """One secret to keep in the vault and on disk.

    Attributes:
        secret: Its declaration in the Compose file.
        path: Its file.
        on_disk: The file's bytes, if it exists.
        stored: What OpenBao holds, if anything.
    """

    secret: SecretFile
    path: Path
    on_disk: bytes | None = field(repr=False)
    stored: Stored | None

    @property
    def name(self) -> str:
        """Return the secret's name."""
        return self.secret.name

    @property
    def conflict(self) -> bool:
        """Return whether the file and OpenBao disagree."""
        return (
            self.on_disk is not None
            and self.stored is not None
            and self.on_disk != self.stored.value
        )


class Secrets:
    """Moves the production secrets between OpenBao and their files."""

    def __init__(
        self,
        vault: Vault,
        secret_files: Sequence[SecretFile],
        project_dir: Path,
        secrets_dir: Path,
    ) -> None:
        """Sort the declared secrets into those to keep and those to skip.

        Args:
            vault: Logged-in OpenBao client.
            secret_files: Secrets from :func:`load_secret_files`.
            project_dir: Base for the paths shown to the user.
            secrets_dir: The resolved ``SECRETS_DIR``.
        """
        self.vault = vault
        self.project_dir = project_dir
        self.secrets_dir = secrets_dir
        self.created: list[SecretResult] = []
        stored_names = vault.names()
        self.entries: list[Entry] = []
        paths: dict[Path, str] = {}
        for secret in secret_files:
            path = secret.path
            if path is None:
                print(f"Skipped {secret.name}: it isn't read from a file.")
                continue
            if _is_device(path):
                self._report_disabled(secret, path, secret.name in stored_names)
                continue
            if not _NAME.fullmatch(secret.name):
                raise VaultError(f"Secret name {secret.name!r} can't be stored")
            if path in paths:
                raise VaultError(
                    f"Secrets {paths[path]} and {secret.name} share {path}"
                )
            paths[path] = secret.name
            stored = vault.get(secret.name) if secret.name in stored_names else None
            self.entries.append(Entry(secret, path, _read_file(secret, path), stored))

    def _where(self, path: Path) -> str:
        return _display(path, self.project_dir)

    def _report_disabled(self, secret: SecretFile, path: Path, stored: bool) -> None:
        """Explain why a secret that points to a device is skipped."""
        message = f"Skipped {secret.name}: it points to {path}, an empty value."
        if stored:
            message += " OpenBao keeps its stored value."
        if secret.variable:
            suggestion = self._where(self.secrets_dir / secret.name)
            message += (
                f" To use one, set {secret.variable}={suggestion} in .env and run "
                "`make vault-seed`."
            )
        print(message)

    def _check_conflicts(self, allowed: set[str]) -> None:
        """Refuse to go on while a file and OpenBao disagree."""
        problems = [
            f"  {entry.name}: {self._where(entry.path)} differs from OpenBao"
            for entry in self.entries
            if entry.conflict and entry.name not in allowed
        ]
        if problems:
            raise VaultError(
                "Nothing was changed:\n"
                + "\n".join(problems)
                + "\nTo store the file's value in OpenBao, run "
                "`make vault-seed VAULT_REPLACE=<name>`. To take OpenBao's value, "
                "move the file away and run `make vault-up`."
            )

    def seed(self, replace: set[str]) -> None:
        """Store the secrets that OpenBao doesn't have yet.

        Args:
            replace: Secrets whose file should replace the stored value.

        Raises:
            VaultError: A conflict or an unsafe generation was found.
        """
        known = {entry.name for entry in self.entries}
        if unknown := sorted(replace - known):
            raise VaultError(f"VAULT_REPLACE names no active secret: {unknown}")
        fills = {
            entry.name
            for entry in self.entries
            if entry.conflict
            and entry.stored is not None
            and entry.stored.value == b""
            and _user_supplied(entry.name)
        }
        for entry in self.entries:
            if entry.name in replace and entry.on_disk is None:
                raise VaultError(
                    f"VAULT_REPLACE: {self._where(entry.path)} doesn't exist"
                )
        self._check_conflicts(replace | fills)
        for entry in self.entries:
            if (
                entry.name == DATABASE_SECRET
                and entry.stored is None
                and entry.on_disk is None
                and self.vault.compose.volume_exists(DATABASE_VOLUME)
            ):
                raise VaultError(
                    f"Secret {entry.name} is missing, but the database volume "
                    f"already exists and keeps its old password. Put that password "
                    f"in {self._where(entry.path)} and run `make vault-seed` again."
                )

        for entry in self.entries:
            where = self._where(entry.path)
            if entry.conflict and entry.stored and entry.on_disk is not None:
                self.vault.put(entry.name, entry.on_disk, entry.stored.version)
                entry.stored = self.vault.get(entry.name)
                verb = "Filled" if entry.name in fills else "Replaced"
                print(f"{verb} {entry.name} in OpenBao from {where}")
            elif entry.stored is not None:
                print(f"Kept    {entry.name} (already in OpenBao)")
            elif entry.on_disk is not None:
                self.vault.put(entry.name, entry.on_disk)
                entry.stored = self.vault.get(entry.name)
                print(f"Stored  {entry.name} in OpenBao from {where}")
            else:
                generated = generate_secret(entry.name)
                self.vault.put(entry.name, generated.content.encode("utf-8"))
                self.created.append(
                    SecretResult(
                        entry.secret, Outcome.CREATED, api_keys=generated.api_keys
                    )
                )
                entry.stored = self.vault.get(entry.name)
                print(f"Created {entry.name} in OpenBao")
            if (
                entry.stored
                and entry.stored.value == b""
                and _user_supplied(entry.name)
            ):
                print(
                    f"        {entry.name} is empty. Write its value into {where} "
                    "and run `make vault-seed` again."
                )

    def _prepare_folder(self, folder: Path) -> None:
        """Create ``folder`` privately and restrict ``SECRETS_DIR``."""
        _ensure_folder(folder)
        mode = stat.S_IMODE(folder.stat().st_mode)
        if not mode & 0o077:
            return
        if folder == self.secrets_dir:
            folder.chmod(FOLDER_MODE)
            print(f"Restricted {self._where(folder)} to mode 700")
        else:
            where = self._where(folder)
            print(
                f"Warning: {where} has mode {mode:o}, so other users may read "
                f"the secrets in it. Run `chmod 700 {where}` to restrict it.",
                file=sys.stderr,
            )

    def render(self) -> None:
        """Write the files that are missing from what the agent renders.

        Raises:
            VaultError: A file disagrees with OpenBao or rendering went wrong.
        """
        self._check_conflicts(set())
        stored = [entry for entry in self.entries if entry.stored is not None]
        missing = [entry.name for entry in self.entries if entry.stored is None]
        rendered = self.vault.render([entry.name for entry in stored])
        for entry in stored:
            assert entry.stored is not None
            if rendered[entry.name] != entry.stored.value:
                raise VaultError(
                    f"Secret {entry.name}: the agent's output doesn't match OpenBao"
                )
        for folder in sorted({entry.path.parent for entry in stored}):
            self._prepare_folder(folder)
        for entry in stored:
            where = self._where(entry.path)
            value = rendered[entry.name]
            if entry.on_disk is None:
                if _write_private(entry.path, value, FILE_MODE):
                    print(f"Rendered {where}")
                    continue
                if _read_file(entry.secret, entry.path) != value:
                    raise VaultError(f"Secret {entry.name}: {where} changed meanwhile")
            if stat.S_IMODE(entry.path.stat().st_mode) != FILE_MODE:
                entry.path.chmod(FILE_MODE)
                print(f"Set {where} to mode 644")
        if missing:
            print(
                f"Not in OpenBao yet: {', '.join(missing)}. "
                "Run `make vault-seed` to store and render them."
            )
        elif stored:
            print(f"All {len(stored)} secrets are rendered.")


def _secrets_dir(project_dir: Path, env: Mapping[str, str]) -> Path:
    """Resolve ``SECRETS_DIR`` as :func:`load_secret_files` resolves paths."""
    resolved = interpolate("${SECRETS_DIR:-./secrets}", env)
    if resolved.startswith("~"):
        resolved = str(Path.home() / resolved[1:].lstrip("/"))
    return Path(os.path.abspath(project_dir / resolved))


def _start(vault: Vault, state_dir: Path, project_dir: Path) -> None:
    """Initialise OpenBao if needed, unseal it and log in."""
    status = vault.status()
    credentials = load_credentials(state_dir)
    where = _display(state_dir / STATE_FILE, project_dir)
    if not status["initialized"]:
        if credentials is not None:
            raise VaultError(
                f"OpenBao is empty, but {where} holds the key of an earlier vault. "
                "Restore the `vaultdata` volume, or move that file away to start "
                "a new vault."
            )
        credentials = vault.initialise()
        save_credentials(state_dir, credentials)
        print(f"Initialised OpenBao. Its unseal key is in {where}.")
    elif credentials is None:
        raise VaultError(
            f"OpenBao is already initialised, but {where} is missing. Restore "
            "that file to unseal it."
        )
    if status["sealed"]:
        vault.unseal(credentials.unseal_key)
        print("Unsealed OpenBao.")
    vault.login(credentials)
    vault.configure()


def run(
    command: str,
    compose: Compose,
    state_dir: Path,
    *,
    compose_file: Path = PROD_COMPOSE_FILE,
    project_dir: Path = REPO_ROOT,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Run one vault command.

    Args:
        command: ``up``, ``seed`` or ``down``.
        compose: Transport to the vault services.
        state_dir: Folder for the unseal key.
        compose_file: Compose file that declares the secrets.
        project_dir: Base for relative paths and ``.env``.
        environ: Shell variables. Defaults to ``os.environ``.

    Raises:
        VaultError: The command failed.
        SecretsError: The Compose secrets can't be read.
    """
    if command == "down":
        compose.stop()
        return
    shell = dict(os.environ if environ is None else environ)
    env = compose_environment(project_dir, environ=shell)
    secret_files = load_secret_files(compose_file, project_dir=project_dir, env=env)
    replace = {n for n in re.split(r"[,\s]+", shell.get("VAULT_REPLACE", "")) if n}
    if replace and command != "seed":
        raise VaultError("VAULT_REPLACE only works with `make vault-seed`")
    vault = Vault(compose)
    with locked_state(state_dir):
        if command == "up":
            compose.start()
            _start(vault, state_dir, project_dir)
        else:
            credentials = load_credentials(state_dir)
            status = vault.status()
            if credentials is None or not status["initialized"] or status["sealed"]:
                raise VaultError("The vault isn't unsealed. Run `make vault-up`.")
            vault.login(credentials)
            vault.configure()
        secrets = Secrets(
            vault, secret_files, project_dir, _secrets_dir(project_dir, env)
        )
        try:
            if command == "seed":
                secrets.seed(replace)
            secrets.render()
        finally:
            _print_api_keys(secrets.created)


def main(argv: list[str] | None = None) -> int:
    """Run the vault command line.

    Args:
        argv: Command-line arguments. Defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("up", "seed", "down"))
    parser.add_argument(
        "--project", default="ml-prod", help="Compose project (default: %(default)s)"
    )
    args = parser.parse_args(argv)
    if not _PROJECT.fullmatch(args.project):
        parser.error(f"invalid project name {args.project!r}")
    try:
        run(args.command, Compose(args.project), STATE_ROOT / args.project)
    except (VaultError, SecretsError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
