"""Create the secret files that ``docker-compose.prod.yml`` declares.

``make secrets`` runs ``python -m scripts.make_secrets``. The names and file
paths come from the Compose file's top-level ``secrets:`` block, resolved with
the same variables Compose uses: the shell first, then ``.env``, then the
defaults in the file.

- ``*_password`` gets a random value.
- ``api_keys`` gets the hashes of one inference key and one admin key. Their
  plaintext is printed once and never stored.
- Any other name gets an empty file for the user to fill in.

Existing files are never overwritten. Other tools can reuse the pieces:
:func:`load_secret_files` lists the secrets and their paths,
:func:`generate_secret` makes a value without writing it, and
:func:`create_secret_files` writes whichever files are missing.
"""

from __future__ import annotations

import argparse
import os
import re
import secrets
import stat
import sys
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from dotenv.parser import decode_escapes, parse_stream

from api.settings import ApiKeyRole, hash_api_key, parse_key_entry

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_COMPOSE_FILE = REPO_ROOT / "docker-compose.prod.yml"

API_KEYS_SECRET = "api_keys"
PASSWORD_SUFFIX = "_password"
API_KEY_TIER = "internal"
API_KEY_ROLES = (ApiKeyRole.INFERENCE, ApiKeyRole.ADMIN)
SECRET_BYTES = 32
FOLDER_MODE = 0o700
FILE_MODE = 0o644

_ENV_QUOTED = re.compile(
    r"""\s*(?:export\s+)?[^=]+=\s*(?:'|"((?:\\.|[^"\\])*)")""", re.DOTALL
)
_ENV_ESCAPE = re.compile(r"""\\[\\'"abfnrtv$]""")
_VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BRACED = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)(?:(:?[-?+])(.*))?", re.DOTALL)
_SINGLE_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):?-[^{}$]*\}")


class SecretsError(Exception):
    """The Compose secrets can't be read, resolved or written."""


class _ComposeLoader(yaml.SafeLoader):
    """Safe YAML loader that accepts Compose's ``!reset`` and ``!override``."""


def _construct_tagged(loader: _ComposeLoader, _suffix: str, node: yaml.Node) -> Any:
    """Read a tagged Compose node as its plain YAML value."""
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_ComposeLoader.add_multi_constructor("!", _construct_tagged)


@dataclass(frozen=True)
class SecretFile:
    """One entry of a Compose file's ``secrets:`` block.

    Attributes:
        name: The secret's name in the Compose file.
        path: Absolute host path of its file, or ``None`` when the secret
            isn't read from a file.
        variable: The environment variable that alone sets ``path``, if any.
    """

    name: str
    path: Path | None
    variable: str | None = None


@dataclass(frozen=True)
class GeneratedSecret:
    """The contents to store for one secret.

    Attributes:
        content: Text to store.
        api_keys: Plaintext API keys by role, for the caller to show once.
        needs_value: Whether the user has to supply the value.
    """

    content: str = field(repr=False)
    api_keys: Mapping[ApiKeyRole, str] = field(default_factory=dict, repr=False)
    needs_value: bool = False


class Outcome(StrEnum):
    """What happened to one secret.

    Attributes:
        CREATED: A new file was written.
        KEPT: The file already existed and was left unchanged.
        DISABLED: The path is a device such as ``/dev/null``, so nothing was
            written.
        UNSUPPORTED: The secret isn't read from a file.
    """

    CREATED = "created"
    KEPT = "kept"
    DISABLED = "disabled"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class SecretResult:
    """The outcome for one secret file.

    Attributes:
        secret: The secret this result is for.
        outcome: What happened to it.
        api_keys: Plaintext API keys by role, only when they were just created.
        needs_value: Whether the file is waiting for a value from the user.
    """

    secret: SecretFile
    outcome: Outcome
    api_keys: Mapping[ApiKeyRole, str] = field(default_factory=dict, repr=False)
    needs_value: bool = False


def _decode_env_escape(match: re.Match[str]) -> str:
    """Decode one escape in a double-quoted env value, keeping ``\\$`` literal."""
    if match.group() == "\\$":
        return "$$"
    return decode_escapes(_ENV_ESCAPE, match.group())


def compose_environment(
    project_dir: Path,
    *,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return the variables Compose interpolates with.

    Args:
        project_dir: Compose project directory, which holds the default
            ``.env``.
        env_file: Env file to read instead of ``<project_dir>/.env``.
        environ: Shell variables, which win over the env file. Defaults to
            ``os.environ``.

    Returns:
        The merged variables.

    Raises:
        SecretsError: ``env_file`` was given but doesn't exist.
    """
    if env_file is not None and not env_file.is_file():
        raise SecretsError(f"Env file not found: {env_file}")
    source = env_file if env_file is not None else project_dir / ".env"
    shell = dict(os.environ if environ is None else environ)
    values: dict[str, str] = {}
    if source.is_file():
        with source.open(encoding="utf-8") as stream:
            for binding in parse_stream(stream):
                if binding.key is None or binding.value is None:
                    continue
                value = binding.value
                quoted = _ENV_QUOTED.match(binding.original.string)
                if quoted is None or quoted.group(1) is not None:
                    if quoted is not None:
                        value = _ENV_ESCAPE.sub(_decode_env_escape, quoted.group(1))
                    try:
                        value = interpolate(value, {**values, **shell})
                    except SecretsError as exc:
                        raise SecretsError(
                            f"{source}:{binding.original.line}: {exc}"
                        ) from exc
                values[binding.key] = value
    values.update(shell)
    return values


def _closing_brace(text: str, start: int) -> int:
    """Return the index of the ``}`` that closes a ``${`` opened before ``start``."""
    depth = 1
    index = start
    while index < len(text):
        if text.startswith("${", index):
            depth += 1
            index += 2
            continue
        if text[index] == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    raise SecretsError(f"Unclosed variable in {text!r}")


def _expand_braced(body: str, env: Mapping[str, str]) -> str:
    """Expand the inside of one ``${...}`` expression."""
    match = _BRACED.fullmatch(body)
    if match is None:
        raise SecretsError(f"Invalid variable expression ${{{body}}}")
    name, operator, argument = match.groups()
    value = env.get(name)
    if operator is None:
        return value or ""
    present = value is not None and (value != "" or not operator.startswith(":"))
    kind = operator[-1]
    if kind == "-":
        return value if present else interpolate(argument, env)
    if kind == "+":
        return interpolate(argument, env) if present else ""
    if present:
        return value
    reason = interpolate(argument, env) or "it is required"
    raise SecretsError(f"{name} is not set: {reason}")


def interpolate(text: str, env: Mapping[str, str]) -> str:
    """Replace Compose-style ``$VAR`` and ``${VAR...}`` references.

    Args:
        text: Value from a Compose file.
        env: Variables to read.

    Returns:
        ``text`` with every reference replaced.

    Raises:
        SecretsError: A reference is malformed or a required variable is unset.
    """
    parts: list[str] = []
    index = 0
    while index < len(text):
        dollar = text.find("$", index)
        if dollar < 0:
            parts.append(text[index:])
            break
        parts.append(text[index:dollar])
        following = text[dollar + 1 : dollar + 2]
        if following == "$":
            parts.append("$")
            index = dollar + 2
        elif following == "{":
            end = _closing_brace(text, dollar + 2)
            parts.append(_expand_braced(text[dollar + 2 : end], env))
            index = end + 1
        elif match := _VARIABLE.match(text, dollar + 1):
            parts.append(env.get(match.group(), ""))
            index = match.end()
        else:
            parts.append("$")
            index = dollar + 1
    return "".join(parts)


def load_secret_files(
    compose_file: Path = PROD_COMPOSE_FILE,
    *,
    project_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> list[SecretFile]:
    """List the secrets a Compose file declares and where their files live.

    Args:
        compose_file: Compose file to read.
        project_dir: Directory that relative paths start from. Defaults to the
            Compose file's directory.
        env: Variables for interpolation. Defaults to
            :func:`compose_environment` for ``project_dir``.

    Returns:
        The secrets, in the order the file declares them.

    Raises:
        SecretsError: The file can't be read or a secret's path is invalid.
    """
    project_dir = (project_dir or compose_file.parent).absolute()
    if env is None:
        env = compose_environment(project_dir)
    try:
        document = yaml.load(compose_file.read_text(encoding="utf-8"), _ComposeLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise SecretsError(f"Can't read {compose_file}: {exc}") from exc
    declared = (document or {}).get("secrets") or {}
    if not isinstance(declared, dict):
        raise SecretsError(f"'secrets' in {compose_file} must be a mapping")

    found: list[SecretFile] = []
    for name, spec in declared.items():
        template = spec.get("file") if isinstance(spec, dict) else None
        if template is None:
            found.append(SecretFile(str(name), None))
            continue
        template = str(template)
        try:
            resolved = interpolate(template, env)
        except SecretsError as exc:
            raise SecretsError(f"Secret {name}: {exc}") from exc
        if not resolved:
            raise SecretsError(f"Secret {name}: file path {template!r} is empty")
        if resolved.startswith("~"):
            # Compose joins whatever follows a leading "~" to the home folder.
            resolved = str(Path.home() / resolved[1:].lstrip("/"))
        path = project_dir / resolved
        single = _SINGLE_VARIABLE.fullmatch(template)
        found.append(
            SecretFile(
                str(name),
                Path(os.path.abspath(path)),
                single.group(1) if single else None,
            )
        )
    return found


def _random_value() -> str:
    """Return a random hex string, safe in URLs and config files."""
    return secrets.token_hex(SECRET_BYTES)


def generate_secret(name: str) -> GeneratedSecret:
    """Make the contents for the secret called ``name``.

    Args:
        name: The secret's name in the Compose file.

    Returns:
        A random password for ``*_password``, hashed keys for ``api_keys``,
        or empty contents that the user has to fill in.
    """
    if name == API_KEYS_SECRET:
        keys = {role: _random_value() for role in API_KEY_ROLES}
        lines = []
        for role, key in keys.items():
            entry = f"{hash_api_key(key)}:{API_KEY_TIER}:{role.value}"
            parse_key_entry(entry, source=name)
            lines.append(entry + "\n")
        return GeneratedSecret("".join(lines), api_keys=keys)
    if name.endswith(PASSWORD_SUFFIX):
        return GeneratedSecret(_random_value())
    return GeneratedSecret("", needs_value=True)


def _is_device(path: Path) -> bool:
    """Return whether ``path`` is a device or another special file."""
    if path == Path(os.devnull):
        return True
    try:
        mode = path.stat().st_mode
    except OSError:
        return False
    return not (stat.S_ISREG(mode) or stat.S_ISDIR(mode))


def _ensure_folder(folder: Path) -> None:
    """Create ``folder`` and any missing parents, readable only by the owner."""
    missing = []
    current = folder
    while not os.path.lexists(current):
        missing.append(current)
        current = current.parent
    for directory in reversed(missing):
        try:
            directory.mkdir(mode=FOLDER_MODE)
        except FileExistsError:
            continue
        directory.chmod(FOLDER_MODE)


def _write_new_file(path: Path, content: str) -> bool:
    """Write ``content`` to a file that must not exist yet.

    Returns:
        ``False`` when something already exists at ``path``.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, FILE_MODE)
    except FileExistsError:
        return False
    try:
        with os.fdopen(descriptor, "wb") as handle:
            os.fchmod(handle.fileno(), FILE_MODE)
            handle.write(content.encode("utf-8"))
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return True


def _kept(secret: SecretFile, path: Path) -> SecretResult:
    """Describe a secret whose path already exists."""
    if path.is_dir():
        raise SecretsError(f"Secret {secret.name}: {path} is a directory")
    user_supplied = secret.name != API_KEYS_SECRET and not secret.name.endswith(
        PASSWORD_SUFFIX
    )
    empty = user_supplied and path.is_file() and path.stat().st_size == 0
    return SecretResult(secret, Outcome.KEPT, needs_value=empty)


def create_secret_files(secret_files: Iterable[SecretFile]) -> Iterator[SecretResult]:
    """Write every secret file that is missing, one result at a time.

    Results are yielded as each file is handled, so a caller can report new
    API keys even if a later secret fails.

    Args:
        secret_files: Secrets from :func:`load_secret_files`.

    Yields:
        The outcome for each secret.

    Raises:
        SecretsError: A folder or file can't be created.
    """
    for secret in secret_files:
        path = secret.path
        if path is None:
            yield SecretResult(secret, Outcome.UNSUPPORTED)
            continue
        try:
            if _is_device(path):
                result = SecretResult(secret, Outcome.DISABLED)
            elif os.path.lexists(path):
                result = _kept(secret, path)
            else:
                generated = generate_secret(secret.name)
                _ensure_folder(path.parent)
                if _write_new_file(path, generated.content):
                    result = SecretResult(
                        secret,
                        Outcome.CREATED,
                        api_keys=generated.api_keys,
                        needs_value=generated.needs_value,
                    )
                else:
                    result = _kept(secret, path)
        except OSError as exc:
            raise SecretsError(f"Secret {secret.name}: {exc}") from exc
        yield result


def _display(path: Path, project_dir: Path) -> str:
    """Show ``path`` relative to ``project_dir`` when it is inside it."""
    if path.is_relative_to(project_dir):
        return f"./{path.relative_to(project_dir).as_posix()}"
    return str(path)


def _describe(result: SecretResult, project_dir: Path, folder: Path) -> str:
    """Return the line that tells the user what happened to one secret."""
    secret = result.secret
    if secret.path is None:
        return f"Skipped {secret.name}: it isn't read from a file."
    where = _display(secret.path, project_dir)
    if result.outcome is Outcome.DISABLED:
        message = f"Skipped {secret.name}: it points to {where}, an empty value."
        if secret.variable:
            suggestion = _display(folder / secret.name, project_dir)
            message += (
                f" To supply one, set {secret.variable}={suggestion} in .env,"
                " run `make secrets` again and fill in the new file."
            )
        return message
    if result.outcome is Outcome.KEPT:
        message = f"Kept    {where} (already exists)"
    else:
        message = f"Created {where}"
    if result.needs_value:
        message += " - empty, needs filling in"
    return message


def _warn_about_open_folders(
    results: Iterable[SecretResult], project_dir: Path
) -> None:
    """Warn when a folder that received a secret is open to other users."""
    folders = {
        result.secret.path.parent
        for result in results
        if result.outcome is Outcome.CREATED and result.secret.path is not None
    }
    for folder in sorted(folders):
        mode = stat.S_IMODE(folder.stat().st_mode)
        if mode & 0o077:
            where = _display(folder, project_dir)
            print(
                f"Warning: {where} has mode {mode:o}, so other users may read "
                f"the secrets in it. Run `chmod 700 {where}` to restrict it.",
                file=sys.stderr,
            )


def _print_api_keys(results: Iterable[SecretResult]) -> None:
    """Print newly created plaintext API keys."""
    for result in results:
        if not result.api_keys:
            continue
        print(
            "\nAPI keys, shown only this once. Save them now; "
            "only their hashes are stored:"
        )
        for role, key in result.api_keys.items():
            print(f"  {role.value:<9} ({API_KEY_TIER}): {key}")


def main(argv: list[str] | None = None) -> int:
    """Create the missing secret files and report what happened.

    Args:
        argv: Command-line arguments. Defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--compose-file",
        type=Path,
        default=PROD_COMPOSE_FILE,
        help="Compose file whose secrets to create (default: %(default)s)",
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        help="Base for relative paths and .env (default: the Compose file's folder)",
    )
    parser.add_argument(
        "--env-file", type=Path, help="Env file to read instead of .env"
    )
    args = parser.parse_args(argv)
    project_dir = (args.project_dir or args.compose_file.parent).absolute()

    results: list[SecretResult] = []
    try:
        env = compose_environment(project_dir, env_file=args.env_file)
        secret_files = load_secret_files(
            args.compose_file, project_dir=project_dir, env=env
        )
        if not secret_files:
            print(f"No secrets declared in {args.compose_file}.")
            return 0
        folder = next(
            (
                secret.path.parent
                for secret in secret_files
                if secret.path is not None and not _is_device(secret.path)
            ),
            project_dir / "secrets",
        )
        for result in create_secret_files(secret_files):
            results.append(result)
            print(_describe(result, project_dir, folder))
        _warn_about_open_folders(results, project_dir)
    except SecretsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        _print_api_keys(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
