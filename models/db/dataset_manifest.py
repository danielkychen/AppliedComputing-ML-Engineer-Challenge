"""Content-hash helpers for immutable dataset versions."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from models.db.hashing import hash_local_file

_HASH_CACHE: dict[tuple[str, int, int, int], str] = {}


def _tree_fingerprint(target: Path) -> tuple[str, int, int, int]:
    """Return a cheap identity for cache lookup: path, files, bytes, max mtime."""
    if not target.exists():
        return (str(target.resolve()), -1, -1, -1)
    if target.is_file():
        stat = target.stat()
        return (str(target.resolve()), 1, int(stat.st_size), int(stat.st_mtime_ns))
    files = 0
    size_bytes = 0
    max_mtime = 0
    for child in target.rglob("*"):
        if not child.is_file():
            continue
        stat = child.stat()
        files += 1
        size_bytes += int(stat.st_size)
        max_mtime = max(max_mtime, int(stat.st_mtime_ns))
    return (str(target.resolve()), files, size_bytes, max_mtime)


def _hash_entry(path: Path, relative: str) -> tuple[str, int, str]:
    digest = hash_local_file(path)
    return relative, digest.size_bytes, digest.sha256


def compute_dataset_content_hash(root: str | Path) -> str:
    """Return a SHA-256 manifest hash for a dataset root.

    The manifest lists relative POSIX paths, sizes, and per-file SHA-256
    digests. A missing root hashes a stable ``missing:<path>`` marker so seed
    can register before data is downloaded.

    Args:
        root: Dataset directory or file.

    Returns:
        Lowercase hex SHA-256 of the manifest.
    """
    target = Path(root)
    fingerprint = _tree_fingerprint(target)
    cached = _HASH_CACHE.get(fingerprint)
    if cached is not None:
        return cached

    digest = hashlib.sha256()
    if not target.exists():
        digest.update(f"missing:{target.resolve()}".encode())
        value = digest.hexdigest()
        _HASH_CACHE[fingerprint] = value
        return value

    entries: list[tuple[str, int, str]] = []
    if target.is_file():
        entries.append(_hash_entry(target, target.name))
    else:
        files = sorted(path for path in target.rglob("*") if path.is_file())
        if len(files) >= 32:
            with ThreadPoolExecutor() as pool:
                entries = list(
                    pool.map(
                        lambda child: _hash_entry(
                            child, child.relative_to(target).as_posix()
                        ),
                        files,
                    )
                )
        else:
            entries = [
                _hash_entry(child, child.relative_to(target).as_posix())
                for child in files
            ]
        entries.sort(key=lambda item: item[0])

    for relative, size_bytes, sha256 in entries:
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(str(size_bytes).encode())
        digest.update(b"\0")
        digest.update(sha256.encode())
        digest.update(b"\n")
    value = digest.hexdigest()
    _HASH_CACHE[fingerprint] = value
    return value
