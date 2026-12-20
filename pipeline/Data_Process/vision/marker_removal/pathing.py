"""Portable path serialization for marker-removal metadata."""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import hashlib
import json


def project_relative_path(project_root: Path, path: Path | str | None) -> str | None:
    """Return a project-contained path relative to ``project_root``.

    Paths outside the project stay unchanged so metadata does not silently lose
    a required external reference. Existing relative paths are also preserved.
    """

    if path is None:
        return None
    candidate = Path(path)
    if not candidate.is_absolute():
        return candidate.as_posix()
    try:
        return candidate.resolve().relative_to(Path(project_root).resolve()).as_posix()
    except ValueError:
        return str(candidate)


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def asset_sha256(path: Path) -> str:
    """Reuse large immutable model/code hashes across sessions in one process."""
    path = Path(path).resolve()
    stat = path.stat()
    return _asset_sha256(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=256)
def _asset_sha256(path: Path, size: int, mtime_ns: int, ctime_ns: int) -> str:
    return file_sha256(path)


def write_json(path: Path, payload: dict) -> None:
    """Publish metadata only after its complete contents have been written."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding="utf-8")
    temporary.replace(path)
