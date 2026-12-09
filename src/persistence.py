"""Shared JSON persistence primitives for user-editable configuration."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, TypeVar


class PersistenceValidationError(ValueError):
    """Raised when JSON has the wrong shape for a persisted domain value."""


EXPECTED_READ_ERRORS = (
    FileNotFoundError,
    json.JSONDecodeError,
    UnicodeDecodeError,
    OSError,
    PersistenceValidationError,
)


# On Windows a file another process has open can't be replaced until it is
# closed: training saves a pilot while the game may be loading it for a
# battle, which takes a moment. Replacing tries again for up to a second.
REPLACE_ATTEMPTS = 40
REPLACE_RETRY_SECONDS = 0.025


def replace_file(source: Path, destination: Path) -> None:
    """``os.replace``, tried again for a while if ``destination`` is held
    open by another process."""
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(REPLACE_RETRY_SECONDS)


def read_json(path: Path) -> Any:
    """Read one UTF-8 JSON document.

    I/O, decoding, and JSON errors deliberately propagate so a domain repository
    can apply its own compatibility fallback.
    """
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def atomic_write_json(path: Path, value: Any) -> None:
    """Write UTF-8 JSON without exposing a partially written target file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(value, file, indent=4)
            file.flush()
            os.fsync(file.fileno())
        replace_file(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except OSError:
                pass


# How long ``file_lock`` waits for another process to let go.
LOCK_WAIT_SECONDS = 5.0
LOCK_RETRY_SECONDS = 0.01


@contextmanager
def file_lock(path: Path, wait: float = LOCK_WAIT_SECONDS) -> Iterator[bool]:
    """Hold ``path`` (a lock file, made if missing) against other processes
    for the ``with`` block. It yields whether the lock was got: after
    ``wait`` seconds it goes ahead without it rather than hang, as a lock is
    only ever held for a read and a write. The system lets go of a lock when
    its process ends, so a crash leaves none behind."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+b")
    locked = False
    try:
        deadline = time.monotonic() + max(0.0, float(wait))
        while True:
            try:
                _lock_file(handle)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(LOCK_RETRY_SECONDS)
        yield locked
    finally:
        if locked:
            try:
                _unlock_file(handle)
            except OSError:
                pass
        handle.close()


if os.name == "nt":
    import msvcrt

    def _lock_file(handle) -> None:
        # Both sides lock the file's first byte.
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock_file(handle) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock_file(handle) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock_file(handle) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_copy_file(source: Path, destination: Path) -> None:
    """Copy one file without exposing a partially written destination."""
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with source.open("rb") as source_file, tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as destination_file:
            temporary_path = Path(destination_file.name)
            shutil.copyfileobj(source_file, destination_file)
            destination_file.flush()
            os.fsync(destination_file.fileno())
        replace_file(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except OSError:
                pass


T = TypeVar("T")


def require_object(value: Any, domain: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PersistenceValidationError(f"{domain} must be a JSON object")
    return value


def merge_validated_defaults(
    defaults: Mapping[str, T],
    loaded: Mapping[str, Any],
    validator: Callable[[str, Any], T],
) -> dict[str, T]:
    """Merge known fields, falling back per field when a value is invalid."""
    merged = dict(defaults)
    for key in defaults:
        if key not in loaded:
            continue
        try:
            merged[key] = validator(key, loaded[key])
        except PersistenceValidationError:
            pass
    return merged
