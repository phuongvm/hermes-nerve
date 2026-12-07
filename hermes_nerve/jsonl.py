"""Serialized JSONL persistence helpers.

Writes are serialized within the process and use an advisory file lock on
platforms that provide fcntl. Each record is encoded before the lock is taken,
then appended with O_APPEND so concurrent Hermes/Jev writers cannot interleave
JSON fragments.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback remains thread-safe.
    _fcntl = None

_LOCKS_GUARD = threading.Lock()
_LOCKS: dict[str, threading.RLock] = {}

DEFAULT_MAX_BYTES = 32 * 1024 * 1024  # 32 MiB per active JSONL file
DEFAULT_MAX_BACKUPS = 3


def _rotation_limits() -> tuple[int, int]:
    """Return (max_bytes, max_backups) from environment, falling back to safe defaults.

    Setting HERMES_NERVE_JSONL_MAX_BYTES=0 disables rotation completely.
    """
    raw_bytes = os.getenv("HERMES_NERVE_JSONL_MAX_BYTES", "").strip()
    if raw_bytes:
        try:
            max_bytes = max(0, int(raw_bytes))
        except ValueError:
            max_bytes = DEFAULT_MAX_BYTES
    else:
        max_bytes = DEFAULT_MAX_BYTES

    raw_backups = os.getenv("HERMES_NERVE_JSONL_MAX_BACKUPS", "").strip()
    if raw_backups:
        try:
            max_backups = max(1, min(20, int(raw_backups)))
        except ValueError:
            max_backups = DEFAULT_MAX_BACKUPS
    else:
        max_backups = DEFAULT_MAX_BACKUPS
    return max_bytes, max_backups


def _backup_path(selected: Path, index: int) -> Path:
    return selected.with_name(f"{selected.name}.{index}")


def _maybe_rotate_locked(selected: Path) -> bool:
    """Rotate `selected` when its size meets or exceeds max_bytes.

    Must be called while holding `_lock_for(selected)`. Best-effort on Windows/NFS:
    any OSError (e.g., transient file sharing lock) leaves the file untouched so
    the subsequent append never fails.
    """
    max_bytes, max_backups = _rotation_limits()
    if max_bytes <= 0:
        return False
    try:
        st = selected.stat()
    except OSError:
        return False
    if st.st_size < max_bytes:
        return False
    try:
        oldest = _backup_path(selected, max_backups)
        if oldest.exists():
            try:
                oldest.unlink()
            except OSError:
                pass
        for idx in range(max_backups - 1, 0, -1):
            src = _backup_path(selected, idx)
            if src.exists():
                os.replace(str(src), str(_backup_path(selected, idx + 1)))
        os.replace(str(selected), str(_backup_path(selected, 1)))
        return True
    except OSError:
        return False


def _lock_for(path: Path) -> threading.RLock:
    key = str(path.expanduser().resolve(strict=False))
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[key] = lock
        return lock


def append_jsonl(path: Path, record: dict[str, Any]) -> Path:
    selected = Path(path).expanduser()
    selected.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(record, sort_keys=True, ensure_ascii=False, default=str) + "\n").encode("utf-8")
    lock = _lock_for(selected)
    with lock:
        _maybe_rotate_locked(selected)
        fd = os.open(str(selected), os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            if _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_EX)
            view = memoryview(payload)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("short JSONL append")
                view = view[written:]
        finally:
            if _fcntl is not None:
                try:
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)
    return selected


def append_jsonl_many(
    path: Path,
    records: list[dict[str, Any]],
    *,
    must_exist: bool = False,
    require_parent: bool = False,
) -> Path:
    selected = Path(path).expanduser()
    if not records:
        return selected
    if must_exist:
        flags = os.O_APPEND | os.O_WRONLY
    else:
        if require_parent and not selected.parent.is_dir():
            return selected
        selected.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
    payload = "".join(
        json.dumps(record, sort_keys=True, ensure_ascii=False, default=str) + "\n"
        for record in records
    ).encode("utf-8")
    lock = _lock_for(selected)
    with lock:
        if must_exist and not selected.exists():
            return selected
        rotated = _maybe_rotate_locked(selected)
        open_flags = (os.O_APPEND | os.O_CREAT | os.O_WRONLY) if rotated else flags
        try:
            fd = os.open(str(selected), open_flags, 0o600)
        except FileNotFoundError:
            if must_exist or require_parent:
                return selected
            raise
        try:
            if _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_EX)
            view = memoryview(payload)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("short JSONL append")
                view = view[written:]
        finally:
            if _fcntl is not None:
                try:
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)
    return selected


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    selected = Path(path).expanduser()
    lock = _lock_for(selected)
    with lock:
        if not selected.exists():
            return []
        text = selected.read_text(encoding="utf-8", errors="replace")
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows
