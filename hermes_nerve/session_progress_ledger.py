"""Session progress ledger: carry verified turn progress across transport drops.

A turn that already produced a task-relevant mutation and a passing test must
not lose that evidence when the upstream stream drops mid-turn or a watchdog
cuts it. ``SessionProgressLedger`` persists a ``SessionProgressRecord`` keyed by
``LedgerKey(session_id, goal_hash, target_paths_digest, repo_tree_sha)`` with a
7200s TTL. The record is inherited only when every key component and every
mutated file digest still matches the working tree; any drift purges it.

No provider calls. Storage is a single JSON document so a process restart can
recover it; writes are atomic (temp file + ``os.replace``).

The ledger only carries *already verified* turn evidence. It never authorizes
a release: an unchanged ``repo_tree_sha`` is not a host ``VerificationReceipt``
and must never substitute for ``release_receipt_verified`` (AGENTS.md section 13).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .paths import hermes_home

LEDGER_TTL_SECONDS = 7200.0
LEDGER_SCHEMA = "hermes-nerve-session-progress-ledger/v1"
TURN_OUTCOMES = ("COMPLETED", "TRANSPORT_ABORTED", "WATCHDOG_ABORTED", "USER_INTERRUPTED")
INHERITABLE_OUTCOMES = frozenset({"TRANSPORT_ABORTED", "WATCHDOG_ABORTED"})

_WS_RE = re.compile(r"\s+")
_NERVE_RUNTIME_FILENAMES = frozenset({
    "session-progress-ledger.json", "nervous.jsonl", "nervous-events.jsonl",
    "outcomes.jsonl", "policy-memory.json", "gate-events.jsonl", "preferences.json",
})
_IGNORED_WALK_DIRS = frozenset({
    ".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules", ".mypy_cache", ".ruff_cache",
})
_MAX_FALLBACK_FILES = 512


def default_ledger_path() -> Path:
    explicit = str(os.getenv("HERMES_NERVE_SESSION_PROGRESS_LEDGER") or "").strip()
    return Path(explicit).expanduser() if explicit else hermes_home() / "nerve" / "session-progress-ledger.json"


def goal_hash(task_text: str) -> str:
    """SHA-256 of the whitespace/case-normalized task statement."""
    normalized = _WS_RE.sub(" ", str(task_text or "")).strip().casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def target_paths_digest(paths: tuple[str, ...] | list[str]) -> str:
    canonical = sorted({str(p).replace("\\", "/").strip() for p in paths if str(p).strip()})
    return hashlib.sha256("\n".join(canonical).encode("utf-8")).hexdigest()


def path_digests(paths: tuple[str, ...] | list[str]) -> dict[str, str]:
    """``canonical_path -> sha256`` for each path (empty string when absent)."""
    out: dict[str, str] = {}
    for raw in paths:
        path = str(raw or "").replace("\\", "/").strip()
        if not path:
            continue
        try:
            out[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            out[path] = ""
    return out


def _is_nerve_runtime_file(name_or_path: str) -> bool:
    norm = str(name_or_path or "").replace("\\", "/").strip()
    base = norm.rsplit("/", 1)[-1]
    return base in _NERVE_RUNTIME_FILENAMES or ".tmp." in base


def _extract_porcelain_path(line: str) -> str:
    if line.startswith(("? ", "! ")):
        return line[2:].strip().strip('"')
    if line.startswith("1 "):
        parts = line.split(" ", 8)
        return parts[8].strip().strip('"') if len(parts) > 8 else ""
    if line.startswith("2 "):
        parts = line.split(" ", 9)
        return parts[9].split("\t", 1)[0].strip().strip('"') if len(parts) > 9 else ""
    if line.startswith("u "):
        parts = line.split(" ", 10)
        return parts[10].strip().strip('"') if len(parts) > 10 else ""
    return ""


def repo_tree_state(root: Path | str | None = None) -> list[str]:
    """Capture git HEAD + porcelain v2 + dirty file hashes, or directory hash fallback."""
    base = Path(root) if root is not None else Path.cwd()
    use_git = (base / ".git").exists()
    if not use_git:
        try:
            top = subprocess.run(
                ["git", "-C", str(base), "rev-parse", "--is-inside-work-tree"],
                capture_output=True, text=True, timeout=2.0, check=False,
            )
            if top.returncode == 0:
                ign = subprocess.run(
                    ["git", "-C", str(base), "check-ignore", "-q", "."],
                    capture_output=True, text=True, timeout=2.0, check=False,
                )
                use_git = ign.returncode != 0
        except (OSError, subprocess.SubprocessError):
            use_git = False
    if use_git:
        try:
            head_proc = subprocess.run(
                ["git", "-C", str(base), "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=2.0, check=False,
            )
            status_proc = subprocess.run(
                [
                    "git", "-C", str(base), "-c", "status.relativePaths=true",
                    "-c", "core.quotePath=false", "status", "--porcelain=v2",
                    "--untracked-files=all", "--", ".",
                ],
                capture_output=True, text=True, timeout=3.0, check=False,
            )
            if status_proc.returncode == 0:
                head_sha = head_proc.stdout.strip() if head_proc.returncode == 0 else "UNBORN"
                rows = [f"head:{head_sha}"]
                for raw_line in sorted(status_proc.stdout.splitlines()):
                    line = raw_line.strip()
                    if not line:
                        continue
                    rel_path = _extract_porcelain_path(line)
                    if rel_path and _is_nerve_runtime_file(rel_path):
                        continue
                    rows.append(f"porcelain:{line}")
                    if rel_path:
                        fpath = base / rel_path
                        try:
                            digest = hashlib.sha256(fpath.read_bytes()).hexdigest() if fpath.is_file() else ""
                        except OSError:
                            digest = ""
                        rows.append(f"dirty:{rel_path}={digest}")
                return rows
        except (OSError, subprocess.SubprocessError):
            pass
    rows = ["head:NO_GIT"]
    count = 0
    try:
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _IGNORED_WALK_DIRS)
            for fname in sorted(files):
                if _is_nerve_runtime_file(fname):
                    continue
                fpath = Path(dirpath) / fname
                try:
                    rel = fpath.relative_to(base).as_posix()
                    digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
                except (OSError, ValueError):
                    continue
                rows.append(f"tree:{rel}={digest}")
                count += 1
                if count >= _MAX_FALLBACK_FILES:
                    return rows
    except OSError:
        pass
    return rows


def repo_tree_sha(path_hashes: dict[str, str], *, root: Path | str | None = None) -> str:
    """Deterministic SHA-256 of (HEAD SHA + git status --porcelain=v2 + target/mutated file SHA-256s)."""
    rows = repo_tree_state(root=root)
    rows.extend(f"target:{k}={v}" for k, v in sorted(path_hashes.items()))
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LedgerKey:
    session_id: str
    goal_hash: str
    target_paths_digest: str
    repo_tree_sha: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "LedgerKey":
        return cls(
            session_id=str(raw.get("session_id") or ""),
            goal_hash=str(raw.get("goal_hash") or ""),
            target_paths_digest=str(raw.get("target_paths_digest") or ""),
            repo_tree_sha=str(raw.get("repo_tree_sha") or ""),
        )


@dataclass(frozen=True)
class SessionProgressRecord:
    key: LedgerKey
    relevant_mutation_attempts: int
    verified_test_passes: int
    mutated_path_hashes: dict[str, str]
    last_turn_outcome: str
    verified_at_epoch: float
    expires_at_epoch: float
    schema_version: int = 1
    turn_id: str = ""

    def expired(self, *, now: float) -> bool:
        return float(now) >= self.expires_at_epoch

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "key": self.key.as_dict(),
            "relevant_mutation_attempts": int(self.relevant_mutation_attempts),
            "verified_test_passes": int(self.verified_test_passes),
            "mutated_path_hashes": dict(sorted(self.mutated_path_hashes.items())),
            "last_turn_outcome": self.last_turn_outcome,
            "verified_at_epoch": float(self.verified_at_epoch),
            "expires_at_epoch": float(self.expires_at_epoch),
            "turn_id": self.turn_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SessionProgressRecord":
        hashes = raw.get("mutated_path_hashes")
        return cls(
            key=LedgerKey.from_dict(raw.get("key") or {}),
            relevant_mutation_attempts=int(raw.get("relevant_mutation_attempts") or 0),
            verified_test_passes=int(raw.get("verified_test_passes") or 0),
            mutated_path_hashes={str(k): str(v) for k, v in (hashes or {}).items()} if isinstance(hashes, dict) else {},
            last_turn_outcome=str(raw.get("last_turn_outcome") or ""),
            verified_at_epoch=float(raw.get("verified_at_epoch") or 0.0),
            expires_at_epoch=float(raw.get("expires_at_epoch") or 0.0),
            schema_version=int(raw.get("schema_version") or 1),
            turn_id=str(raw.get("turn_id") or ""),
        )


@dataclass
class ProgressSnapshot:
    """What a new turn needs to decide whether it may inherit ledger progress.

    Built from the goal hash and the requested target paths; digests are read
    from disk at construction time, so build one at turn start (baseline) and
    again when sealing the turn (post-mutation tree).
    """

    goal_hash: str
    requested_paths: tuple[str, ...]
    target_paths_digest: str = field(init=False)
    path_hashes: dict[str, str] = field(init=False)
    repo_tree_sha: str = field(init=False)

    def __post_init__(self) -> None:
        self.target_paths_digest = target_paths_digest(self.requested_paths)
        self.path_hashes = path_digests(self.requested_paths)
        self.repo_tree_sha = repo_tree_sha(self.path_hashes)

    def key(self, session_id: str) -> LedgerKey:
        return LedgerKey(
            session_id=str(session_id or ""),
            goal_hash=self.goal_hash,
            target_paths_digest=self.target_paths_digest,
            repo_tree_sha=self.repo_tree_sha,
        )


class SessionProgressLedger:
    """One record per session, persisted as a JSON document."""

    def __init__(self, *, path: Path | None = None, clock: Callable[[], float] | None = None,
                 ttl_seconds: float = LEDGER_TTL_SECONDS) -> None:
        self._path = path
        self._clock = clock or time.time
        self.ttl_seconds = float(ttl_seconds)

    @property
    def path(self) -> Path:
        return self._path or default_ledger_path()

    def _now(self) -> float:
        return float(self._clock())

    def _load(self) -> dict[str, dict[str, Any]]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        records = raw.get("records") if isinstance(raw, dict) else None
        return dict(records) if isinstance(records, dict) else {}

    def _save(self, records: dict[str, dict[str, Any]]) -> None:
        payload = {"schema": LEDGER_SCHEMA, "records": records}
        path = self.path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            return

    def record(self, *, session_id: str, turn_id: str, snapshot: ProgressSnapshot,
               relevant_mutation_attempts: int, verified_test_passes: int,
               last_turn_outcome: str) -> SessionProgressRecord | None:
        """Persist verified progress for ``session_id``; drop any prior record when nothing is verified."""
        sid = str(session_id or "")
        if not sid:
            return None
        if relevant_mutation_attempts <= 0 and verified_test_passes <= 0:
            self.invalidate(sid)
            return None
        now = self._now()
        entry = SessionProgressRecord(
            key=snapshot.key(sid),
            relevant_mutation_attempts=int(relevant_mutation_attempts),
            verified_test_passes=int(verified_test_passes),
            mutated_path_hashes=dict(snapshot.path_hashes),
            last_turn_outcome=str(last_turn_outcome or ""),
            verified_at_epoch=now,
            expires_at_epoch=now + self.ttl_seconds,
            turn_id=str(turn_id or ""),
        )
        records = self._load()
        records[sid] = entry.as_dict()
        self._save(records)
        return entry

    def lookup(self, session_id: str) -> SessionProgressRecord | None:
        """Return the live record for ``session_id`` or None (expired records are purged)."""
        sid = str(session_id or "")
        records = self._load()
        raw = records.get(sid)
        if not isinstance(raw, dict):
            return None
        try:
            entry = SessionProgressRecord.from_dict(raw)
        except (TypeError, ValueError):
            self.invalidate(sid)
            return None
        if entry.schema_version != 1 or entry.expired(now=self._now()):
            self.invalidate(sid)
            return None
        return entry

    def invalidate(self, session_id: str) -> None:
        sid = str(session_id or "")
        records = self._load()
        if sid in records:
            records.pop(sid, None)
            self._save(records)

    def inherit(self, *, session_id: str, snapshot: ProgressSnapshot,
                continuation: bool) -> tuple[SessionProgressRecord | None, str]:
        """Return ``(record, reason)``; ``record`` is None when nothing may be inherited.

        Inheritance requires an unexpired record whose key equals the new turn's
        key, whose mutated-file digests still match the disk, and whose previous
        turn was an abort (``TRANSPORT_ABORTED`` / ``WATCHDOG_ABORTED``) or whose
        new prompt is a standing-goal continuation. A mismatch purges the record.
        """
        sid = str(session_id or "")
        entry = self.lookup(sid)
        if entry is None:
            return None, "no-record"
        current = snapshot.key(sid)
        if entry.key.goal_hash != current.goal_hash:
            self.invalidate(sid)
            return None, "goal-changed"
        if entry.key.target_paths_digest != current.target_paths_digest:
            self.invalidate(sid)
            return None, "targets-changed"
        if entry.key.repo_tree_sha != current.repo_tree_sha or any(
            path_digests((p,)).get(p, "") != digest for p, digest in entry.mutated_path_hashes.items()
        ):
            self.invalidate(sid)
            return None, "file-drift"
        if entry.last_turn_outcome not in INHERITABLE_OUTCOMES and not continuation:
            # A completed turn followed by a fresh (identical) prompt is new work.
            self.invalidate(sid)
            return None, "new-prompt"
        return entry, "inherited"

__all__ = [
    "INHERITABLE_OUTCOMES",
    "LEDGER_SCHEMA",
    "LEDGER_TTL_SECONDS",
    "LedgerKey",
    "ProgressSnapshot",
    "SessionProgressLedger",
    "SessionProgressRecord",
    "TURN_OUTCOMES",
    "default_ledger_path",
    "goal_hash",
    "path_digests",
    "repo_tree_sha",
    "repo_tree_state",
    "target_paths_digest",
]
