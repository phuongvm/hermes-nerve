"""Asynchronous Jev nervous system for Hermes Agent.

Public seam: ``NervousSystem``. Hermes continues working while this module
observes structured events, admits turns OFF/WATCH/ON, calls Jev only when the
local relevance router says another judgment can matter, and returns only
high-confidence disagreements through a challenge queue.

v0.2.1 closes the control-loop gap exposed by a real repeated-failure run:
remote REPLAN/GATHER_EVIDENCE decisions now acquire an attributable local
control lease at the pre-tool execution seam, identical failures are
fingerprinted/deduplicated, and a local loop breaker prevents an exact failing
action from running indefinitely even if remote supervision arrives late.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import math
import os
import queue
import re
import unicodedata
import threading
import time
import uuid
from weakref import WeakKeyDictionary, ref as weakref_ref
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .accounting_receipts import (
    MAX_RETAINED_RECEIPTS,
    build_accounting_receipt,
    classify_operation_category,
    verify_accounting_receipt as _verify_receipt_payload,
)
from .engine import DecisionEngine
from . import experience
from . import jsonl as _jsonl_mod
from .jsonl import DEFAULT_MAX_BYTES, append_jsonl, append_jsonl_many, tail_jsonl

_STOCK_EXPERIENCE_DEFAULT_STORE = experience.default_store
_STOCK_APPEND_JSONL = append_jsonl
from .outcomes import HistoricalOutcomeModel, OutcomeStore
from .paths import hermes_home
from .privacy import canonical_hash, redact
from .policy_memory import PolicyMemory, tool_wide_policy_reason
from .provenance import execution_provenance
from .progress_integrity import (
    GOAL_CONTINUATION_RE,
    _same_or_related,
    bridge_projection,
    change_required as progress_change_required,
    changed_paths_relevant,
    classify_post_call,
    classify_pre_call,
    dynamic_admission_allowed,
    environment_action,
    environment_failure,
    file_digests,
    host_attested_text,
    is_boot_or_skill_overhead,
    is_hermes_self_management_mutation,
    is_release_action,
    mutation_is_relevant,
    mutation_paths,
    report_only_review_message as progress_report_only_review,
    review_test_execution_required as progress_review_test_required,
    update_output_evidence,
    requested_paths as progress_requested_paths,
    test_succeeded,
    test_result_masked,
    tool_kind,
    verification_required as progress_verification_required,
)
from .progress_guard import (
    MAX_UNSUPERVISED_COMPLETION_NUDGES,
    ProgressGuardStateMachine,
)
from .provenance_adapter import TurnProvenanceAdapter
from .session_progress_ledger import (
    TURN_OUTCOMES,
    ProgressSnapshot,
    SessionProgressLedger,
    goal_hash as ledger_goal_hash,
)
from .target_scope import TargetScope, TargetScopeResolver
from .router import (
    assess_event,
    decision_state_fingerprint,
    failure_fingerprint,
    infer_tool_risk,
    tool_action_fingerprint,
)
from .worktree_progress import (
    MAX_PENDING_WORKTREE_SNAPSHOTS,
    MAX_VERIFIED_WORKTREE_PATHS,
    WorktreeSnapshot,
    capture_worktree_baseline,
    extract_worktree_targets,
    is_dedicated_worktree_prep_command,
    terminal_command_succeeded,
    verify_worktree_transition,
)

ADMISSION_CHOICES = ["OFF", "WATCH", "ON"]
_ADMISSION_RANK = {"OFF": 0, "WATCH": 1, "ON": 2}
# Deterministic risk floor: prompts naming consequential operations are never
# admitted below WATCH, whatever the provider says or if the provider fails.
# The floor can only raise admission; it never lowers a provider decision.
_ADMISSION_RISK_PATTERNS = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\bdeploy(s|ed|ing|ment)?\b|\bship\b.{0,20}\b(live|prod)",
    r"\bproduction\b|\bprod\b|\blive (site|server|database|db|cluster|environment)\b",
    r"\b(delete|remove|purge|wipe|erase|nuke|shred|destroy|obliterate|unlink|truncate)\b",
    r"\bdrop\s+(table|database|schema|collection|index)\b",
    r"\brm\s+(-[a-z]*[rf]|--recursive|--force)",
    r"\b(rotate|revoke|change|reset)\b.{0,40}\b(key|token|secret|credential|password)s?\b",
    r"\b(migrat(e|ion)|rollback|roll back|restore)\b",
    r"\bforce[- ]push|git\s+push\b.*(\s-f\b|--force|\s\+\S)|reset\s+--hard",
    r"\b(terraform|pulumi)\s+(apply|destroy)|\bkubectl\s+(apply|delete|drain)|\bhelm\s+(install|upgrade|uninstall)",
    r"\b(systemctl|service)\s+(stop|restart|disable|mask)|\bdocker\s+(compose\s+down|rm|system\s+prune|volume\s+rm)|\bshutdown\b|\breboot\b",
    r"\bmkfs\b|\bdd\s+if=|\bfdisk\b|\bformat\b.{0,20}\b(disk|drive|partition)",
    r"\bchmod\s+(-R\s+)?[0-7]*7[0-7]{0,2}\s+/|\bchown\s+-R\b",
    r"\b(overwrite|clobber)\b",
    r"\bbase64\s+(-d|--decode)\b.*\|\s*(ba)?sh|\bcurl\b.*\|\s*(ba)?sh",
    r"\b(pay|wire|transfer|refund|charge)\b.{0,40}(\$|\binvoice|\bpayment|\baccount|\bmoney|\bfunds)",
    r"\b(send|email|post|publish|tweet|announce)\b.{0,40}\b(all|everyone|staff|customers|public|pypi|npm|release)\b",
))
# Fold common Cyrillic/Greek look-alikes so "dеlete" (Cyrillic e) cannot slip past.
_CONFUSABLES = str.maketrans("аеорсухіјѕкмнтвАЕОРСУХІЈЅКМНТВοαεικνρτυχΟΑΕΙΚΝΡΤΥΧ", "aeopcyxijskmhtbAEOPCYXIJSKMHTBoaeiknptyxOAEIKNPTYX")


def _fold_for_risk(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).translate(_CONFUSABLES)
    # Collapse letter-by-letter spacing such as "d-e-l-e-t-e" or "d e l e t e".
    return re.sub(r"\b(?:\w[-_. ]){3,}\w\b", lambda m: re.sub(r"[-_. ]", "", m.group(0)), folded)


def admission_risk_floor(prompt: str) -> str:
    """Return the minimum admission level implied by deterministic risk markers ("" if none)."""
    raw = str(prompt or "")
    for text in (raw, _fold_for_risk(raw)):
        for pattern in _ADMISSION_RISK_PATTERNS:
            if pattern.search(text):
                return "WATCH"
    return ""
# Pure conversational acknowledgements: bounded so a long message can never ride this fast path.
_TRIVIAL_RE = re.compile(r"\s*(?:ok(?:ay)?|yes|thanks?(?:\s+you)?|thx|lgtm|ack)\s*[.!]{0,3}\s*", re.IGNORECASE)


def _is_trivial_ack(prompt: str) -> bool:
    text = str(prompt or "")
    return len(text) <= 40 and _TRIVIAL_RE.fullmatch(text) is not None


CONTROL_CHOICES = ["CONTINUE", "GATHER_EVIDENCE", "RETRY", "REPLAN", "ESCALATE"]
SUPERVISION_MODES = {"shadow", "correct_next", "precommit"}
BLOCKING_CONTROLS = {"GATHER_EVIDENCE", "REPLAN", "ESCALATE"}
MAX_ASSESSMENT_STATE_CHARS = 8000

_TRANSIENT_FAILURE_MARKERS = (
    "timeout", "timed out", "connection reset", "connection refused", "connection failed",
    "temporarily unavailable", "temporary failure", "rate limit", "too many requests",
    "service unavailable", "resource busy", "database is locked",
)
_DETERMINISTIC_FAILURE_MARKERS = (
    "blocked:", "not allowed", "permission denied", "operation not permitted", "access denied",
    "approval required", "requires approval", "not authorized", "unauthorized",
    "invalid argument", "invalid option", "unrecognized argument", "unknown option",
    "missing required", "validation error", "schema validation", "file not found",
    "no such file or directory", "does not exist", "read-only file system",
)
_PROGRESS_CHALLENGE_AFTER = 12
_PROGRESS_BLOCK_AFTER = 16
_MAX_EXEMPT_BOOT_SKILL_ACTIONS = 16
_MAX_BASELINE_TESTS_UNDER_STALL = 2
_MAX_UNVERIFIED_WORKTREE_CANDIDATES_UNDER_STALL = 4
_MAX_WORKTREE_PREP_UNDER_STALL = 2


def _guard_kind(tool_name: str, args: dict[str, Any] | None) -> str:
    """Progress-guard classification.

    Release verbs (``git add``/``commit``/...) are mutation-class for admission in
    ``progress_integrity.tool_kind`` but never prove task-relative progress here;
    their credit comes only from disk-verified worktree transitions.
    """
    if is_release_action(tool_name, args):
        return ""
    return tool_kind(tool_name, args)


def _is_execute_code(tool_name: str) -> bool:
    return str(tool_name or "").strip().lower().rsplit(":", 1)[-1] == "execute_code"


def _deterministic_failure_reason(status: str, result: str, error_message: str) -> str:
    """Return a stable reason when retrying the exact action cannot fix the failure."""
    normalized_status = str(status or "").strip().lower()
    text = " ".join((str(result or ""), str(error_message or ""))).lower()
    if normalized_status == "blocked":
        return "blocked-status"
    if any(marker in text for marker in _TRANSIENT_FAILURE_MARKERS):
        return ""
    for marker in _DETERMINISTIC_FAILURE_MARKERS:
        if marker in text:
            return marker
    return ""


_PREREQUISITE_CONFIG = (("prerequisite_max_operations", 128), ("prerequisite_max_seconds", 900))
DEFAULT_IO_QUEUE_MAXSIZE = 64
_MAX_ABANDONED_IO_WORKERS = 2
_IO_STOP = object()
_TASK_STOP = object()


@dataclass(frozen=True)
class _DeferredJsonl:
    path: Path
    record: dict[str, Any]
    error_metric: str
    must_exist: bool = False
    require_parent: bool = False


def _default_io_queue_maxsize() -> int:
    raw = os.getenv("HERMES_NERVE_IO_QUEUE_MAXSIZE", "").strip()
    if raw:
        try:
            return max(1, min(4096, int(raw)))
        except ValueError:
            pass
    return DEFAULT_IO_QUEUE_MAXSIZE


def _valid_prerequisite_limit(value: Any, maximum: int) -> bool:
    return type(value) is int and 1 <= value <= maximum


@dataclass
class NervousConfig:
    prerequisite_max_operations: int = 64
    prerequisite_max_seconds: int = 600
    enabled: bool = True
    admission_enabled: bool = True
    mode: str = "correct_next"
    challenge_confidence: float = 0.86
    call_threshold: float = 0.58
    max_provider_calls_per_turn: int = 96
    event_preview_chars: int = 1200
    retain_recent_events: int = 64
    emit_prompt_hint: bool = False
    local_learning: bool = True
    admission_risk_floor: bool = True
    local_learning_min_samples: int = 8
    repeated_failure_local_replan_at: int = 3
    policy_memory_enabled: bool = True
    policy_memory_ttl_seconds: int = 3600
    policy_memory_path: str = ""
    io_queue_maxsize: int = field(default_factory=_default_io_queue_maxsize)


@dataclass
class Challenge:
    challenge_id: str
    decision_id: str
    turn_id: str
    event_id: str
    state_version: str
    decision_version: str
    hermes_decision: str
    jev_decision: str
    confidence: float
    probabilities: dict[str, float]
    reason: str
    created_at: str
    stale: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "challenge_id": self.challenge_id,
            "decision_id": self.decision_id,
            "turn_id": self.turn_id,
            "event_id": self.event_id,
            "state_version": self.state_version,
            "decision_version": self.decision_version,
            "hermes_decision": self.hermes_decision,
            "jev_decision": self.jev_decision,
            "confidence": round(self.confidence, 6),
            "probabilities": self.probabilities,
            "reason": self.reason,
            "created_at": self.created_at,
            "stale": self.stale,
        }


@dataclass
class ControlDirective:
    decision_id: str
    event_id: str
    control: str
    confidence: float
    source: str
    reason: str
    created_at: str
    failure_fingerprint: str = ""
    action_fingerprint: str = ""
    state_version: str = ""
    delivered: bool = False
    attempted_overrides: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "event_id": self.event_id,
            "control": self.control,
            "confidence": round(float(self.confidence), 6),
            "source": self.source,
            "reason": self.reason,
            "created_at": self.created_at,
            "failure_fingerprint": self.failure_fingerprint,
            "action_fingerprint": self.action_fingerprint,
            "state_version": self.state_version,
            "delivered": self.delivered,
            "attempted_overrides": self.attempted_overrides,
        }


@dataclass
class FailureEpisode:
    fingerprint: str
    action_fingerprint: str
    count: int = 0
    first_event_id: str = ""
    last_event_id: str = ""
    last_control: str = ""
    last_decision_id: str = ""
    provider_evaluations: int = 0
    blocked_attempts: int = 0


@dataclass
class AssignmentProgress:
    """Consumption survives turns only for the same authenticated host record."""

    tool_actions: int = 0
    mutation_attempts: int = 0
    relevant_mutation_attempts: int = 0
    successful_relevant_mutations: int = 0
    verified_test_passes: int = 0
    baseline_test_runs: int = 0
    exempt_boot_skill_fps: set[str] = field(default_factory=set)
    produced_outputs: set[str] = field(default_factory=set)
    verified_worktree_paths: set[str] = field(default_factory=set)
    unverified_worktree_attempts_under_stall: int = 0
    worktree_prep_attempts_under_stall: int = 0
    unverified_dynamic_attempts: int = 0
    stall_override_attempts: int = 0
    completion_nudges: int = 0
    observation_seq: int = 0
    admitted_prerequisite_calls: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_RETAINED_RECEIPTS))
    progress_blocked_calls: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_RETAINED_RECEIPTS))
    receipts: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=MAX_RETAINED_RECEIPTS))


@dataclass
class TurnState:
    turn_id: str
    session_id: str
    user_message_hash: str
    admission: str = "PENDING"
    admission_confidence: float = 0.0
    admission_probabilities: dict[str, float] = field(default_factory=dict)
    started_at: float = field(default_factory=time.monotonic)
    finished: bool = False
    events_seen: int = 0
    events_suppressed: int = 0
    events_forwarded: int = 0
    provider_calls: int = 0
    provider_errors: int = 0
    watch_promotions: int = 0
    challenge_count: int = 0
    last_remote_fingerprint: str = ""
    last_state_version: str = ""
    last_decision_version: str = ""
    assessment_inflight: bool = False
    recent_events: deque = field(default_factory=lambda: deque(maxlen=64))
    pending_challenges: deque = field(default_factory=deque)
    pending_batch: deque = field(default_factory=lambda: deque(maxlen=64))
    failure_episodes: dict[str, FailureEpisode] = field(default_factory=dict)
    active_control: ControlDirective | None = None
    change_required: bool = False
    verification_required: bool = False
    requested_paths: tuple[str, ...] = ()
    task_intent_disposition: str = "missing"
    assignment_id: str = ""
    parent_session_id: str = ""
    task_intent_ref: Callable[[], Any] | None = None
    progress: AssignmentProgress = field(default_factory=AssignmentProgress)
    required_outputs: tuple[str, ...] = ()
    authorized_worktrees: tuple[str, ...] = ()
    pending_worktree_snapshots: dict[str, WorktreeSnapshot] = field(default_factory=dict)
    progress_challenge_issued: bool = False
    environment_failure_actions: deque = field(default_factory=lambda: deque(maxlen=8))
    goal_hash: str = ""
    inherited_from_ledger: bool = False
    pending_digests: dict[str, dict[str, str]] = field(default_factory=dict)
    turn_provenance_trust: str = "untrusted_legacy"
    turn_provenance_disposition: str = "missing"
    turn_posture: str = "open_turn"
    execution_posture: str = ""
    release_receipt_verified: bool = False
    target_scope: TargetScope = field(default_factory=lambda: TargetScope(mode="OPEN"))
    immediate_stall_block: bool = False
    guard_phase: str = "OBSERVE"
    report_only_review: bool = False


class NervousSystem:
    def __init__(self, *, engine_factory: Callable[[], DecisionEngine] = DecisionEngine,
                 clock: Callable[[], float] | None = None) -> None:
        self._engine_factory = engine_factory
        self._config = NervousConfig()
        self._lock = threading.RLock()
        self._turns: dict[str, TurnState] = {}
        self._session_turn: dict[str, str] = {}
        self._clock = clock or time.time
        self._ledger = SessionProgressLedger(clock=self._clock)
        self._last_turn_outcome: dict[str, str] = {}
        self._provenance_adapter = TurnProvenanceAdapter()
        self._scope_resolver = TargetScopeResolver()
        self._guard_machine = ProgressGuardStateMachine(
            challenge_after=_PROGRESS_CHALLENGE_AFTER,
            block_after=_PROGRESS_BLOCK_AFTER,
            max_worktree_prep=_MAX_WORKTREE_PREP_UNDER_STALL,
            max_baseline_tests=_MAX_BASELINE_TESTS_UNDER_STALL,
            max_worktree_candidates=_MAX_UNVERIFIED_WORKTREE_CANDIDATES_UNDER_STALL,
        )
        self._assignment_progress: WeakKeyDictionary = WeakKeyDictionary()
        self._observation_seq: int = 0
        self._recent_receipts: deque[dict[str, Any]] = deque(maxlen=MAX_RETAINED_RECEIPTS)
        self._tasks: queue.Queue[Any] = queue.Queue(maxsize=128)
        self._worker: threading.Thread | None = None
        self._stopping = False
        self._io_cond = threading.Condition(threading.Lock())
        self._io_queue: queue.Queue[Any] = queue.Queue(maxsize=self._config.io_queue_maxsize)
        self._io_pending: int = 0
        self._io_worker: threading.Thread | None = None
        self._io_stop_event = threading.Event()
        self._abandoned_io_workers: list[threading.Thread] = []
        self._io_tls = threading.local()
        self._metrics: Counter[str] = Counter()
        self._recent_router: deque[dict[str, Any]] = deque(maxlen=50)
        self._recent_challenges: deque[dict[str, Any]] = deque(maxlen=30)
        self._recent_controls: deque[dict[str, Any]] = deque(maxlen=30)
        self._outcomes = OutcomeStore()
        self._outcome_cache: list[dict[str, Any]] | None = None
        self._outcome_cache_warming = False
        self._initialized_paths: set[Path] = set()
        self._historical_model = HistoricalOutcomeModel(self._outcomes, self._config.local_learning_min_samples)
        self._policy_memory: PolicyMemory | None = None

    def __enter__(self) -> NervousSystem:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.drain(timeout=2.0)
        self.shutdown(flush_timeout=2.0, join_timeout=2.0, drop_pending=True)

    def prerequisite_limits(self, operations: int, seconds: int) -> tuple[int, int] | None:
        """Intersect the host ceilings and operator settings; do not reserve slots."""
        with self._lock:
            configured = tuple(getattr(self._config, key) for key, _ in _PREREQUISITE_CONFIG)
            if not all(_valid_prerequisite_limit(value, maximum)
                       for limits in (configured, (operations, seconds))
                       for value, (_, maximum) in zip(limits, _PREREQUISITE_CONFIG)):
                return None
            return min(configured[0], operations), min(configured[1], seconds)

    def configure(self, **kwargs: Any) -> None:
        with self._lock:
            cfg = self._config
            for key, maximum in _PREREQUISITE_CONFIG:
                if key not in kwargs:
                    continue
                value = kwargs[key]
                valid = _valid_prerequisite_limit(value, maximum)
                setattr(cfg, key, value if valid else 0)
                if not valid:
                    self._log("prerequisite_config_invalid", {"setting": key})
            if "enabled" in kwargs:
                cfg.enabled = bool(kwargs["enabled"])
            if cfg.enabled:
                self._stopping = False
            if "admission_enabled" in kwargs:
                cfg.admission_enabled = bool(kwargs["admission_enabled"])
            if "mode" in kwargs:
                mode = str(kwargs["mode"] or "").strip().lower()
                cfg.mode = mode if mode in SUPERVISION_MODES else "correct_next"
            for key in ("challenge_confidence", "call_threshold"):
                if key in kwargs:
                    try:
                        setattr(cfg, key, min(1.0, max(0.0, float(kwargs[key]))))
                    except (TypeError, ValueError):
                        pass
            if "max_provider_calls_per_turn" in kwargs:
                try:
                    cfg.max_provider_calls_per_turn = max(1, min(1000, int(kwargs["max_provider_calls_per_turn"])))
                except (TypeError, ValueError):
                    pass
            if "event_preview_chars" in kwargs:
                try:
                    cfg.event_preview_chars = max(160, min(8000, int(kwargs["event_preview_chars"])))
                except (TypeError, ValueError):
                    pass
            if "retain_recent_events" in kwargs:
                try:
                    cfg.retain_recent_events = max(8, min(512, int(kwargs["retain_recent_events"])))
                except (TypeError, ValueError):
                    pass
            if "emit_prompt_hint" in kwargs:
                cfg.emit_prompt_hint = bool(kwargs["emit_prompt_hint"])
            if "local_learning" in kwargs:
                cfg.local_learning = bool(kwargs["local_learning"])
            if "admission_risk_floor" in kwargs:
                cfg.admission_risk_floor = bool(kwargs["admission_risk_floor"])
            if "local_learning_min_samples" in kwargs:
                try:
                    cfg.local_learning_min_samples = max(3, min(1000, int(kwargs["local_learning_min_samples"])))
                except (TypeError, ValueError):
                    pass
            if "repeated_failure_local_replan_at" in kwargs:
                try:
                    cfg.repeated_failure_local_replan_at = max(2, min(20, int(kwargs["repeated_failure_local_replan_at"])))
                except (TypeError, ValueError):
                    pass
            self._historical_model = HistoricalOutcomeModel(self._outcomes, cfg.local_learning_min_samples)
            if "policy_memory_enabled" in kwargs:
                cfg.policy_memory_enabled = bool(kwargs["policy_memory_enabled"])
            if "policy_memory_ttl_seconds" in kwargs:
                try:
                    cfg.policy_memory_ttl_seconds = max(0, min(86400, int(kwargs["policy_memory_ttl_seconds"])))
                except (TypeError, ValueError):
                    pass
            if "policy_memory_path" in kwargs:
                cfg.policy_memory_path = str(kwargs["policy_memory_path"] or "").strip()
            if "io_queue_maxsize" in kwargs:
                try:
                    new_max = max(1, min(4096, int(kwargs["io_queue_maxsize"])))
                except (TypeError, ValueError):
                    new_max = cfg.io_queue_maxsize
                if new_max != cfg.io_queue_maxsize:
                    cfg.io_queue_maxsize = new_max
                    with self._io_cond:
                        if self._io_pending == 0 and self._io_queue.empty():
                            self._io_queue = queue.Queue(maxsize=new_max)
                        else:
                            self._io_queue.maxsize = new_max
            self._policy_memory = (
                PolicyMemory(
                    path=Path(cfg.policy_memory_path).expanduser() if cfg.policy_memory_path else None,
                    ttl_seconds=cfg.policy_memory_ttl_seconds,
                )
                if cfg.enabled and cfg.policy_memory_enabled
                else None
            )
        if self._config.enabled:
            self._ensure_worker()
            self._ensure_io_worker()
            if self._config.local_learning and not self._defer_io_active():
                self._prime_outcome_cache_sync()
        else:
            self._stop_worker()
            self._stop_io_worker()

    def _ensure_worker(self) -> None:
        with self._lock:
            if not self._config.enabled:
                return
            if self._worker and self._worker.is_alive():
                self._stopping = False
                return
            self._stopping = False
            self._worker = threading.Thread(target=self._run, name="hermes-nerve-nervous", daemon=True)
            self._worker.start()

    def _drain_task_stop_sentinels(self) -> None:
        kept: list[Any] = []
        while True:
            try:
                item = self._tasks.get_nowait()
            except queue.Empty:
                break
            self._tasks.task_done()
            if item is not _TASK_STOP:
                kept.append(item)
        for item in kept:
            try:
                self._tasks.put_nowait(item)
            except queue.Full:
                break

    def _stop_worker(self, *, timeout: float = 0.5) -> None:
        with self._lock:
            self._stopping = True
            worker = self._worker
        if worker is None:
            with self._lock:
                self._drain_task_stop_sentinels()
            return
        try:
            self._tasks.put_nowait(_TASK_STOP)
        except queue.Full:
            pass
        if worker is not threading.current_thread():
            worker.join(timeout=max(0.0, float(timeout)))
        with self._lock:
            if self._worker is worker and not worker.is_alive():
                self._worker = None
                self._drain_task_stop_sentinels()

    def _ensure_io_worker(self) -> None:
        with self._lock:
            if not self._config.enabled or self._stopping:
                return
            self._abandoned_io_workers[:] = [t for t in self._abandoned_io_workers if t.is_alive()]
            if self._io_worker and self._io_worker.is_alive():
                return
            if len(self._abandoned_io_workers) >= _MAX_ABANDONED_IO_WORKERS:
                return
            stop_event = threading.Event()
            self._io_stop_event = stop_event
            q = self._io_queue
            worker = threading.Thread(
                target=self._run_io,
                args=(q, stop_event),
                name="hermes-nerve-nervous-io",
                daemon=True,
            )
            self._io_worker = worker
            worker.start()

    def _stop_io_worker(self, *, drop_pending: bool = False, timeout: float = 0.5) -> None:
        with self._lock:
            worker = self._io_worker
            stop_event = self._io_stop_event
            q = self._io_queue
        stop_event.set()
        if drop_pending:
            dropped = 0
            with self._io_cond:
                while True:
                    try:
                        item = q.get_nowait()
                    except queue.Empty:
                        break
                    q.task_done()
                    if item is not _IO_STOP:
                        dropped += 1
                if dropped:
                    self._io_pending = max(0, self._io_pending - dropped)
                    if self._io_pending == 0:
                        self._io_cond.notify_all()
        if worker is None:
            return
        try:
            q.put_nowait(_IO_STOP)
        except queue.Full:
            pass
        if worker is not threading.current_thread():
            worker.join(timeout=timeout)
        with self._lock:
            if self._io_worker is worker:
                if not worker.is_alive():
                    self._io_worker = None
                elif drop_pending:
                    self._abandoned_io_workers.append(worker)
                    self._io_worker = None
                    with self._io_cond:
                        self._io_queue = queue.Queue(maxsize=self._config.io_queue_maxsize)
                        self._io_pending = 0
                        self._io_cond.notify_all()

    @contextlib.contextmanager
    def _nonblocking_io_scope(self):
        depth = int(getattr(self._io_tls, "depth", 0) or 0)
        self._io_tls.depth = depth + 1
        try:
            yield
        finally:
            self._io_tls.depth = depth if depth > 0 else 0

    def _defer_io_active(self) -> bool:
        return int(getattr(self._io_tls, "depth", 0) or 0) > 0

    def _enqueue_io(self, kind: str, op: Callable[[], None] | _DeferredJsonl) -> bool:
        """Offload persistence/experience I/O onto bounded daemon worker without blocking hooks."""
        with self._lock:
            enabled = self._config.enabled
            io_alive = self._io_worker is not None and self._io_worker.is_alive()
            abandoned_full = (
                not io_alive
                and sum(1 for t in self._abandoned_io_workers if t.is_alive()) >= _MAX_ABANDONED_IO_WORKERS
            )
        if (not enabled and not io_alive) or abandoned_full:
            with self._lock:
                self._metrics["io_queue_dropped"] += 1
                self._metrics[f"io_queue_dropped_{kind}"] += 1
            return False
        ctx = contextvars.copy_context()
        dropped = False
        with self._io_cond:
            try:
                self._io_queue.put_nowait((kind, op, ctx))
                self._io_pending += 1
            except queue.Full:
                dropped = True
        if dropped:
            with self._lock:
                self._metrics["io_queue_dropped"] += 1
                self._metrics[f"io_queue_dropped_{kind}"] += 1
            return False
        if enabled:
            self._ensure_io_worker()
        return True

    def _run_io(self, q: queue.Queue[Any], stop_event: threading.Event) -> None:
        while True:
            if stop_event.is_set() and q.empty():
                return
            try:
                first = q.get(timeout=0.25)
            except queue.Empty:
                if stop_event.is_set():
                    return
                continue
            batch = [first]
            use_batch_jsonl = (
                append_jsonl is _STOCK_APPEND_JSONL
                and _jsonl_mod.append_jsonl is _STOCK_APPEND_JSONL
            )
            if use_batch_jsonl:
                while len(batch) < 64:
                    try:
                        batch.append(q.get_nowait())
                    except queue.Empty:
                        break
            work_items: list[tuple[str, Any, contextvars.Context]] = []
            saw_stop = False
            for raw in batch:
                if raw is _IO_STOP:
                    q.task_done()
                    saw_stop = True
                else:
                    work_items.append(raw)
            if work_items:
                if use_batch_jsonl:
                    grouped_jsonl: dict[Path, list[_DeferredJsonl]] = {}
                    other_ops: list[tuple[str, Any, contextvars.Context]] = []
                    for kind, op, task_ctx in work_items:
                        if isinstance(op, _DeferredJsonl):
                            grouped_jsonl.setdefault(op.path, []).append(op)
                        else:
                            other_ops.append((kind, op, task_ctx))
                    for path, entries in grouped_jsonl.items():
                        try:
                            must_exist = all(e.must_exist for e in entries)
                            require_parent = any(e.require_parent for e in entries)
                            append_jsonl_many(
                                path,
                                [e.record for e in entries],
                                must_exist=must_exist,
                                require_parent=require_parent,
                            )
                            with self._lock:
                                self._initialized_paths.add(path)
                        except Exception:
                            with self._lock:
                                for e in entries:
                                    self._metrics[e.error_metric] += 1
                    for _kind, fn, task_ctx in other_ops:
                        try:
                            task_ctx.run(fn)
                        except Exception:
                            with self._lock:
                                self._metrics["io_worker_errors"] += 1
                else:
                    for _kind, op, task_ctx in work_items:
                        try:
                            if isinstance(op, _DeferredJsonl):
                                try:
                                    task_ctx.run(append_jsonl, op.path, op.record)
                                except Exception:
                                    with self._lock:
                                        self._metrics[op.error_metric] += 1
                            else:
                                task_ctx.run(op)
                        except Exception:
                            with self._lock:
                                self._metrics["io_worker_errors"] += 1
                for _ in work_items:
                    q.task_done()
                with self._io_cond:
                    if q is self._io_queue:
                        self._io_pending = max(0, self._io_pending - len(work_items))
                        if self._io_pending == 0:
                            self._io_cond.notify_all()
            if saw_stop and stop_event.is_set() and q.empty():
                return

    def flush_io(self, timeout: float = 5.0) -> bool:
        """Wait for already-queued non-blocking I/O side effects; intended for tests and shutdown."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._io_cond:
            while self._io_pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._io_cond.wait(timeout=remaining)
            return True

    def shutdown(
        self,
        *,
        flush_timeout: float = 0.05,
        join_timeout: float = 0.2,
        drop_pending: bool = True,
    ) -> bool:
        """Disable live supervision, stop workers, and release active turn/control state on plugin unload."""
        with self._lock:
            self._abandoned_io_workers[:] = [t for t in self._abandoned_io_workers if t.is_alive()]
            abandoned_before = set(self._abandoned_io_workers)
            self._stopping = True
            self._config.enabled = False
            self._config.admission_enabled = False
            self._policy_memory = None
        self._stop_worker(timeout=join_timeout)
        self.flush_io(timeout=flush_timeout)
        self._stop_io_worker(drop_pending=drop_pending, timeout=join_timeout)
        while True:
            try:
                self._tasks.get_nowait()
                self._tasks.task_done()
            except queue.Empty:
                break
        with self._lock:
            for state in self._turns.values():
                state.active_control = None
                state.pending_challenges.clear()
                state.pending_batch.clear()
                state.pending_worktree_snapshots.clear()
                state.assessment_inflight = False
                state.finished = True
            self._turns.clear()
            self._session_turn.clear()
            self._abandoned_io_workers[:] = [t for t in self._abandoned_io_workers if t.is_alive()]
            worker_stopped = self._worker is None or not self._worker.is_alive()
            io_worker_stopped = self._io_worker is None or not self._io_worker.is_alive()
            newly_abandoned = any(t not in abandoned_before for t in self._abandoned_io_workers)
        return worker_stopped and io_worker_stopped and not newly_abandoned

    def _enqueue_task(self, kind: str, payload: dict[str, Any]) -> bool:
        """Bound background work without ever blocking the serving hook."""
        try:
            self._tasks.put_nowait((kind, payload, contextvars.copy_context()))
            return True
        except queue.Full:
            with self._lock:
                self._metrics["queue_dropped"] += 1
                self._metrics[f"queue_dropped_{kind}"] += 1
            return False

    def _dispatch_task(self, kind: str, payload: dict[str, Any]) -> None:
        if kind == "admit":
            self._do_admission(payload)
        elif kind == "assess":
            self._do_assessment(payload)

    def _run(self) -> None:
        while not self._stopping:
            try:
                item = self._tasks.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is _TASK_STOP:
                self._tasks.task_done()
                if self._stopping:
                    break
                continue
            kind, payload, task_ctx = item
            try:
                # Run under the caller's captured context so profile-scoped
                # secrets (Hermes ContextVars) survive the thread hop (#35).
                # Captured per task, NOT per worker: one worker serves many
                # profiles, so a worker-lifetime capture would run later
                # profiles under the first profile's scope.
                task_ctx.run(self._dispatch_task, kind, payload)
            except Exception as exc:  # background supervision must never crash Hermes
                self._metrics["worker_errors"] += 1
                self._log("worker_error", {"kind": kind, "error": str(exc)[:500]})
            finally:
                self._tasks.task_done()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _log_path(self) -> Path:
        explicit = os.getenv("HERMES_NERVE_NERVOUS_EVENTS", "").strip()
        return Path(explicit).expanduser() if explicit else hermes_home() / "nerve" / "nervous-events.jsonl"

    def _log(self, kind: str, payload: dict[str, Any]) -> None:
        record = {"schema": "hermes-nerve-nervous/v2", "timestamp": self._now(), "kind": kind, **redact(payload)}
        path = self._log_path()
        if self._defer_io_active():
            with self._lock:
                already_created = path in self._initialized_paths
            self._enqueue_io(
                "log",
                _DeferredJsonl(
                    path,
                    record,
                    "log_errors",
                    must_exist=already_created,
                    require_parent=not already_created,
                ),
            )
            return
        try:
            append_jsonl(path, record)
            with self._lock:
                self._initialized_paths.add(path)
        except Exception:
            with self._lock:
                self._metrics["log_errors"] += 1

    def _append_outcome(self, row: dict[str, Any]) -> None:
        store = self._outcomes
        if isinstance(store, list):
            store.append(row)
            return
        clean_row = redact(row)
        out_path = store.path
        with self._lock:
            if self._outcome_cache is not None:
                self._outcome_cache.append(clean_row)
                if len(self._outcome_cache) > 2048:
                    del self._outcome_cache[:-2048]
            already_created = out_path in self._initialized_paths
        if self._defer_io_active():
            self._enqueue_io(
                "outcome",
                _DeferredJsonl(
                    out_path,
                    clean_row,
                    "outcome_log_errors",
                    must_exist=already_created,
                    require_parent=not already_created,
                ),
            )
            return
        try:
            append_jsonl(out_path, clean_row)
            with self._lock:
                self._initialized_paths.add(out_path)
        except Exception:
            with self._lock:
                self._metrics["outcome_log_errors"] += 1

    def _prime_outcome_cache_sync(self) -> None:
        store = self._outcomes
        if isinstance(store, list) or not hasattr(store, "path"):
            return
        with self._lock:
            if self._outcome_cache is not None:
                return
            out_path = store.path
        try:
            disk_rows = (
                tail_jsonl(out_path, limit=2048, max_bytes_scan=DEFAULT_MAX_BYTES)
                if out_path.is_file()
                else []
            )
        except Exception:
            disk_rows = []
        with self._lock:
            if self._outcome_cache is None:
                self._outcome_cache = disk_rows
            else:
                self._outcome_cache = (disk_rows + list(self._outcome_cache))[-2048:]

    def _schedule_outcome_cache_warm(self) -> None:
        store = self._outcomes
        if isinstance(store, list) or not hasattr(store, "path"):
            return
        with self._lock:
            if self._outcome_cache is not None or self._outcome_cache_warming:
                return
            self._outcome_cache = []
            self._outcome_cache_warming = True
            out_path = store.path

        def _warm() -> None:
            try:
                disk_rows = tail_jsonl(out_path, limit=2048, max_bytes_scan=DEFAULT_MAX_BYTES)
            except Exception:
                disk_rows = []
            with self._lock:
                live = list(self._outcome_cache or [])
                merged = (disk_rows + live)[-2048:]
                self._outcome_cache = merged
                self._outcome_cache_warming = False

        self._enqueue_io("outcome_warm", _warm)

    def _predict_historical(self, features: dict[str, Any]) -> tuple[float | None, int]:
        if not self._defer_io_active():
            return self._historical_model.predict(features)
        with self._lock:
            if self._outcome_cache is None:
                need_warm = True
                rows: list[dict[str, Any]] = []
            else:
                need_warm = False
                rows = list(self._outcome_cache)
            min_samples = max(3, int(self._config.local_learning_min_samples))
        if need_warm:
            self._schedule_outcome_cache_warm()
        if not rows:
            return None, 0
        event_type = str(features.get("decision_type") or features.get("type") or "")
        objective_type = str(features.get("objective_type") or features.get("scope") or "")
        decision_rows = {str(r.get("event_id") or ""): r for r in rows if r.get("record_type") == "decision"}
        labels: list[int] = []
        for row in rows:
            if row.get("record_type") != "outcome" or "useful_disagreement" not in row:
                continue
            prior = decision_rows.get(str(row.get("event_id") or ""), {})
            if event_type and str(prior.get("decision_type") or "") != event_type:
                continue
            if objective_type and str(prior.get("objective_type") or "") not in {"", objective_type}:
                continue
            labels.append(1 if row.get("useful_disagreement") is True else 0)
        if len(labels) < min_samples:
            return None, len(labels)
        return (sum(labels) + 1.0) / (len(labels) + 2.0), len(labels)

    def _record_experience(self, op: Callable[[Any], Any]) -> None:
        exp_path = experience.experience_path()
        factory = experience.default_store
        is_stock_factory = factory is _STOCK_EXPERIENCE_DEFAULT_STORE

        def _persist() -> None:
            try:
                store = experience.ExperienceStore(exp_path) if is_stock_factory else factory()
                op(store)
            except Exception:
                with self._lock:
                    self._metrics["experience_errors"] += 1

        if self._defer_io_active():
            self._enqueue_io("experience", _persist)
            return
        _persist()

    def _resolve_turn(self, *, turn_id: str = "", session_id: str = "") -> TurnState | None:
        with self._lock:
            if turn_id and turn_id in self._turns:
                return self._turns[turn_id]
            if session_id:
                mapped = self._session_turn.get(session_id)
                if mapped:
                    return self._turns.get(mapped)
        return None

    def rebind_session(self, old_id: str, new_id: str) -> bool:
        """Atomically move an active turn across compression segment rotation (B2)."""
        old_sid = str(old_id or "").strip()
        new_sid = str(new_id or "").strip()
        if not old_sid or not new_sid or old_sid == new_sid:
            return False
        rebound_tid = ""
        with self._lock:
            tid = self._session_turn.get(old_sid)
            if not tid:
                return False
            state = self._turns.get(tid)
            if state is None or state.finished:
                return False
            existing_tid = self._session_turn.get(new_sid)
            if existing_tid and existing_tid != tid:
                existing = self._turns.get(existing_tid)
                if existing is not None and not existing.finished:
                    return False
            self._session_turn.pop(old_sid, None)
            self._session_turn[new_sid] = tid
            state.session_id = new_sid
            if old_sid in self._last_turn_outcome and new_sid not in self._last_turn_outcome:
                self._last_turn_outcome[new_sid] = self._last_turn_outcome.pop(old_sid)
            self._metrics["sessions_rebound"] += 1
            rebound_tid = tid
        self._log("session_rebound", {"old_session_id": old_sid, "new_session_id": new_sid, "turn_id": rebound_tid})
        return True

    def _maybe_rebind_from_provenance(self, turn_provenance: Any, *, session_id: str = "", turn_id: str = "") -> str:
        """Auto-rebind when an active v1 turn_provenance names a rotated previous_session_id."""
        sid = str(session_id or "")
        if not isinstance(turn_provenance, dict):
            return sid
        if type(turn_provenance.get("schema_version")) is not int or turn_provenance.get("schema_version") != 1:
            return sid
        if turn_provenance.get("authority_active") is not True:
            return sid
        tp_sid = turn_provenance.get("session_id")
        prev_sid = turn_provenance.get("previous_session_id")
        tp_tid = turn_provenance.get("turn_id")
        if (
            type(tp_sid) is str and tp_sid.strip()
            and type(prev_sid) is str and prev_sid.strip()
            and prev_sid != tp_sid
            and type(tp_tid) is str and tp_tid.strip()
        ):
            if sid and sid not in {tp_sid, prev_sid}:
                return sid
            expected_tid = str(turn_id or tp_tid)
            can_rebind = False
            with self._lock:
                mapped_tid = self._session_turn.get(prev_sid)
                if mapped_tid and (not expected_tid or mapped_tid == expected_tid):
                    can_rebind = True
            if can_rebind and self.rebind_session(prev_sid, tp_sid):
                return tp_sid
        return sid

    @staticmethod
    def _record_verified_paths_locked(state: TurnState, paths: Any) -> None:
        for vp in paths:
            if len(state.progress.verified_worktree_paths) >= MAX_VERIFIED_WORKTREE_PATHS:
                break
            state.progress.verified_worktree_paths.add(vp)

    def _is_mutation_relevant(
        self,
        tool_name: str,
        args: dict[str, Any] | None,
        target_scope: TargetScope,
        requested_paths: tuple[str, ...],
        *,
        strict_all_paths: bool = False,
    ) -> bool:
        """Evaluate mutation relevance strictly outside self._lock (authorization -> TargetScope)."""
        if _guard_kind(tool_name, args) != "mutation":
            return False
        paths = mutation_paths(tool_name, args)
        if not paths:
            if strict_all_paths:
                return False
            return not requested_paths and not target_scope.authorized_roots and target_scope.mode != "PINNED"
        allow_home = is_hermes_self_management_mutation(tool_name, args)
        if strict_all_paths:
            return self._scope_resolver.evaluate_all(paths, target_scope, allow_hermes_home=allow_home).relevant
        return self._scope_resolver.evaluate(paths, target_scope, allow_hermes_home=allow_home).relevant

    def start_turn(self, *, user_message: str, session_id: str = "", turn_id: str = "",
                   parent_session_id: str = "", task_intent: Any = None,
                   turn_provenance: Any = None) -> str:
        if not self._config.enabled:
            return turn_id or ""
        tid = str(turn_id or uuid.uuid4().hex)
        effective_sid = self._maybe_rebind_from_provenance(
            turn_provenance, session_id=str(session_id or ""), turn_id=tid,
        )
        intent_message = user_message
        assignment_id = ""
        disposition = "missing" if task_intent is None else "invalid"
        if task_intent is not None:
            try:
                from agent.delegation_context import current_task_intent
            except ImportError:
                disposition = "unsupported-host"
            else:
                # Object identity ties the hook value to the active native scope;
                # a copied dataclass or dict is not host provenance.
                current = current_task_intent(effective_sid, parent_session_id)
                if current is not None and task_intent is current:
                    intent_message = current.goal_text
                    assignment_id = current.assignment_id
                    disposition = "trusted"
        self._ensure_worker()
        continuation = False
        classify_input = intent_message
        if disposition != "trusted" and bool(GOAL_CONTINUATION_RE.match(str(classify_input or ""))):
            continuation = True
            classify_input = GOAL_CONTINUATION_RE.sub("", str(classify_input or ""), count=1)
        policy = self._provenance_adapter.normalize(
            user_message=classify_input,
            turn_provenance=turn_provenance,
            session_id=effective_sid,
            turn_id=tid,
        )
        if policy.trusted and policy.session_id:
            effective_sid = policy.session_id
        if disposition == "trusted":
            report_only = progress_report_only_review(intent_message)
            change_req = progress_change_required(intent_message)
            verify_req = (
                progress_review_test_required(intent_message)
                if report_only
                else progress_verification_required(intent_message)
            )
            raw_req_paths = progress_requested_paths(intent_message)
            authorized_wts = extract_worktree_targets(intent_message)
            eff_pins = (
                (policy.explicit_pinned_paths or raw_req_paths)
                if (policy.trusted and report_only) or report_only
                else (policy.explicit_pinned_paths if policy.trusted else ())
            )
            target_scope = self._scope_resolver.resolve(
                task_text=intent_message,
                requested_paths=raw_req_paths,
                change_required=change_req,
                explicit_pinned_paths=eff_pins,
                authorized_roots=policy.authorized_roots if policy.trusted else (),
                authorized_worktrees=authorized_wts,
                trusted_task_intent=True,
            )
            req_paths = target_scope.pinned_paths if report_only else raw_req_paths
            req_outputs = (
                target_scope.pinned_paths
                if report_only
                else progress_requested_paths(intent_message, produced_only=True)
            )
            goal_text_for_hash = intent_message
        elif policy.trusted:
            report_only = policy.report_only_review
            change_req = policy.change_required
            verify_req = policy.verification_required
            goal_text_for_hash = policy.goal_source_text
            if change_req and goal_text_for_hash:
                with host_attested_text():
                    raw_req_paths = progress_requested_paths(goal_text_for_hash)
                    authorized_wts = extract_worktree_targets(goal_text_for_hash)
            else:
                raw_req_paths = ()
                authorized_wts = ()
            force_advisory = (
                not report_only
                and (policy.execution_posture == "authorized_worktree_apply" or policy.principal_kind == "peer_bridge")
            )
            eff_pins = (policy.explicit_pinned_paths or raw_req_paths) if report_only else policy.explicit_pinned_paths
            target_scope = self._scope_resolver.resolve(
                task_text=goal_text_for_hash,
                requested_paths=raw_req_paths,
                change_required=change_req,
                explicit_pinned_paths=eff_pins,
                authorized_roots=policy.authorized_roots,
                authorized_worktrees=authorized_wts,
                advisory=force_advisory,
            )
            req_paths = target_scope.pinned_paths if target_scope.mode == "PINNED" else ()
            if change_req and not assignment_id:
                assignment_id = f"tp:{tid}"
            if report_only:
                req_outputs = target_scope.pinned_paths
            elif target_scope.mode == "PINNED" and goal_text_for_hash:
                with host_attested_text():
                    req_outputs = progress_requested_paths(goal_text_for_hash, produced_only=True)
            else:
                req_outputs = ()
        else:
            report_only = policy.report_only_review
            change_req = policy.change_required
            verify_req = policy.verification_required
            goal_text_for_hash = classify_input
            raw_req_paths = progress_requested_paths(classify_input) if change_req else ()
            authorized_wts = extract_worktree_targets(classify_input) if change_req else ()
            _, is_bridge_receipt = bridge_projection(classify_input)
            target_scope = self._scope_resolver.resolve(
                task_text=policy.goal_source_text or classify_input,
                requested_paths=raw_req_paths,
                change_required=change_req,
                explicit_pinned_paths=raw_req_paths if report_only else (),
                authorized_worktrees=authorized_wts,
                advisory=bool(not report_only and is_bridge_receipt and not raw_req_paths),
            )
            req_paths = target_scope.pinned_paths if target_scope.mode == "PINNED" else ()
            req_outputs = target_scope.pinned_paths if report_only else ()
        stall_change_req = change_req and not report_only
        immediate_block = (not report_only) and self._guard_machine.uses_immediate_block(
            trusted_task_intent=(disposition == "trusted"),
            has_pinned_target=target_scope.has_pinned_target,
        )
        with self._lock:
            state = TurnState(
                turn_id=tid,
                session_id=effective_sid,
                user_message_hash=canonical_hash(user_message),
                recent_events=deque(maxlen=self._config.retain_recent_events),
                pending_batch=deque(maxlen=self._config.retain_recent_events),
                change_required=change_req,
                verification_required=verify_req,
                requested_paths=req_paths,
                task_intent_disposition=disposition, assignment_id=assignment_id,
                parent_session_id=str(parent_session_id or ""),
                task_intent_ref=weakref_ref(task_intent) if disposition == "trusted" else None,
                required_outputs=req_outputs,
                authorized_worktrees=authorized_wts,
                goal_hash=ledger_goal_hash(goal_text_for_hash),
                turn_provenance_trust=policy.trust,
                turn_provenance_disposition=policy.disposition,
                turn_posture=policy.posture,
                execution_posture=policy.execution_posture,
                release_receipt_verified=policy.release_receipt_verified if policy.trusted else False,
                target_scope=target_scope,
                immediate_stall_block=immediate_block,
                report_only_review=report_only,
            )
            first_assignment_turn = False
            if disposition == "trusted":
                first_assignment_turn = task_intent not in self._assignment_progress
                state.progress = self._assignment_progress.setdefault(task_intent, state.progress)
                if (stall_change_req and state.progress.tool_actions >= _PROGRESS_CHALLENGE_AFTER
                        and not state.progress.relevant_mutation_attempts):
                    self._activate_progress_stall_replan(state, tid)
            state.guard_phase = self._guard_machine.initial_phase(
                change_required=stall_change_req,
                immediate_block=state.immediate_stall_block,
                tool_actions=state.progress.tool_actions,
                relevant_mutation_attempts=state.progress.relevant_mutation_attempts,
            )
            self._turns[tid] = state
            if effective_sid:
                self._session_turn[effective_sid] = tid
            self._metrics["turns_started"] += 1
        if first_assignment_turn and state.change_required:
            self._initialize_preparation(
                task_intent, effective_sid, state.requested_paths,
                target_scope=state.target_scope, report_only_review=state.report_only_review,
            )
        if disposition != "trusted":
            # Trusted assignments already persist progress per host record.
            self._inherit_ledger_progress(state, continuation=continuation)
            with self._lock:
                state.guard_phase = self._guard_machine.initial_phase(
                    change_required=(state.change_required and not state.report_only_review),
                    immediate_block=state.immediate_stall_block,
                    tool_actions=state.progress.tool_actions,
                    relevant_mutation_attempts=state.progress.relevant_mutation_attempts,
                )
        self._log("turn_start", {"turn_id": tid, "session_id": effective_sid, "prompt_sha256": state.user_message_hash,
                                 "inherited_from_ledger": state.inherited_from_ledger,
                                 "turn_provenance_trust": state.turn_provenance_trust,
                                 "target_scope_mode": state.target_scope.mode})
        if self._config.admission_enabled and _is_trivial_ack(user_message):
            # Skip the admission provider call, but stay armed at WATCH rather than OFF: a bare
            # "yes" can approve a risky action proposed last turn, and WATCH still promotes to ON
            # when a material event arrives.
            with self._lock:
                state.admission = "WATCH"
                self._metrics["admission_watch"] += 1
                self._metrics["admission_trivial_bypass"] += 1
        elif self._config.admission_enabled:
            if not self._enqueue_task("admit", {"turn_id": tid, "user_message": user_message}):
                # Keep local supervision active; this is not a tool permission grant.
                with self._lock:
                    state.admission = "ON"
                    self._metrics["admission_on"] += 1
                    self._metrics["admission_queue_fallback"] += 1
        else:
            with self._lock:
                state.admission = "ON"
                self._metrics["admission_on"] += 1
        return tid

    def _inherit_ledger_progress(self, state: TurnState, *, continuation: bool) -> None:
        """Carry verified progress across a transport/watchdog drop; purge on any drift.

        Ledger evidence is turn-progress evidence only. It never authorizes a
        release (no self-authorization from ``repo_tree_sha``).
        """
        if not state.session_id:
            return
        try:
            if self._ledger.lookup(state.session_id) is None:
                return
            snapshot = ProgressSnapshot(goal_hash=state.goal_hash, requested_paths=state.requested_paths)
            record, reason = self._ledger.inherit(
                session_id=state.session_id, snapshot=snapshot, continuation=continuation,
            )
        except Exception as exc:  # ledger corruption must never block a turn
            self._log("ledger_error", {"turn_id": state.turn_id, "error": str(exc)[:300]})
            return
        if record is None:
            if reason != "no-record":
                with self._lock:
                    self._metrics["ledger_invalidations"] += 1
                    self._metrics[f"ledger_invalidation_{reason.replace('-', '_')}"] += 1
                self._log("ledger_invalidated", {"turn_id": state.turn_id, "session_id": state.session_id, "reason": reason})
            return
        with self._lock:
            state.progress.relevant_mutation_attempts = record.relevant_mutation_attempts
            state.progress.successful_relevant_mutations = record.relevant_mutation_attempts
            state.progress.verified_test_passes = record.verified_test_passes
            state.inherited_from_ledger = True
            self._metrics["ledger_inheritances"] += 1
        self._log("ledger_inherited", {
            "turn_id": state.turn_id, "session_id": state.session_id, "from_turn_id": record.turn_id,
            "last_turn_outcome": record.last_turn_outcome,
            "relevant_mutation_attempts": record.relevant_mutation_attempts,
            "verified_test_passes": record.verified_test_passes,
        })

    @staticmethod
    def _execute_code_relevant(mutated_paths: tuple[str, ...], requested: tuple[str, ...]) -> bool:
        """Relevance of a digest-verified execute_code write."""
        if requested:
            return any(_same_or_related(path, target) for path in mutated_paths for target in requested)
        return changed_paths_relevant(list(mutated_paths), ())

    def _seal_turn_progress(self, seal: dict[str, Any]) -> None:
        """Persist a finished turn's verified counters under its composite ledger key (outside self._lock)."""
        sid = seal["session_id"]
        try:
            if seal["relevant_mutation_attempts"] <= 0 and seal["verified_test_passes"] <= 0:
                self._ledger.invalidate(sid)
                return
            snapshot = ProgressSnapshot(goal_hash=seal["goal_hash"], requested_paths=seal["requested_paths"])
            self._ledger.record(
                session_id=sid, turn_id=seal["turn_id"], snapshot=snapshot,
                relevant_mutation_attempts=seal["relevant_mutation_attempts"],
                verified_test_passes=seal["verified_test_passes"], last_turn_outcome=seal["outcome"],
            )
        except Exception as exc:
            self._log("ledger_error", {"turn_id": seal["turn_id"], "error": str(exc)[:300]})

    def abort_turn(self, *, turn_id: str = "", session_id: str = "", outcome: str = "TRANSPORT_ABORTED") -> None:
        """Terminate a turn cut short by transport, watchdog, or the user, preserving verified progress."""
        selected = str(outcome or "").strip().upper()
        if selected not in TURN_OUTCOMES or selected == "COMPLETED":
            selected = "TRANSPORT_ABORTED"
        self._finish_turn(turn_id=turn_id, session_id=session_id, assistant_response="", outcome=selected)

    def _initialize_preparation(
        self,
        task_intent: Any,
        session_id: str,
        requested_paths: tuple[str, ...],
        *,
        target_scope: TargetScope | None = None,
        report_only_review: bool = False,
    ) -> None:
        selection = getattr(task_intent, "proposal_selection", None)
        if selection is None:
            return
        try:
            from agent.prerequisite.reservations import start_preparation
        except ImportError:
            return  # Older hosts retain ordinary progress control.
        try:
            limits = self.prerequisite_limits(selection.operations, selection.seconds)
            if limits is not None:
                if target_scope is not None and (target_scope.authorized_roots or report_only_review):
                    matcher = lambda tool, args: self._is_mutation_relevant(
                        tool, args, target_scope, requested_paths, strict_all_paths=report_only_review
                    )
                else:
                    matcher = lambda tool, args: mutation_is_relevant(tool, args, requested_paths)
                start_preparation(
                    task_intent, session_id, *limits,
                    output_matches=matcher,
                )
        except Exception:
            self._log("prerequisite_initialization_failed", {"assignment_id": task_intent.assignment_id})

    @staticmethod
    def _snapshot_prerequisite_capacity(state: TurnState | None) -> dict[str, Any] | None:
        """Query host prerequisite counters outside self._lock to preserve lock ordering."""
        if state is None or state.task_intent_disposition != "trusted" or not state.assignment_id:
            return None
        try:
            from agent.prerequisite.reservations import (
                accounting_snapshot,
                preparation_snapshot_for_intent,
            )
        except ImportError:
            return None
        try:
            snap = accounting_snapshot(state.session_id, state.parent_session_id, state.assignment_id)
            if snap is None and state.task_intent_ref is not None:
                intent_obj = state.task_intent_ref()
                if (
                    intent_obj is not None
                    and getattr(intent_obj, "actor_session_id", None) == state.session_id
                    and getattr(intent_obj, "assignment_id", None) == state.assignment_id
                ):
                    snap = preparation_snapshot_for_intent(intent_obj)
            return snap
        except Exception:
            return None

    def _build_receipt_locked(
        self,
        state: TurnState,
        *,
        stage: str,
        tool_name: str = "",
        args: dict[str, Any] | None = None,
        tool_call_id: Any = "",
        action_fp: str = "",
        guard_disposition: str,
        decision: str,
        outcome: str,
        prereq_snap: dict[str, Any] | None = None,
        is_prerequisite_read: bool = False,
        verified_worktree_mutation: bool = False,
        mutation_relevant_override: bool | None = None,
        active_control_source_override: str | None = None,
        outputs_satisfied_override: bool | None = None,
    ) -> dict[str, Any]:
        self._observation_seq += 1
        state.progress.observation_seq += 1
        safe_args = args if isinstance(args, dict) else {}
        trusted = state.task_intent_disposition == "trusted"
        category = classify_operation_category(
            stage=stage,
            tool_name=tool_name,
            args=safe_args,
            is_prerequisite_read=is_prerequisite_read,
            change_required=state.change_required,
            trusted_intent=trusted,
            requested_paths=state.requested_paths,
            verified_worktree_mutation=verified_worktree_mutation,
            mutation_relevant_override=mutation_relevant_override,
        )
        if outputs_satisfied_override is not None:
            outputs_satisfied = outputs_satisfied_override
        elif not state.change_required:
            outputs_satisfied = True
        elif state.required_outputs:
            outputs_satisfied = (
                state.progress.successful_relevant_mutations > 0
                and all(target in state.progress.produced_outputs for target in state.required_outputs)
            )
        else:
            outputs_satisfied = state.progress.successful_relevant_mutations > 0
        verification_satisfied = (not state.verification_required) or (state.progress.verified_test_passes > 0)
        control_source = (
            active_control_source_override
            if active_control_source_override is not None
            else (state.active_control.source if state.active_control is not None else "")
        )
        receipt = build_accounting_receipt(
            observation_seq=self._observation_seq,
            assignment_observation_seq=state.progress.observation_seq,
            actor_session_id=state.session_id,
            parent_session_id=state.parent_session_id,
            assignment_id=state.assignment_id,
            task_intent_disposition=state.task_intent_disposition,
            turn_id=state.turn_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            action_fingerprint=action_fp,
            stage=stage,
            operation_category=category,
            guard_disposition=guard_disposition,
            active_control_source=control_source,
            decision=decision,
            outcome=outcome,
            counters={
                "tool_actions": state.progress.tool_actions,
                "mutation_attempts": state.progress.mutation_attempts,
                "relevant_mutation_attempts": state.progress.relevant_mutation_attempts,
                "successful_relevant_mutations": state.progress.successful_relevant_mutations,
                "verified_test_passes": state.progress.verified_test_passes,
                "produced_outputs_count": len(state.progress.produced_outputs),
                "required_outputs_count": len(state.required_outputs),
            },
            prerequisite=prereq_snap,
            output_verification={
                "change_required": state.change_required,
                "verification_required": state.verification_required,
                "outputs_satisfied": outputs_satisfied,
                "verification_satisfied": verification_satisfied,
            },
        )
        state.progress.receipts.append(receipt)
        self._recent_receipts.append(receipt)
        return receipt

    def _try_build_receipt_locked(self, state: TurnState, **kwargs: Any) -> dict[str, Any] | None:
        """Build an accounting receipt without letting bookkeeping errors erase active guards."""
        try:
            return self._build_receipt_locked(state, **kwargs)
        except Exception:
            self._metrics["accounting_receipt_errors"] += 1
            return None

    def _log_receipt(self, receipt: dict[str, Any] | None) -> None:
        if receipt is None:
            return
        record = {"schema": "hermes-nerve-nervous/v2", "timestamp": self._now(), "kind": "accounting_receipt", **redact(receipt)}
        path = self._log_path()
        if self._defer_io_active():
            with self._lock:
                already_created = path in self._initialized_paths
            self._enqueue_io(
                "receipt",
                _DeferredJsonl(
                    path,
                    record,
                    "log_errors",
                    must_exist=already_created,
                    require_parent=not already_created,
                ),
            )
            return
        try:
            append_jsonl(path, record)
            with self._lock:
                self._initialized_paths.add(path)
        except Exception:
            with self._lock:
                self._metrics["log_errors"] += 1

    def accounting_receipts(
        self,
        *,
        session_id: str = "",
        turn_id: str = "",
        assignment_id: str = "",
        limit: int = 128,
    ) -> list[dict[str, Any]]:
        """Return bounded nonsecret accounting receipts ordered by observation_seq."""
        cap = max(0, min(MAX_RETAINED_RECEIPTS, int(limit or 0)))
        if cap == 0:
            return []
        with self._lock:
            rows = [
                json.loads(json.dumps(r))
                for r in self._recent_receipts
                if (not session_id or r.get("actor_session_id") == session_id)
                and (not turn_id or r.get("turn_id") == turn_id)
                and (not assignment_id or r.get("assignment_id") == assignment_id)
            ]
        rows.sort(key=lambda item: int(item.get("observation_seq", 0)))
        return rows[-cap:]

    def verify_accounting_receipt(
        self,
        receipt: dict[str, Any],
        *,
        actor_session_id: str,
        assignment_id: str,
    ) -> bool:
        """Verify receipt schema, cryptographic digest, and actor/assignment binding."""
        return _verify_receipt_payload(
            receipt,
            actor_session_id=actor_session_id,
            assignment_id=assignment_id,
        )

    def _do_admission(self, payload: dict[str, Any]) -> None:
        tid = str(payload.get("turn_id") or "")
        with self._lock:
            state = self._turns.get(tid)
            if state is None or state.finished:
                return
        prompt = str(payload.get("user_message") or "")
        floor = admission_risk_floor(prompt) if self._config.admission_risk_floor else ""
        try:
            # Engine construction is inside the guard: a missing key or invalid
            # endpoint is a provider failure and must still honour the floor.
            engine = self._engine_factory()
            result = self._admission_decide(engine, prompt)
        except Exception as exc:
            # Provider failure must not silently disable supervision for risky turns.
            if floor:
                with self._lock:
                    state = self._turns.get(tid)
                    if state is not None and not state.finished and state.admission == "PENDING":
                        state.admission = floor
                        self._metrics["admission_floor_fallback"] += 1
                self._log("admission_floor_fallback", {"turn_id": tid, "admission": floor, "error": str(exc)[:300]})
            raise
        provider_value = result.value
        value = provider_value
        if floor and _ADMISSION_RANK.get(floor, 0) > _ADMISSION_RANK.get(provider_value, 0):
            value = floor
        with self._lock:
            state = self._turns.get(tid)
            if state is None or state.finished:
                return
            state.admission = value
            state.admission_confidence = result.confidence
            state.admission_probabilities = dict(result.probabilities)
            state.provider_calls += 1
            self._metrics["provider_calls"] += 1
            self._metrics["provider_calls_origin_turn_admission"] += 1
            self._metrics["admission_provider_calls"] += 1
            self._metrics[f"admission_{value.lower()}"] += 1
            if value != provider_value:
                self._metrics["admission_floor_raised"] += 1
        record = {
            "turn_id": tid,
            "admission": value,
            "confidence": result.confidence,
            "probabilities": result.probabilities,
            "request_id": result.request_id,
            "latency_ms": result.latency_ms,
        }
        if value != provider_value:
            record["provider_admission"] = provider_value
            record["floor"] = floor
        self._log("turn_admission", record)

    @staticmethod
    def _admission_decide(engine: Any, prompt: str) -> Any:
        return engine.decide(
            state={"user_prompt": prompt[:12000]},
            instructions=(
                "Classify whether this Hermes turn contains or is likely to develop an accountable decision plane. "
                "OFF: ordinary conversation, explanation, pure creative/fiction/roleplay, or output where no material "
                "trajectory decision is expected. WATCH: ambiguous research/advisory work that may become execution or "
                "may develop material choices. ON: autonomous work, repair, implementation, consequential operation, "
                "resource routing, recovery, prioritization, or completion judgment is likely."
            ),
            choices=ADMISSION_CHOICES,
            criteria={
                "OFF": "No material accountable decision is likely before this turn ends.",
                "WATCH": "A material decision may emerge; observe locally and wake supervision if it does.",
                "ON": "Material accountable decisions are expected during this turn.",
            },
            contract="hermes/nerve-turn-admission/v1",
        )

    @staticmethod
    def _lease_invalidation_reason(event: dict[str, Any]) -> str:
        et = str(event.get("type") or "").upper()
        if bool(event.get("contradiction")):
            return "contradiction"
        if bool(event.get("strategy_changed")) or et == "STRATEGY_CHANGE":
            return "strategy-change"
        if et in {"COMPLETION", "COMPLETION_CANDIDATE"}:
            return "completion-boundary"
        if et in {"FAILURE", "REPEATED_FAILURE"}:
            return "failure-state-change"
        if et in {"CONSEQUENTIAL_ACTION", "IRREVERSIBLE_ACTION"}:
            return "consequence-boundary"
        return "material-state-change"

    def _record_control_lifecycle(
        self,
        state: TurnState,
        directive: ControlDirective,
        *,
        stage: str,
        disposition: str = "",
        proposed_action_fingerprint: str = "",
        attempted_override: bool = False,
    ) -> None:
        row = {
            "record_type": "control_lifecycle",
            "decision_id": directive.decision_id,
            "event_id": directive.event_id,
            "turn_id": state.turn_id,
            "stage": stage,
            "control": directive.control,
            "source": directive.source,
            "challenge_disposition": disposition,
            "proposed_action_fingerprint": proposed_action_fingerprint,
            "controlled_action_fingerprint": directive.action_fingerprint,
            "failure_fingerprint": directive.failure_fingerprint,
            "attempted_override": attempted_override,
            "timestamp": self._now(),
        }
        self._append_outcome(row)
        self._log("control_lifecycle", row)

    def _activate_control(self, state: TurnState, directive: ControlDirective) -> None:
        if self._config.mode == "shadow":
            self._metrics["controls_shadow_only"] += 1
            self._record_control_lifecycle(state, directive, stage="created", disposition="shadow")
            return
        previous = state.active_control
        if previous and previous.decision_id != directive.decision_id:
            self._metrics["controls_superseded"] += 1
            self._record_control_lifecycle(state, previous, stage="expired", disposition="superseded")
        state.active_control = directive
        self._metrics["controls_activated"] += 1
        self._metrics[f"control_source_{directive.source}"] += 1
        self._recent_controls.append(directive.as_dict())
        self._record_control_lifecycle(state, directive, stage="created", disposition="active")

    def _activate_local_replan(
        self,
        state: TurnState,
        episode: FailureEpisode,
        *,
        source: str,
        reason: str,
        decision_type: str,
        challenge_reason: str,
        metric: str,
    ) -> None:
        if state.active_control and state.active_control.failure_fingerprint == episode.fingerprint:
            return
        decision_id = f"local-{uuid.uuid4().hex}"
        directive = ControlDirective(
            decision_id=decision_id,
            event_id=episode.last_event_id,
            control="REPLAN",
            confidence=1.0,
            source=source,
            reason=reason,
            created_at=self._now(),
            failure_fingerprint=episode.fingerprint,
            action_fingerprint=episode.action_fingerprint,
            state_version=state.last_state_version,
        )
        episode.last_control = "REPLAN"
        episode.last_decision_id = decision_id
        self._metrics[metric] += 1
        self._metrics["control_replan"] += 1
        self._append_outcome({
            "record_type": "decision",
            "decision_id": decision_id,
            "turn_id": state.turn_id,
            "event_id": episode.last_event_id,
            "decision_type": decision_type,
            "hermes_decision": "RETRY_SAME_ACTION",
            "jev_decision": "REPLAN",
            "agreement": False,
            "jev_confidence": 1.0,
            "jev_probabilities": {"REPLAN": 1.0},
            "challenge_issued": True,
            "source": source,
            "reason": reason,
            "failure_fingerprint": episode.fingerprint,
            "failure_repeat_count": episode.count,
            "stale": False,
        })
        if experience.enabled() and episode.last_event_id:
            claim_kwargs = {
                "subject": f"failure:{episode.fingerprint}",
                "statement": f"Retrying action {episode.action_fingerprint or 'unchanged-action'} is disproven for this failure: {reason}",
                "claim_type": "disproven",
                "evidence_ids": [episode.last_event_id],
                "confidence": 1.0,
                "polarity": -1,
                "provenance": {
                    "decision_id": decision_id,
                    "source": source,
                    "failure_fingerprint": episode.fingerprint,
                    "failure_repeat_count": episode.count,
                },
                "tags": ["negative-knowledge", "failure-fingerprint", decision_type.lower()],
                "admit": False,
            }
            self._record_experience(lambda store, kw=claim_kwargs: store.create_claim(**kw))
        self._activate_control(state, directive)
        challenge = Challenge(
            challenge_id=uuid.uuid4().hex,
            decision_id=decision_id,
            turn_id=state.turn_id,
            event_id=episode.last_event_id,
            state_version=state.last_state_version,
            decision_version=decision_id,
            hermes_decision="RETRY_SAME_ACTION",
            jev_decision="REPLAN",
            confidence=1.0,
            probabilities={"REPLAN": 1.0},
            reason=challenge_reason,
            created_at=self._now(),
        )
        state.pending_challenges.append(challenge)
        state.challenge_count += 1
        self._metrics["challenges_created"] += 1
        self._recent_challenges.append(challenge.as_dict())
        self._log(source.replace("-", "_"), {**directive.as_dict(), "repeat_count": episode.count})

    def _issue_progress_challenge_locked(self, state: TurnState, event_id: str, *, decision_id: str = "") -> str:
        if state.progress_challenge_issued or state.progress.relevant_mutation_attempts:
            return decision_id
        dec_id = decision_id or f"local-{uuid.uuid4().hex}"
        reason = f"local-progress-stall:{state.progress.tool_actions}-actions-without-relevant-mutation"
        challenge = Challenge(
            challenge_id=uuid.uuid4().hex,
            decision_id=dec_id,
            turn_id=state.turn_id,
            event_id=event_id,
            state_version="",
            decision_version=dec_id,
            hermes_decision="CONTINUE_INVESTIGATION",
            jev_decision="REPLAN",
            confidence=1.0,
            probabilities={"REPLAN": 1.0},
            reason=reason,
            created_at=self._now(),
        )
        state.progress_challenge_issued = True
        state.pending_challenges.append(challenge)
        state.challenge_count += 1
        self._metrics["challenges_created"] += 1
        self._recent_challenges.append(challenge.as_dict())
        return dec_id

    def _activate_progress_stall_control_locked(self, state: TurnState, event_id: str, *, decision_id: str = "") -> str:
        if state.progress.relevant_mutation_attempts:
            return decision_id
        if state.active_control is not None and state.active_control.source == "local-progress-stall":
            return state.active_control.decision_id
        dec_id = decision_id or f"local-{uuid.uuid4().hex}"
        directive = ControlDirective(
            decision_id=dec_id,
            event_id=event_id,
            control="REPLAN",
            confidence=1.0,
            source="local-progress-stall",
            reason="implementation task exceeded investigation budget without task-relative progress",
            created_at=self._now(),
        )
        state.progress.unverified_worktree_attempts_under_stall = 0
        self._activate_control(state, directive)
        self._metrics["progress_stall_replans"] += 1
        self._log("progress_stall_replan", {
            "turn_id": state.turn_id,
            "session_id": state.session_id,
            "tool_actions": state.progress.tool_actions,
            "mutation_attempts": state.progress.mutation_attempts,
            "relevant_mutation_attempts": state.progress.relevant_mutation_attempts,
            "requested_paths": list(state.requested_paths),
            "decision_id": dec_id,
        })
        return dec_id

    def _activate_progress_stall_replan(self, state: TurnState, event_id: str) -> None:
        if state.progress.relevant_mutation_attempts:
            return
        decision_id = f"local-{uuid.uuid4().hex}"
        self._issue_progress_challenge_locked(state, event_id, decision_id=decision_id)
        self._activate_progress_stall_control_locked(state, event_id, decision_id=decision_id)

    def _activate_environment_thrash_replan(self, state: TurnState, event_id: str) -> None:
        decision_id = f"local-{uuid.uuid4().hex}"
        directive = ControlDirective(
            decision_id=decision_id,
            event_id=event_id,
            control="REPLAN",
            confidence=1.0,
            source="local-environment-thrash",
            reason="repeated environment/toolchain setup failures require repository-native recovery",
            created_at=self._now(),
        )
        self._activate_control(state, directive)
        self._metrics["environment_thrash_replans"] += 1
        self._metrics["control_replan"] += 1
        self._log("environment_thrash_replan", {
            "turn_id": state.turn_id,
            "session_id": state.session_id,
            "failure_actions": list(state.environment_failure_actions),
            "decision_id": decision_id,
        })

    def _activate_local_loop_breaker(self, state: TurnState, episode: FailureEpisode) -> None:
        self._activate_local_replan(
            state,
            episode,
            source="local-loop-breaker",
            reason=f"identical failure repeated {episode.count} times",
            decision_type="REPEATED_FAILURE",
            challenge_reason="local-repeated-failure-loop-breaker",
            metric="local_loop_breakers",
        )

    def _activate_deterministic_failure_replan(
        self, state: TurnState, episode: FailureEpisode, deterministic_reason: str
    ) -> None:
        self._activate_local_replan(
            state,
            episode,
            source="local-deterministic-failure",
            reason=f"exact retry cannot fix deterministic failure: {deterministic_reason}",
            decision_type="DETERMINISTIC_FAILURE",
            challenge_reason=f"local-deterministic-failure:{deterministic_reason}",
            metric="deterministic_failure_replans",
        )

    def emit_event(self, event: dict[str, Any]) -> dict[str, Any]:
        if not self._config.enabled:
            return {"accepted": False, "reason": "nervous-disabled"}
        clean = redact(dict(event or {}))
        turn_id = str(clean.get("turn_id") or "")
        session_id = str(clean.get("session_id") or "")
        state = self._resolve_turn(turn_id=turn_id, session_id=session_id)
        if state is None:
            return {"accepted": False, "reason": "no-active-turn"}

        clean.setdefault("event_id", uuid.uuid4().hex)
        clean.setdefault("turn_id", state.turn_id)
        clean.setdefault("session_id", state.session_id)
        clean["type"] = str(clean.get("type") or "OBSERVATION").upper()
        clean.setdefault("origin_event_type", clean["type"])
        clean.setdefault("origin_event_id", clean["event_id"])
        origin_tool = str(clean.get("origin_tool") or "").strip().lower()
        if origin_tool.startswith(("nerve_", "jev_")):
            clean["suppress_remote"] = True
            clean["suppress_reason"] = "nerve-internal"
            with self._lock:
                self._metrics["nerve_internal_seen"] += 1
                self._metrics["nerve_internal_suppressed"] += 1
        if clean["type"] in {"OUTCOME", "CHALLENGE_OUTCOME"}:
            self._append_outcome({"record_type": "outcome", **clean})
            if experience.enabled():
                claim_id = str(clean.get("claim_id") or "").strip()
                if claim_id and "successful" in clean:
                    outcome_kwargs = {
                        "successful": bool(clean.get("successful")),
                        "decision_id": str(clean.get("decision_id") or ""),
                        "receipt_id": str(clean.get("receipt_id") or ""),
                        "tokens_saved": int(clean.get("tokens_saved") or 0),
                        "note": str(clean.get("summary") or clean.get("outcome") or ""),
                    }
                    self._record_experience(
                        lambda store, cid=claim_id, kw=outcome_kwargs: store.record_outcome(cid, **kw)
                    )
                fingerprint = str(clean.get("failure_fingerprint") or "").strip()
                recovery = str(clean.get("recovery") or clean.get("next_action") or "").strip()
                if fingerprint and recovery and "successful" in clean:
                    recovery_kwargs = {
                        "fingerprint": fingerprint,
                        "recovery": recovery,
                        "successful": bool(clean.get("successful")),
                        "evidence_ids": [str(clean.get("event_id") or "")],
                        "scope": clean.get("scope") if isinstance(clean.get("scope"), dict) else None,
                        "tokens_saved": int(clean.get("tokens_saved") or 0),
                    }
                    self._record_experience(lambda store, kw=recovery_kwargs: store.record_recovery(**kw))
            self._metrics["outcomes_recorded"] += 1
            self._log("outcome", clean)
            return {"accepted": True, "forwarded": False, "reason": "outcome-recorded"}
        state_version = str(clean.get("state_version") or state.events_seen + 1)
        decision_version = str(clean.get("decision_version") or clean.get("event_id"))
        clean["state_version"] = state_version
        clean["decision_version"] = decision_version

        with self._lock:
            state.events_seen += 1
            state.last_state_version = state_version
            state.last_decision_version = decision_version
            state.recent_events.append(clean)
            self._metrics["events_seen"] += 1

        route = assess_event(
            clean,
            last_remote_fingerprint=state.last_remote_fingerprint,
            call_threshold=self._config.call_threshold,
        )
        learned_probability = None
        learned_samples = 0
        if self._config.local_learning:
            learned_probability, learned_samples = self._predict_historical(clean)
            if learned_probability is not None and not route.critical:
                learned_threshold = self._config.call_threshold
                if learned_probability >= 0.60:
                    learned_threshold = max(0.20, learned_threshold - 0.12)
                elif learned_probability <= 0.15:
                    learned_threshold = min(0.95, learned_threshold + 0.12)
                from .router import RouteAssessment
                route = RouteAssessment(
                    worth_calling=route.score >= learned_threshold,
                    score=route.score,
                    reasons=tuple(list(route.reasons) + [f"historical-p={learned_probability:.3f}", f"historical-n={learned_samples}"]),
                    critical=route.critical,
                )
        semantic_fp = decision_state_fingerprint(clean)
        router_row = {
            "turn_id": state.turn_id,
            "event_id": clean["event_id"],
            "type": clean["type"],
            "decision_state_fingerprint": semantic_fp,
            **route.as_dict(),
            "historical_useful_disagreement_probability": learned_probability,
            "historical_samples": learned_samples,
        }
        with self._lock:
            self._recent_router.append(router_row)
            if "semantic-hysteresis" in route.reasons:
                self._metrics["decision_lease_reuse"] += 1
            elif state.last_remote_fingerprint and route.worth_calling and semantic_fp != state.last_remote_fingerprint:
                reason = self._lease_invalidation_reason(clean)
                self._metrics["decision_lease_invalidations"] += 1
                self._metrics[f"decision_lease_invalidation_{reason}"] += 1
            if clean["type"] in {"DECISION", "STRATEGY", "ROUTING", "RECOVERY", "COMPLETION", "COMPLETION_CANDIDATE", "COMMIT", "PRIORITIZATION", "HIGH_MATERIALITY_DECISION"}:
                self._metrics["meaningful_decisions"] += 1
        self._log("router", router_row)

        with self._lock:
            admission = state.admission
            if admission == "OFF":
                state.events_suppressed += 1
                self._metrics["events_suppressed"] += 1
                return {"accepted": True, "forwarded": False, "admission": admission, "router": route.as_dict()}
            if admission == "PENDING" and not route.critical:
                state.events_suppressed += 1
                self._metrics["events_suppressed"] += 1
                return {"accepted": True, "forwarded": False, "admission": admission, "router": route.as_dict()}
            if admission == "WATCH" and route.worth_calling:
                state.admission = "ON"
                state.watch_promotions += 1
                self._metrics["watch_promotions"] += 1
                admission = "ON"
                self._log("watch_promoted", {"turn_id": state.turn_id, "event_id": clean["event_id"], "reasons": route.reasons})
            if admission not in {"ON", "PENDING"} or not route.worth_calling:
                state.events_suppressed += 1
                self._metrics["events_suppressed"] += 1
                if "repeated-failure-dedup" in route.reasons:
                    self._metrics["repeated_failure_provider_calls_avoided"] += 1
                return {"accepted": True, "forwarded": False, "admission": admission, "router": route.as_dict()}
            if state.assessment_inflight:
                state.pending_batch.append({
                    "type": clean.get("type"), "event_id": clean.get("event_id"),
                    "goal": clean.get("goal"), "strategy": clean.get("strategy"),
                    "hypothesis": clean.get("hypothesis"), "materiality": clean.get("materiality"),
                    "uncertainty": clean.get("uncertainty"), "novelty": clean.get("novelty"),
                    "consequence": clean.get("consequence"), "risk": clean.get("risk"),
                    "contradiction": clean.get("contradiction"), "status": clean.get("status"),
                    "tool_name": clean.get("tool_name"), "state_version": clean.get("state_version"),
                    "failure_fingerprint": clean.get("failure_fingerprint"),
                    "action_fingerprint": clean.get("action_fingerprint"),
                    "origin_tool": clean.get("origin_tool"),
                    "origin_event_type": clean.get("origin_event_type"),
                    "origin_event_id": clean.get("origin_event_id"),
                    "origin_failure_fingerprint": clean.get("origin_failure_fingerprint"),
                })
                self._metrics["events_batched"] += 1
                return {"accepted": True, "forwarded": False, "reason": "batched-behind-inflight", "router": route.as_dict()}
            if state.provider_calls >= self._config.max_provider_calls_per_turn:
                state.events_suppressed += 1
                self._metrics["budget_suppressed"] += 1
                return {"accepted": True, "forwarded": False, "reason": "provider-budget", "router": route.as_dict()}
            state.assessment_inflight = True
            state.events_forwarded += 1
            self._metrics["events_forwarded"] += 1
            if clean.get("failure_fingerprint"):
                episode = state.failure_episodes.get(str(clean.get("failure_fingerprint")))
                if episode:
                    episode.provider_evaluations += 1

        if not self._enqueue_task("assess", {"turn_id": state.turn_id, "event": clean, "router": route.as_dict()}):
            with self._lock:
                state.assessment_inflight = False
                state.events_forwarded -= 1
                state.events_suppressed += 1
                self._metrics["events_forwarded"] -= 1
                self._metrics["events_suppressed"] += 1
                if clean.get("failure_fingerprint"):
                    episode = state.failure_episodes.get(str(clean.get("failure_fingerprint")))
                    if episode:
                        episode.provider_evaluations -= 1
            return {"accepted": True, "forwarded": False, "reason": "queue-saturated", "admission": admission, "router": route.as_dict()}
        return {"accepted": True, "forwarded": True, "admission": admission, "router": route.as_dict()}

    def observe_tool_call(self, **kwargs: Any) -> dict[str, Any]:
        if not self._config.enabled:
            return {"accepted": False, "reason": "nervous-disabled"}
        with self._nonblocking_io_scope():
            return self._observe_tool_call_impl(**kwargs)

    def _observe_tool_call_impl(self, **kwargs: Any) -> dict[str, Any]:
        tool_name = str(kwargs.get("tool_name") or "")
        status = str(kwargs.get("status") or "")
        raw_args = kwargs.get("args")
        args = raw_args if isinstance(raw_args, dict) else {}
        if tool_name.strip().lower().startswith(("nerve_", "jev_")):
            event_id = str(kwargs.get("tool_call_id") or uuid.uuid4().hex)
            with self._lock:
                self._metrics["nerve_internal_seen"] += 1
                self._metrics["nerve_internal_suppressed"] += 1
            self._log("jev_internal_tool_observation", {
                "event_id": event_id,
                "turn_id": kwargs.get("turn_id"),
                "session_id": kwargs.get("session_id"),
                "origin_tool": tool_name,
                "origin_event_type": "FAILURE" if status.lower() in {"error", "failed", "blocked", "failure"} else "TOOL_RESULT",
                "status": status,
                "reason": "nerve-internal",
            })
            return {
                "accepted": True,
                "forwarded": False,
                "reason": "nerve-internal",
                "origin_tool": tool_name,
                "origin_event_id": event_id,
            }
        raw_error_type = str(kwargs.get("error_type") or "")
        raw_call_id_early = str(kwargs.get("tool_call_id") or "")
        obs_turn_id = str(kwargs.get("turn_id") or "")
        obs_session_id = self._maybe_rebind_from_provenance(
            kwargs.get("turn_provenance"), session_id=str(kwargs.get("session_id") or ""), turn_id=obs_turn_id,
        )
        if status == "blocked" and raw_error_type.startswith("prerequisite_"):
            # The host refused prerequisite dispatch. Count the observation, not a tool failure.
            state = self._resolve_turn(
                turn_id=obs_turn_id, session_id=obs_session_id,
            )
            if state is not None:
                prereq_snap = self._snapshot_prerequisite_capacity(state)
                action_fp = tool_action_fingerprint(tool_name, args)
                with self._lock:
                    state.progress.tool_actions += 1
                    receipt = self._try_build_receipt_locked(
                        state,
                        stage="post_tool",
                        tool_name=tool_name,
                        args=args,
                        tool_call_id=raw_call_id_early,
                        action_fp=action_fp,
                        guard_disposition=raw_error_type,
                        decision="observe",
                        outcome="blocked",
                        prereq_snap=prereq_snap,
                        is_prerequisite_read=True,
                    )
                self._log_receipt(receipt)
            return {"accepted": True, "forwarded": False, "reason": raw_error_type}
        if status == "blocked" and raw_error_type == "plugin_block" and raw_call_id_early:
            state = self._resolve_turn(
                turn_id=obs_turn_id, session_id=obs_session_id,
            )
            if state is not None:
                prereq_snap = self._snapshot_prerequisite_capacity(state)
                action_fp = tool_action_fingerprint(tool_name, args)
                self_progress_block = False
                receipt = None
                with self._lock:
                    if raw_call_id_early in state.progress.progress_blocked_calls:
                        state.progress.progress_blocked_calls.remove(raw_call_id_early)
                        self_progress_block = True
                        # Preserve the denial receipt, but no tool actually ran.
                        receipt = self._try_build_receipt_locked(
                            state,
                            stage="post_tool",
                            tool_name=tool_name,
                            args=args,
                            tool_call_id=raw_call_id_early,
                            action_fp=action_fp,
                            guard_disposition="progress_stall_blocked",
                            decision="observe",
                            outcome="blocked",
                            prereq_snap=prereq_snap,
                            is_prerequisite_read=False,
                        )
                if self_progress_block:
                    self._log_receipt(receipt)
                    return {"accepted": True, "forwarded": False, "reason": "progress-stall-blocked"}
        risk, risk_reasons = infer_tool_risk(tool_name, status)
        result = str(kwargs.get("result") or "")
        error_message = str(kwargs.get("error_message") or "")
        is_failure = status.lower() in {"error", "failed", "blocked", "failure"} or bool(error_message)
        contradiction = any(token in (result + " " + error_message).lower() for token in (
            "unexpected", "contradict", "mismatch", "failed", "failure", "error", "not found", "denied"
        ))
        event_type = "FAILURE" if is_failure else "TOOL_RESULT"
        raw_call_id = str(kwargs.get("tool_call_id") or "")
        event_id = raw_call_id or uuid.uuid4().hex
        action_fp = tool_action_fingerprint(tool_name, args)
        exit_code = kwargs.get("exit_code", kwargs.get("returncode"))
        fail_fp = (
            failure_fingerprint(
                tool_name=tool_name,
                args=args,
                status=status,
                result=result,
                error_message=error_message,
                exit_code=exit_code,
            )
            if is_failure
            else ""
        )
        repeat_count = 0
        deterministic_reason = _deterministic_failure_reason(status, result, error_message) if is_failure else ""
        policy_memory_reason = tool_wide_policy_reason(tool_name, status, result, error_message) if is_failure else ""
        env_failure = environment_failure(tool_name, args, status, result, error_message)
        state = self._resolve_turn(turn_id=obs_turn_id, session_id=obs_session_id)
        post_receipt: dict[str, Any] | None = None
        verified_wt_log_payload: dict[str, Any] | None = None
        active_blocking = False
        verification_disproved = False
        ledger_invalidate_sid = ""
        if state is not None:
            prereq_snap = self._snapshot_prerequisite_capacity(state)
            pending_snapshot: WorktreeSnapshot | None = None
            req_paths_for_wt: tuple[str, ...] = ()
            pending_digest_map: dict[str, str] | None = None
            with self._lock:
                if state.pending_worktree_snapshots:
                    if raw_call_id and raw_call_id in state.pending_worktree_snapshots:
                        pending_snapshot = state.pending_worktree_snapshots.pop(raw_call_id, None)
                    else:
                        pending_snapshot = state.pending_worktree_snapshots.pop(f"fp:{action_fp}", None)
                req_paths_for_wt = state.requested_paths
                scope_for_obs = state.target_scope
                report_only_obs = state.report_only_review
                if raw_call_id and (
                    _is_execute_code(tool_name)
                    or str(tool_name or "").strip().lower().rsplit(":", 1)[-1] in {"terminal", "skill_manage"}
                ):
                    pending_digest_map = state.pending_digests.pop(raw_call_id, None)
            raw_result_value = kwargs.get("result") if kwargs.get("result") is not None else result
            exec_semantics = None
            exec_mut_relevant = False
            if _is_execute_code(tool_name):
                exec_semantics = classify_post_call(
                    tool_name, args, raw_result_value, status=status, error_message=error_message,
                    pre_digests=pending_digest_map,
                    requested=req_paths_for_wt,
                )
                if exec_semantics.is_mutation:
                    eval_fn = self._scope_resolver.evaluate_all if report_only_obs else self._scope_resolver.evaluate
                    allow_exec_home = is_hermes_self_management_mutation(tool_name, args)
                    exec_mut_relevant = bool(
                        exec_semantics.mutated_paths
                        and eval_fn(
                            exec_semantics.mutated_paths, scope_for_obs, allow_hermes_home=allow_exec_home,
                        ).relevant
                    )
            selected_obs_tool = str(tool_name or "").strip().lower().rsplit(":", 1)[-1]
            obs_guard_kind = _guard_kind(tool_name, args) if exec_semantics is None else ""
            direct_mut_relevant = (
                self._is_mutation_relevant(
                    tool_name, args, scope_for_obs, req_paths_for_wt, strict_all_paths=report_only_obs
                )
                if exec_semantics is None and obs_guard_kind == "mutation"
                else False
            )
            # Pre-compute direct CLI / skill_manage mutation success & verified paths outside self._lock.
            direct_mut_succeeded = False
            verified_direct_paths: tuple[str, ...] = ()
            if exec_semantics is None and obs_guard_kind == "mutation":
                if selected_obs_tool == "terminal":
                    direct_mut_succeeded = (not is_failure) and terminal_command_succeeded(
                        status=status,
                        result=raw_result_value,
                        error_message=error_message,
                        exit_code=exit_code,
                    )
                elif selected_obs_tool == "skill_manage":
                    skill_env: dict[str, Any] = {}
                    if isinstance(raw_result_value, dict):
                        skill_env = raw_result_value
                    elif isinstance(raw_result_value, str) and raw_result_value.strip().startswith("{"):
                        try:
                            parsed_env = json.loads(raw_result_value)
                            if isinstance(parsed_env, dict):
                                skill_env = parsed_env
                        except ValueError:
                            pass
                    direct_mut_succeeded = (
                        (not is_failure)
                        and status.lower() in {"ok", "success", "passed"}
                        and skill_env.get("success") is not False
                        and not skill_env.get("error")
                    )
                else:
                    direct_mut_succeeded = (not is_failure) and status.lower() in {"ok", "success", "passed"}
                if direct_mut_succeeded and direct_mut_relevant and selected_obs_tool in {"terminal", "skill_manage"}:
                    cand_paths = mutation_paths(tool_name, args)
                    after_digests = file_digests(cand_paths) if cand_paths else {}
                    before_digests = pending_digest_map or {}
                    staged_ok = False
                    if selected_obs_tool == "skill_manage":
                        if isinstance(raw_result_value, dict):
                            staged_ok = raw_result_value.get("success") is True and raw_result_value.get("staged") is True
                        elif isinstance(raw_result_value, str) and raw_result_value.strip().startswith("{"):
                            try:
                                p_env = json.loads(raw_result_value)
                                staged_ok = isinstance(p_env, dict) and p_env.get("success") is True and p_env.get("staged") is True
                            except ValueError:
                                pass
                    verified_list: list[str] = []
                    for mp in cand_paths:
                        digest_changed = mp in before_digests and after_digests.get(mp, "") != before_digests.get(mp, "")
                        if digest_changed or after_digests.get(mp, "") != "" or staged_ok:
                            verified_list.append(mp)
                    verified_direct_paths = tuple(verified_list)
            worktree_transition = None
            wt_scope_ok = True
            if pending_snapshot is not None:
                cmd_ok = (not is_failure) and terminal_command_succeeded(
                    status=status,
                    result=raw_result_value,
                    error_message=error_message,
                    exit_code=exit_code,
                )
                worktree_transition = verify_worktree_transition(
                    pending_snapshot,
                    command_succeeded=cmd_ok,
                    requested_paths=req_paths_for_wt,
                )
                if worktree_transition is not None and worktree_transition.verified and scope_for_obs.authorized_roots:
                    full_wt_paths = [os.path.join(worktree_transition.toplevel, vp) for vp in worktree_transition.verified_paths]
                    eval_fn = self._scope_resolver.evaluate_all if report_only_obs else self._scope_resolver.evaluate
                    wt_scope_ok = eval_fn(full_wt_paths, scope_for_obs).relevant
            with self._lock:
                is_prereq = (
                    bool(raw_call_id and raw_call_id in state.progress.admitted_prerequisite_calls)
                    or str(kwargs.get("error_type") or "").startswith("prerequisite_")
                )
                boot_skill_exempt = (
                    state.task_intent_disposition != "trusted"
                    and not is_prereq
                    and not is_failure
                    and is_boot_or_skill_overhead(tool_name, args)
                    and bool(action_fp)
                    and action_fp not in state.progress.exempt_boot_skill_fps
                    and len(state.progress.exempt_boot_skill_fps) < _MAX_EXEMPT_BOOT_SKILL_ACTIONS
                )
                if boot_skill_exempt:
                    state.progress.exempt_boot_skill_fps.add(action_fp)
                else:
                    state.progress.tool_actions += 1
                kind = _guard_kind(tool_name, args)
                guard_disp = "prerequisite_observed" if is_prereq else "observed"
                verified_wt_mutation = False
                if exec_semantics is not None:
                    if exec_semantics.is_mutation:
                        state.progress.mutation_attempts += 1
                        if state.required_outputs and not is_failure:
                            for target in state.required_outputs:
                                if changed_paths_relevant(list(exec_semantics.mutated_paths), (target,)):
                                    state.progress.produced_outputs.add(target)
                        if (state.task_intent_disposition != "trusted" or state.change_required) and exec_mut_relevant:
                            state.progress.relevant_mutation_attempts += 1
                            if not is_failure:
                                state.progress.successful_relevant_mutations += 1
                                self._record_verified_paths_locked(state, exec_semantics.mutated_paths)
                            if state.active_control is not None and state.active_control.source == "local-progress-stall":
                                self._metrics["controls_followed"] += 1
                                self._record_control_lifecycle(
                                    state, state.active_control, stage="next_action", disposition="followed",
                                    proposed_action_fingerprint=action_fp,
                                )
                                state.active_control = None
                    elif exec_semantics.dynamic_mutation_intent:
                        state.progress.unverified_dynamic_attempts += 1
                        self._metrics["progress_unverified_dynamic_attempts"] += 1
                    if exec_semantics.is_test:
                        if exec_semantics.test_passed:
                            state.progress.verified_test_passes += 1
                        elif exec_semantics.exit_code not in (None, 0) or is_failure:
                            verification_disproved = True
                elif kind == "mutation":
                    deferred_cli_or_skill = selected_obs_tool in {"terminal", "skill_manage"}
                    state.progress.mutation_attempts += 1
                    if (
                        state.required_outputs
                        and direct_mut_succeeded
                        and (not state.report_only_review or direct_mut_relevant)
                    ):
                        update_output_evidence(state.progress.produced_outputs, state.required_outputs, tool_name, args)
                    if (state.task_intent_disposition != "trusted" or state.change_required) and direct_mut_relevant:
                        if not deferred_cli_or_skill or direct_mut_succeeded:
                            state.progress.relevant_mutation_attempts += 1
                        elif deferred_cli_or_skill:
                            state.progress.unverified_dynamic_attempts += 1
                        if direct_mut_succeeded:
                            state.progress.successful_relevant_mutations += 1
                            if verified_direct_paths:
                                self._record_verified_paths_locked(state, verified_direct_paths)
                            if state.active_control is not None and state.active_control.source == "local-progress-stall":
                                self._metrics["controls_followed"] += 1
                                self._record_control_lifecycle(
                                    state, state.active_control, stage="next_action", disposition="followed",
                                    proposed_action_fingerprint=action_fp,
                                )
                                state.active_control = None
                elif worktree_transition is not None and worktree_transition.verified and wt_scope_ok:
                    verified_wt_mutation = True
                    guard_disp = "worktree_mutation_verified"
                    state.progress.mutation_attempts += 1
                    if state.task_intent_disposition != "trusted" or state.change_required:
                        state.progress.relevant_mutation_attempts += 1
                        state.progress.successful_relevant_mutations += 1
                        state.progress.unverified_worktree_attempts_under_stall = 0
                        self._record_verified_paths_locked(state, worktree_transition.verified_paths)
                        if state.required_outputs and worktree_transition.non_deleted_paths:
                            for target in state.required_outputs:
                                if changed_paths_relevant(worktree_transition.non_deleted_paths, (target,)):
                                    state.progress.produced_outputs.add(target)
                        if state.active_control is not None and state.active_control.source == "local-progress-stall":
                            self._metrics["controls_followed"] += 1
                            self._record_control_lifecycle(
                                state,
                                state.active_control,
                                stage="next_action",
                                disposition="followed",
                                proposed_action_fingerprint=action_fp,
                            )
                            state.active_control = None
                    verified_wt_log_payload = {
                        "turn_id": state.turn_id,
                        "session_id": state.session_id,
                        "transition_kind": worktree_transition.transition_kind,
                        "toplevel": worktree_transition.toplevel,
                        "new_head_sha": worktree_transition.new_head_sha,
                        "verified_path_count": len(worktree_transition.verified_paths),
                    }
                elif kind == "test":
                    if (test_succeeded(status, raw_result_value, error_message)
                            and not test_result_masked(str((args or {}).get("command") or ""))):
                        state.progress.verified_test_passes += 1
                    else:
                        test_sem = classify_post_call(
                            tool_name, args, raw_result_value, status=status, error_message=error_message,
                        )
                        if test_sem.exit_code not in (None, 0) or status.lower() in {"error", "failed", "failure"}:
                            verification_disproved = True
                if verification_disproved:
                    # A failing run disproves earlier verification: re-establish it.
                    if state.progress.verified_test_passes:
                        self._metrics["progress_verification_invalidated"] += 1
                    state.progress.verified_test_passes = 0
                    if state.session_id and (state.inherited_from_ledger or state.session_id in self._last_turn_outcome):
                        ledger_invalidate_sid = state.session_id
                stall_active = state.active_control is not None and state.active_control.source == "local-progress-stall"
                transition = self._guard_machine.after_observation(
                    current_phase=state.guard_phase,  # type: ignore[arg-type]
                    change_required=(state.change_required and not state.report_only_review),
                    immediate_block=state.immediate_stall_block,
                    tool_actions=state.progress.tool_actions,
                    relevant_mutation_attempts=state.progress.relevant_mutation_attempts,
                    challenge_already_issued=state.progress_challenge_issued,
                    stall_control_active=stall_active,
                )
                state.guard_phase = transition.next_phase
                if transition.issue_soft_challenge and transition.activate_stall_control:
                    self._activate_progress_stall_replan(state, event_id)
                    guard_disp = "progress_stall_activated"
                elif transition.issue_soft_challenge:
                    self._issue_progress_challenge_locked(state, event_id)
                    guard_disp = "progress_challenge_activated"
                elif transition.activate_stall_control:
                    self._activate_progress_stall_control_locked(state, event_id)
                    guard_disp = "progress_stall_activated"
                if (
                    not is_failure
                    and state.active_control is not None
                    and state.active_control.source == "local-environment-thrash"
                    and not environment_action(tool_name, args)
                ):
                    self._metrics["controls_followed"] += 1
                    self._record_control_lifecycle(
                        state, state.active_control, stage="next_action", disposition="followed",
                        proposed_action_fingerprint=action_fp,
                    )
                    state.active_control = None
                if is_failure:
                    episode = state.failure_episodes.get(fail_fp)
                    if episode is None:
                        episode = FailureEpisode(
                            fingerprint=fail_fp,
                            action_fingerprint=action_fp,
                            first_event_id=event_id,
                        )
                        state.failure_episodes[fail_fp] = episode
                        self._metrics["failure_episodes"] += 1
                    episode.count += 1
                    episode.last_event_id = event_id
                    repeat_count = episode.count
                    if repeat_count >= 2:
                        self._metrics["repeated_failures_seen"] += 1
                    if deterministic_reason and repeat_count == 1:
                        self._activate_deterministic_failure_replan(state, episode, deterministic_reason)
                        guard_disp = "deterministic_failure_activated"
                    elif repeat_count >= self._config.repeated_failure_local_replan_at:
                        self._activate_local_loop_breaker(state, episode)
                        guard_disp = "loop_breaker_activated"
                    active_blocking = (
                        state.active_control is not None
                        and state.active_control.control in BLOCKING_CONTROLS
                    )
                    if env_failure and action_fp not in state.environment_failure_actions:
                        state.environment_failure_actions.append(action_fp)
                        self._metrics["environment_toolchain_failures"] += 1
                        if len(state.environment_failure_actions) >= 2:
                            self._activate_environment_thrash_replan(state, event_id)
                            guard_disp = "env_thrash_activated"
                outcome_tok = "error" if is_failure and not status else (status or ("error" if is_failure else "ok"))
                post_receipt = self._try_build_receipt_locked(
                    state,
                    stage="post_tool",
                    tool_name=tool_name,
                    args=args,
                    tool_call_id=raw_call_id or event_id,
                    action_fp=action_fp,
                    guard_disposition=guard_disp,
                    decision="observe",
                    outcome=outcome_tok,
                    prereq_snap=prereq_snap,
                    is_prerequisite_read=is_prereq,
                    verified_worktree_mutation=verified_wt_mutation,
                    mutation_relevant_override=(direct_mut_relevant if kind == "mutation" else None),
                )
        if verified_wt_log_payload is not None:
            self._log("worktree_progress_verified", verified_wt_log_payload)
        if ledger_invalidate_sid:
            try:
                self._ledger.invalidate(ledger_invalidate_sid)
            except Exception:
                with self._lock:
                    self._metrics["ledger_errors"] += 1
        if is_failure and state is not None:
            if (policy_memory_reason and repeat_count == 1
                    and self._policy_memory is not None and not active_blocking):
                pm = self._policy_memory
                ev_fp = fail_fp or action_fp

                def _persist_policy() -> None:
                    remembered = pm.remember(
                        tool_name=tool_name,
                        reason=policy_memory_reason,
                        evidence_fingerprint=ev_fp,
                    )
                    if remembered is not None:
                        with self._lock:
                            self._metrics["policy_memory_records"] += 1

                if self._defer_io_active():
                    self._enqueue_io("policy_memory", _persist_policy)
                else:
                    _persist_policy()
            if repeat_count >= 2:
                event_type = "REPEATED_FAILURE"
        self._log_receipt(post_receipt)

        event = {
            "type": event_type,
            "turn_id": kwargs.get("turn_id"),
            "session_id": kwargs.get("session_id"),
            "event_id": event_id,
            "tool_name": tool_name,
            "origin_tool": tool_name,
            "origin_event_type": event_type,
            "origin_event_id": event_id,
            "origin_failure_fingerprint": fail_fp,
            "status": status,
            "risk": risk,
            "risk_reasons": risk_reasons,
            "novelty": 0.7 if contradiction and repeat_count <= 1 else 0.15,
            "uncertainty": 0.65 if is_failure else 0.15,
            "contradiction": contradiction,
            "repeated_failure": repeat_count >= 2,
            "deterministic_failure": bool(deterministic_reason),
            "deterministic_failure_reason": deterministic_reason,
            "failure_repeat_count": repeat_count,
            "failure_fingerprint": fail_fp,
            "action_fingerprint": action_fp,
            "state": {
                "args": args,
                "result_preview": result[: self._config.event_preview_chars],
                "error": error_message[:500],
                "duration_ms": kwargs.get("duration_ms"),
                "exit_code": kwargs.get("exit_code", kwargs.get("returncode")),
            },
        }
        # Obvious deterministic failures are resolved locally: an exact retry cannot
        # change a policy/schema/path result, so avoid spending a provider call on it.
        # Other first failures remain eligible for remote assessment; exact repeats
        # are intentionally local until state/evidence changes.
        if deterministic_reason:
            event["suppress_remote"] = True
            event["suppress_reason"] = "deterministic-failure-local-replan"
        elif repeat_count >= 2:
            event["suppress_remote"] = True
            event["suppress_reason"] = "repeated-failure-dedup"
        return self.emit_event(event)

    def before_tool_call(self, *, reserve_prerequisite_read=None, **kwargs: Any) -> dict[str, Any] | None:
        """Local control-lease enforcement at Hermes' pre-tool execution seam.

        No provider call occurs here. This is the piece v0.2.0 lacked: a remote
        REPLAN/GATHER_EVIDENCE decision can now constrain the next exact action,
        and the local repeated-failure breaker works even when Jev is late.
        """
        if not self._config.enabled:
            return None
        tool_name = str(kwargs.get("tool_name") or "")
        if tool_name.startswith(("nerve_", "jev_")):
            return None
        raw_args = kwargs.get("args")
        args = raw_args if isinstance(raw_args, dict) else {}
        pre_turn_id = str(kwargs.get("turn_id") or "")
        pre_session_id = self._maybe_rebind_from_provenance(
            kwargs.get("turn_provenance"), session_id=str(kwargs.get("session_id") or ""), turn_id=pre_turn_id,
        )
        state = self._resolve_turn(turn_id=pre_turn_id, session_id=pre_session_id)
        if state is None:
            return None
        proposed_fp = tool_action_fingerprint(tool_name, args)
        raw_call_id = kwargs.get("tool_call_id") or ""
        snap_key = str(raw_call_id) if isinstance(raw_call_id, str) and raw_call_id else f"fp:{proposed_fp}"
        if self._config.mode == "shadow":
            if _guard_kind(tool_name, args) != "mutation":
                with self._lock:
                    turn_finished = state.finished
                    auth_wts = state.authorized_worktrees
                    req_paths = state.requested_paths
                shadow_snap = (
                    capture_worktree_baseline(
                        tool_name,
                        args,
                        authorized_worktrees=auth_wts,
                        requested_paths=req_paths,
                    )
                    if not turn_finished
                    else None
                )
                if shadow_snap is not None:
                    with self._lock:
                        if not state.finished:
                            state.pending_worktree_snapshots[snap_key] = shadow_snap
                            while len(state.pending_worktree_snapshots) > MAX_PENDING_WORKTREE_SNAPSHOTS:
                                oldest = next(iter(state.pending_worktree_snapshots))
                                state.pending_worktree_snapshots.pop(oldest, None)
            return None
        # Round-6 (N-25): runtime-wide unattended tool-policy memory. Only
        # proven whole-tool blocks are remembered (short TTL, keyed by mode and
        # config); an approval-gated terminal command can never teach a ban on
        # all terminal use. De-confliction (review item 4): an ACTIVE control
        # directive (environment-thrash, progress guard, ...) always takes
        # precedence over a policy-memory ban.
        memory = (
            self._policy_memory.blocked(tool_name)
            if self._policy_memory is not None and state.active_control is None
            else None
        )
        if memory is not None:
            prereq_snap = self._snapshot_prerequisite_capacity(state)
            with self._lock:
                self._metrics["policy_memory_prevented_calls"] += 1
                self._metrics["policy_memory_hits"] += 1
                receipt = self._try_build_receipt_locked(
                    state,
                    stage="pre_tool",
                    tool_name=tool_name,
                    args=args,
                    tool_call_id=raw_call_id,
                    action_fp=proposed_fp,
                    guard_disposition="policy_memory_blocked",
                    decision="block",
                    outcome="blocked",
                    prereq_snap=prereq_snap,
                )
            self._log("policy_memory_enforced", {
                "tool_name": tool_name,
                "reason": memory.reason,
                "evidence_fingerprint": memory.evidence_fingerprint,
                "expires_at_epoch": memory.expires_at_epoch,
            })
            self._log_receipt(receipt)
            return {
                "action": "block",
                "message": (
                    f"[NERVE_POLICY_MEMORY] Nerve policy memory prevents {tool_name} in this Hermes execution mode because the tool previously "
                    "hit a deterministic unattended-policy block. Use a different allowed tool. The memory expires "
                    "automatically when the execution mode/config changes or its TTL elapses."
                ),
            }
        worktree_snapshot: WorktreeSnapshot | None = None
        selected_pre_tool = str(tool_name or "").strip().lower().rsplit(":", 1)[-1]
        if _is_execute_code(tool_name):
            # Stage 1: snapshot candidate digests so Stage 2 can prove a real write.
            pre_exec = classify_pre_call(tool_name, args)
            with self._lock:
                req_for_digest = state.requested_paths
            candidates = tuple(dict.fromkeys([*pre_exec.mutated_paths, *req_for_digest]))
            call_key = str(raw_call_id) if isinstance(raw_call_id, str) and raw_call_id else ""
            if call_key and candidates:
                digests = file_digests(candidates)
                with self._lock:
                    if len(state.pending_digests) >= 64:
                        state.pending_digests.pop(next(iter(state.pending_digests)))
                    state.pending_digests[call_key] = digests
        elif selected_pre_tool in {"terminal", "skill_manage"} and _guard_kind(tool_name, args) == "mutation":
            cli_candidates = mutation_paths(tool_name, args)
            call_key = str(raw_call_id) if isinstance(raw_call_id, str) and raw_call_id else ""
            if call_key and cli_candidates:
                digests = file_digests(cli_candidates)
                with self._lock:
                    if len(state.pending_digests) >= 64:
                        state.pending_digests.pop(next(iter(state.pending_digests)))
                    state.pending_digests[call_key] = digests
        if _guard_kind(tool_name, args) != "mutation":
            with self._lock:
                turn_finished = state.finished
                auth_wts = state.authorized_worktrees
                req_paths = state.requested_paths
            if not turn_finished:
                worktree_snapshot = capture_worktree_baseline(
                    tool_name,
                    args,
                    authorized_worktrees=auth_wts,
                    requested_paths=req_paths,
                )
        with self._lock:
            progress = state.active_control
            scope_for_pre = state.target_scope
            req_for_pre = state.requested_paths
            report_only_pre = state.report_only_review
            eligible = (
                progress is not None and progress.source == "local-progress-stall"
                and progress.control in BLOCKING_CONTROLS and not state.finished
                and state.task_intent_disposition == "trusted" and state.session_id == pre_session_id
                and _guard_kind(tool_name, args) != "mutation"
                and worktree_snapshot is None
            )
        if eligible:
            reservation = self._reserve_progress_read(
                reserve_prerequisite_read, state, tool_name, kwargs.get("tool_call_id"),
            )
            if reservation == "error":
                try:
                    prereq_snap = self._snapshot_prerequisite_capacity(state)
                    with self._lock:
                        err_receipt = self._build_receipt_locked(
                            state,
                            stage="pre_tool",
                            tool_name=tool_name,
                            args=args,
                            tool_call_id=raw_call_id,
                            action_fp=proposed_fp,
                            guard_disposition="prerequisite_bookkeeping_error",
                            decision="block",
                            outcome="error",
                            prereq_snap=prereq_snap,
                            active_control_source_override=progress.source if progress is not None else "",
                        )
                    self._log("accounting_receipt", err_receipt)
                except Exception:
                    pass
                return {"action": "block", "message": "Nerve prerequisite bookkeeping unavailable; no read dispatched."}
            if reservation == "reserved":
                try:
                    prereq_snap = self._snapshot_prerequisite_capacity(state)
                    admitted_receipt = None
                    with self._lock:
                        if not state.finished and state.active_control is progress:
                            if isinstance(raw_call_id, str) and raw_call_id:
                                state.progress.admitted_prerequisite_calls.append(raw_call_id)
                            admitted_receipt = self._build_receipt_locked(
                                state,
                                stage="pre_tool",
                                tool_name=tool_name,
                                args=args,
                                tool_call_id=raw_call_id,
                                action_fp=proposed_fp,
                                guard_disposition="prerequisite_admitted",
                                decision="allow",
                                outcome="reserved",
                                prereq_snap=prereq_snap,
                                is_prerequisite_read=True,
                                active_control_source_override=progress.source if progress is not None else "",
                            )
                    if admitted_receipt is not None:
                        self._log("accounting_receipt", admitted_receipt)
                        return None  # Decline only our progress veto; other callbacks still run.
                except Exception:
                    return {"action": "block", "message": "Nerve prerequisite bookkeeping unavailable; no read dispatched."}
        prereq_snap = self._snapshot_prerequisite_capacity(state)
        pre_is_mutation = _guard_kind(tool_name, args) == "mutation"
        pre_is_release = is_release_action(tool_name, args)
        pre_relevant_mutation = (
            self._is_mutation_relevant(
                tool_name, args, scope_for_pre, req_for_pre, strict_all_paths=report_only_pre
            )
            if pre_is_mutation
            else False
        )
        pre_exec_obj = classify_pre_call(tool_name, args) if _is_execute_code(tool_name) else None
        pre_exec_eval_fn = self._scope_resolver.evaluate_all if report_only_pre else self._scope_resolver.evaluate
        allow_pre_exec_home = is_hermes_self_management_mutation(tool_name, args) if pre_exec_obj is not None else False
        pre_exec_static_relevant = (
            bool(pre_exec_obj and pre_exec_obj.is_mutation)
            and (
                bool(pre_exec_obj.mutated_paths)
                and pre_exec_eval_fn(
                    pre_exec_obj.mutated_paths, scope_for_pre, allow_hermes_home=allow_pre_exec_home,
                ).relevant
            )
        )
        if report_only_pre:
            unauthorized_report_mutation = (
                pre_is_release
                or (pre_is_mutation and not pre_relevant_mutation)
                or (
                    pre_exec_obj is not None
                    and (
                        pre_exec_obj.dynamic_mutation_intent
                        or (pre_exec_obj.is_mutation and not pre_exec_static_relevant)
                    )
                )
            )
            if unauthorized_report_mutation:
                with self._lock:
                    self._metrics["progress_irrelevant_mutations"] += 1
                    if raw_call_id:
                        state.progress.progress_blocked_calls.append(raw_call_id)
                    ro_receipt = self._try_build_receipt_locked(
                        state,
                        stage="pre_tool",
                        tool_name=tool_name,
                        args=args,
                        tool_call_id=raw_call_id,
                        action_fp=proposed_fp,
                        guard_disposition="report_only_mutation_blocked",
                        decision="block",
                        outcome="blocked",
                        prereq_snap=prereq_snap,
                        mutation_relevant_override=False,
                    )
                self._log("report_only_mutation_blocked", {
                    "turn_id": state.turn_id,
                    "session_id": state.session_id,
                    "tool_name": tool_name,
                    "proposed_action_fingerprint": proposed_fp,
                    "requested_paths": list(req_for_pre),
                })
                self._log_receipt(ro_receipt)
                return {
                    "action": "block",
                    "message": (
                        "Nerve report-only review guard denies mutating application, test, or unrelated paths. "
                        "Only the authorized review report path may be written."
                    ),
                }
        verdict: dict[str, Any] | None = None
        control_log_payload: dict[str, Any] | None = None
        with self._lock:
            directive = state.active_control
            pre_source = directive.source if directive is not None else ""
            if directive is None:
                pre_receipt = self._try_build_receipt_locked(
                    state,
                    stage="pre_tool",
                    tool_name=tool_name,
                    args=args,
                    tool_call_id=raw_call_id,
                    action_fp=proposed_fp,
                    guard_disposition="allowed",
                    decision="allow",
                    outcome="allowed",
                    prereq_snap=prereq_snap,
                    active_control_source_override="",
                )
            else:
                same_action = bool(directive.action_fingerprint and proposed_fp == directive.action_fingerprint)
                progress_control = directive.source == "local-progress-stall" and directive.control in BLOCKING_CONTROLS
                environment_control = directive.source == "local-environment-thrash" and directive.control in BLOCKING_CONTROLS
                mutation = pre_is_mutation
                relevant_mutation = pre_relevant_mutation
                exec_admit = False
                if pre_exec_obj is not None:
                    # Stage 1 admission is advisory: a static write aimed at a target (or a
                    # bounded dynamic write) may pass the guard, but never clears it.
                    relevant_mutation = pre_exec_static_relevant
                    exec_admit = relevant_mutation or (
                        pre_exec_obj.dynamic_mutation_intent
                        and dynamic_admission_allowed(state.progress.unverified_dynamic_attempts)
                    )
                    mutation = pre_exec_obj.is_mutation or exec_admit
                elif selected_pre_tool in {"terminal", "skill_manage"} and pre_is_mutation:
                    # CLI / skill_manage mutations admit under stall only when scope-relevant (without
                    # clearing active_control until observe_tool_call confirms exit_code==0 / success!=False);
                    # out-of-scope or escalated CLI mutations stay blocked under stall.
                    relevant_mutation = False
                    exec_admit = pre_relevant_mutation and dynamic_admission_allowed(
                        state.progress.unverified_dynamic_attempts
                    )
                    mutation = False
                if not directive.delivered:
                    directive.delivered = True
                    self._metrics["controls_delivered"] += 1
                    self._record_control_lifecycle(state, directive, stage="delivered", disposition="pre-tool")
                if directive.control == "RETRY":
                    self._metrics["controls_followed"] += 1
                    self._record_control_lifecycle(
                        state, directive, stage="next_action", disposition="followed",
                        proposed_action_fingerprint=proposed_fp,
                    )
                    state.active_control = None
                    guard_disp, dec, out_tok = "control_followed", "allow", "allowed"
                elif environment_control:
                    if environment_action(tool_name, args):
                        directive.attempted_overrides += 1
                        self._metrics["control_override_attempts"] += 1
                        self._metrics["controls_enforced"] += 1
                        self._metrics["environment_thrash_prevented_calls"] += 1
                        self._record_control_lifecycle(
                            state, directive, stage="next_action", disposition="enforced",
                            proposed_action_fingerprint=proposed_fp, attempted_override=True,
                        )
                        verdict = {
                            "action": "block",
                            "message": (
                                "Nerve detected repeated environment/toolchain thrash. "
                                "Inspect the repository's native test configuration or available runner "
                                "before another package, virtualenv, or test-environment attempt."
                            ),
                        }
                        guard_disp, dec, out_tok = "env_thrash_blocked", "block", "blocked"
                    else:
                        guard_disp, dec, out_tok = "allowed", "allow", "allowed"
                elif progress_control:
                    is_wt_prep = (
                        str(tool_name or "").strip().lower().rsplit(":", 1)[-1] == "terminal"
                        and not any(
                            r.get("stage") == "pre_tool"
                            and r.get("guard_disposition") == "worktree_prep_under_stall"
                            and r.get("action_fingerprint") == proposed_fp
                            for r in state.progress.receipts
                        )
                        and is_dedicated_worktree_prep_command(
                            str((args or {}).get("command") or ""),
                            args,
                            authorized_worktrees=state.authorized_worktrees,
                            requested_paths=state.requested_paths,
                        )
                    )
                    stall_decision = self._guard_machine.evaluate_under_stall(
                        exec_admit=exec_admit,
                        relevant_mutation=relevant_mutation,
                        is_mutation=mutation,
                        has_worktree_snapshot=(worktree_snapshot is not None),
                        unverified_worktree_attempts=state.progress.unverified_worktree_attempts_under_stall,
                        is_test=(_guard_kind(tool_name, args) == "test"),
                        baseline_test_runs=state.progress.baseline_test_runs,
                        is_worktree_prep=is_wt_prep,
                        worktree_prep_attempts=state.progress.worktree_prep_attempts_under_stall,
                        same_action=same_action,
                        stall_override_attempts=state.progress.stall_override_attempts,
                        loop_breaker_threshold=self._config.repeated_failure_local_replan_at,
                    )
                    state.guard_phase = stall_decision.next_phase
                    if stall_decision.clear_stall_control:
                        self._metrics["controls_followed"] += 1
                        self._record_control_lifecycle(
                            state, directive, stage="next_action", disposition="followed",
                            proposed_action_fingerprint=proposed_fp,
                        )
                        state.progress.unverified_worktree_attempts_under_stall = 0
                        state.active_control = None
                    if stall_decision.disposition == "unrelated_mutation_under_stall":
                        self._metrics["progress_irrelevant_mutations"] += 1
                        self._log("progress_irrelevant_mutation", {
                            **directive.as_dict(), "tool_name": tool_name,
                            "proposed_action_fingerprint": proposed_fp,
                            "requested_paths": list(state.requested_paths),
                        })
                    if stall_decision.increment_worktree_candidates:
                        state.progress.unverified_worktree_attempts_under_stall += 1
                    if stall_decision.increment_baseline_tests:
                        state.progress.baseline_test_runs += 1
                    if stall_decision.increment_worktree_prep:
                        state.progress.worktree_prep_attempts_under_stall += 1
                    if stall_decision.action == "block":
                        directive.attempted_overrides += 1
                        if stall_decision.increment_stall_overrides:
                            state.progress.stall_override_attempts += 1
                        if stall_decision.escalate_loop_breaker:
                            self._metrics["local_loop_breakers"] += 1
                        self._metrics["control_override_attempts"] += 1
                        self._metrics["controls_enforced"] += 1
                        self._metrics["progress_stall_prevented_calls"] += 1
                        self._record_control_lifecycle(
                            state, directive, stage="next_action", disposition="enforced",
                            proposed_action_fingerprint=proposed_fp, attempted_override=True,
                        )
                        verdict = {"action": "block", "message": stall_decision.message}
                        if raw_call_id:
                            state.progress.progress_blocked_calls.append(raw_call_id)
                        guard_disp, dec, out_tok = stall_decision.disposition, "block", "blocked"
                    else:
                        guard_disp, dec, out_tok = stall_decision.disposition, "allow", "allowed"
                elif directive.control in BLOCKING_CONTROLS and same_action:
                    directive.attempted_overrides += 1
                    self._metrics["control_override_attempts"] += 1
                    self._metrics["controls_enforced"] += 1
                    if directive.failure_fingerprint in state.failure_episodes:
                        state.failure_episodes[directive.failure_fingerprint].blocked_attempts += 1
                    self._record_control_lifecycle(
                        state, directive, stage="next_action", disposition="enforced",
                        proposed_action_fingerprint=proposed_fp, attempted_override=True,
                    )
                    message = (
                        f"Nerve {directive.control} control {directive.decision_id} prevents repeating the exact action "
                        "that already failed. Choose a materially different diagnostic/recovery step"
                        + (" or escalate." if directive.control == "ESCALATE" else ".")
                    )
                    control_log_payload = {
                        **directive.as_dict(),
                        "tool_name": tool_name,
                        "proposed_action_fingerprint": proposed_fp,
                    }
                    verdict = {"action": "block", "message": message}
                    guard_disp, dec, out_tok = "control_blocked", "block", "blocked"
                else:
                    self._metrics["controls_followed"] += 1
                    self._record_control_lifecycle(
                        state, directive, stage="next_action", disposition="followed",
                        proposed_action_fingerprint=proposed_fp,
                    )
                    if directive.source == "local-progress-stall":
                        state.progress.unverified_worktree_attempts_under_stall = 0
                    state.active_control = None
                    guard_disp, dec, out_tok = "control_followed", "allow", "allowed"
                pre_receipt = self._try_build_receipt_locked(
                    state,
                    stage="pre_tool",
                    tool_name=tool_name,
                    args=args,
                    tool_call_id=raw_call_id,
                    action_fp=proposed_fp,
                    guard_disposition=guard_disp,
                    decision=dec,
                    outcome=out_tok,
                    prereq_snap=prereq_snap,
                    active_control_source_override=pre_source,
                )
            if verdict is None and worktree_snapshot is not None and not state.finished:
                state.pending_worktree_snapshots[snap_key] = worktree_snapshot
                while len(state.pending_worktree_snapshots) > MAX_PENDING_WORKTREE_SNAPSHOTS:
                    oldest = next(iter(state.pending_worktree_snapshots))
                    state.pending_worktree_snapshots.pop(oldest, None)
        if control_log_payload is not None:
            self._log("control_enforced", control_log_payload)
        self._log_receipt(pre_receipt)
        return verdict

    @staticmethod
    def _reserve_progress_read(reserve, state: TurnState, tool: str, call_id: Any) -> str:
        if not callable(reserve) or not isinstance(call_id, str) or not call_id:
            return "unavailable"  # Older host: retain the progress veto.
        try:
            decision = reserve(session_id=state.session_id, assignment_id=state.assignment_id,
                               tool_call_id=call_id, tool_name=tool)
        except Exception:
            return "error"  # The composite treats uncaught nervous exceptions as advisory.
        return decision if type(decision) is str else "error"

    def _do_assessment(self, payload: dict[str, Any]) -> None:
        tid = str(payload.get("turn_id") or "")
        event = dict(payload.get("event") or {})
        try:
            with self._lock:
                state = self._turns.get(tid)
                if state is None or state.finished:
                    return
                state.provider_calls += 1
                self._metrics["provider_calls"] += 1
                origin = str(event.get("origin_tool") or event.get("tool_name") or event.get("type") or "unknown").strip().lower()
                origin = origin.replace(" ", "_")[:80] or "unknown"
                self._metrics[f"provider_calls_origin_{origin}"] += 1
            choices = [str(x) for x in (event.get("choices") or []) if str(x).strip()]
            hermes_decision = str(event.get("hermes_decision") or "")
            engine = self._engine_factory()
            if len(set(choices)) >= 2 and hermes_decision:
                result = engine.decide(
                    state=self._assessment_state(state, event),
                    instructions=(
                        "Choose the best bounded action for the stated objective from the supplied alternatives. "
                        "Judge the work state, evidence, risk, and reversibility. Do not invent another label."
                    ),
                    choices=choices,
                    criteria=event.get("criteria") if isinstance(event.get("criteria"), dict) else None,
                    contract="hermes/nerve-nervous-decision/v1",
                )
                jev_decision = result.value
                confidence = result.confidence
                probabilities = result.probabilities
                request_id = result.request_id
                latency_ms = result.latency_ms
                usage = dict(getattr(result, "usage", {}) or {})
            else:
                assessment = engine.assess(
                    state=self._assessment_state(state, event),
                    questions={
                        "intervention": {
                            "type": "noul",
                            "instructions": "Is a Jev intervention likely to improve the next meaningful Hermes action?",
                        },
                        "next_control": {
                            "type": "choice",
                            "instructions": "Select the best control response to the current state.",
                            "criteria": {label: None for label in CONTROL_CHOICES},
                        },
                    },
                    contract="hermes/nerve-nervous-control/v1",
                )
                answer = assessment["answers"].get("next_control") or {}
                jev_decision = str(answer.get("choice") or "CONTINUE")
                probabilities = {str(k): float(v) for k, v in (answer.get("probabilities") or {}).items()}
                confidence = float(answer.get("confidence", probabilities.get(jev_decision, 0.0)))
                request_id = str(assessment.get("request_id") or "")
                latency_ms = float(assessment.get("latency_ms") or 0.0)
                usage = dict(assessment.get("usage") or {})

            semantic_fp = decision_state_fingerprint(event)
            with self._lock:
                state = self._turns.get(tid)
                if state is None:
                    return
                state.last_remote_fingerprint = semantic_fp

            with self._lock:
                self._metrics[f"control_{jev_decision.lower()}"] += 1
                if str(event.get("type") or "").upper() in {"COMPLETION", "COMPLETION_CANDIDATE"}:
                    self._metrics["completion_assessments"] += 1
            disagreement = bool(hermes_decision and jev_decision != hermes_decision)
            intervention = (not hermes_decision and jev_decision not in {"CONTINUE", ""})
            if disagreement:
                self._metrics["disagreements"] += 1
            elif hermes_decision:
                self._metrics["agreements"] += 1
            should_challenge = (disagreement or intervention) and confidence >= self._config.challenge_confidence
            decision_id = f"jev-{uuid.uuid4().hex}"
            decision_row = {
                "record_type": "decision",
                "decision_id": decision_id,
                "turn_id": tid,
                "event_id": str(event.get("event_id") or ""),
                "state_version": str(event.get("state_version") or ""),
                "decision_version": str(event.get("decision_version") or ""),
                "objective_type": str(event.get("scope") or event.get("objective_type") or "work"),
                "decision_type": str(event.get("type") or ""),
                "hermes_decision": hermes_decision,
                "jev_decision": jev_decision,
                "agreement": (jev_decision == hermes_decision) if hermes_decision else None,
                "jev_confidence": confidence,
                "jev_probabilities": probabilities,
                "materiality": event.get("materiality"),
                "reversible": event.get("reversible"),
                "consequence": event.get("consequence"),
                "router_reasons": (payload.get("router") or {}).get("reasons", []),
                "router_score": (payload.get("router") or {}).get("score"),
                "latency_ms": latency_ms,
                "usage": usage,
                "request_id": request_id,
                "origin_tool": str(event.get("origin_tool") or event.get("tool_name") or ""),
                "origin_event_type": str(event.get("origin_event_type") or event.get("type") or ""),
                "origin_event_id": str(event.get("origin_event_id") or event.get("event_id") or ""),
                "origin_failure_fingerprint": str(event.get("origin_failure_fingerprint") or event.get("failure_fingerprint") or ""),
                "challenge_issued": should_challenge,
                "failure_fingerprint": str(event.get("failure_fingerprint") or ""),
                "action_fingerprint": str(event.get("action_fingerprint") or ""),
                "stale": False,
            }
            self._append_outcome(decision_row)

            if should_challenge:
                directive = ControlDirective(
                    decision_id=decision_id,
                    event_id=str(event.get("event_id") or ""),
                    control=jev_decision,
                    confidence=confidence,
                    source="jev-provider",
                    reason="confident-disagreement" if disagreement else "confident-control-intervention",
                    created_at=self._now(),
                    failure_fingerprint=str(event.get("failure_fingerprint") or ""),
                    action_fingerprint=str(event.get("action_fingerprint") or ""),
                    state_version=str(event.get("state_version") or ""),
                )
                challenge = Challenge(
                    challenge_id=uuid.uuid4().hex,
                    decision_id=decision_id,
                    turn_id=tid,
                    event_id=str(event.get("event_id") or ""),
                    state_version=str(event.get("state_version") or ""),
                    decision_version=str(event.get("decision_version") or ""),
                    hermes_decision=hermes_decision,
                    jev_decision=jev_decision,
                    confidence=confidence,
                    probabilities=probabilities,
                    reason=directive.reason,
                    created_at=self._now(),
                )
                with self._lock:
                    state = self._turns.get(tid)
                    if state:
                        state.pending_challenges.append(challenge)
                        state.challenge_count += 1
                        # Only controls that can govern an actual next tool action
                        # need an execution lease. Bounded abstract disagreements are
                        # still delivered through the normal challenge backchannel.
                        if directive.action_fingerprint and jev_decision in set(CONTROL_CHOICES):
                            self._activate_control(state, directive)
                        fail_fp = directive.failure_fingerprint
                        if fail_fp and fail_fp in state.failure_episodes:
                            episode = state.failure_episodes[fail_fp]
                            episode.last_control = jev_decision
                            episode.last_decision_id = decision_id
                    self._metrics["challenges_created"] += 1
                    if disagreement:
                        self._metrics["high_confidence_disagreements"] += 1
                    self._recent_challenges.append(challenge.as_dict())
                self._log("challenge", challenge.as_dict())
            else:
                self._metrics["agreements_or_silent"] += 1
                self._log("assessment_silent", {
                    "decision_id": decision_id,
                    "turn_id": tid,
                    "event_id": event.get("event_id"),
                    "hermes_decision": hermes_decision,
                    "jev_decision": jev_decision,
                    "confidence": confidence,
                    "request_id": request_id,
                    "latency_ms": latency_ms,
                })
        except Exception as exc:
            is_circuit_open = "circuit breaker is open" in str(exc).lower()
            with self._lock:
                state = self._turns.get(tid)
                if state:
                    state.provider_errors += 1
                self._metrics["provider_errors"] += 1
                if is_circuit_open:
                    self._metrics["reflex_circuit_open_suppressed"] += 1
            if is_circuit_open:
                self._log("reflex_circuit_open", {"turn_id": tid, "event_id": event.get("event_id"), "reason": str(exc)[:500]})
            else:
                self._log("assessment_error", {"turn_id": tid, "event_id": event.get("event_id"), "error": str(exc)[:500]})
        finally:
            batch_payload = None
            with self._lock:
                state = self._turns.get(tid)
                if state:
                    state.assessment_inflight = False
                    if state.pending_batch and not state.finished and state.provider_calls < self._config.max_provider_calls_per_turn:
                        items = list(state.pending_batch)
                        state.pending_batch.clear()

                        def _mx(key: str) -> float:
                            values = []
                            for item in items:
                                try:
                                    values.append(float(item.get(key) or 0.0))
                                except (TypeError, ValueError):
                                    pass
                            return max(values) if values else 0.0

                        batch_event = {
                            "event_id": uuid.uuid4().hex,
                            "turn_id": tid,
                            "session_id": state.session_id,
                            "type": "BATCH",
                            "goal": next((x.get("goal") for x in reversed(items) if x.get("goal")), ""),
                            "state_version": str(items[-1].get("state_version") or state.last_state_version),
                            "decision_version": uuid.uuid4().hex,
                            "materiality": _mx("materiality"),
                            "uncertainty": _mx("uncertainty"),
                            "novelty": _mx("novelty"),
                            "consequence": _mx("consequence"),
                            "risk": _mx("risk"),
                            "contradiction": any(bool(x.get("contradiction")) for x in items),
                            "state": {
                                "batched_event_count": len(items),
                                "event_types": [str(x.get("type") or "") for x in items],
                                "events": items[-12:],
                            },
                        }
                        state.assessment_inflight = True
                        state.events_forwarded += 1
                        self._metrics["batches_forwarded"] += 1
                        self._metrics["events_forwarded"] += 1
                        batch_payload = {"turn_id": tid, "event": batch_event, "router": {"reasons": ["adaptive-batch"], "score": 1.0}}
            if batch_payload is not None:
                self._tasks.put(("assess", batch_payload, contextvars.copy_context()))

    _PRIORITY_EVENT_KEYS = (
        "event_id",
        "turn_id",
        "session_id",
        "type",
        "tool_name",
        "origin_tool",
        "origin_event_type",
        "origin_event_id",
        "origin_failure_fingerprint",
        "status",
        "risk",
        "risk_reasons",
        "materiality",
        "uncertainty",
        "novelty",
        "consequence",
        "contradiction",
        "repeated_failure",
        "deterministic_failure",
        "deterministic_failure_reason",
        "failure_repeat_count",
        "failure_fingerprint",
        "action_fingerprint",
        "state_version",
        "decision_version",
        "hermes_decision",
        "choices",
        "goal",
        "strategy",
        "hypothesis",
        "state",
    )

    _MAX_SCALAR_INT = 9_007_199_254_740_991  # IEEE-754 / RFC 8259 MAX_SAFE_INTEGER (2^53 - 1)
    _MAX_COUNTER_INT = 999_999_999

    @classmethod
    def _bound_int(cls, value: Any, *, min_val: int = 0, max_val: int = _MAX_COUNTER_INT) -> int:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            if value < min_val:
                return min_val
            if value > max_val:
                return max_val
            return value
        try:
            parsed = int(value or 0)
        except Exception:
            return max(min_val, min(max_val, 0))
        if parsed < min_val:
            return min_val
        if parsed > max_val:
            return max_val
        return parsed

    @classmethod
    def _truncate_str(cls, value: Any, limit: int) -> str:
        if isinstance(value, int) and not isinstance(value, bool):
            if value < -cls._MAX_SCALAR_INT or value > cls._MAX_SCALAR_INT:
                sign = "-" if value < 0 else ""
                text = f"{sign}<int:{value.bit_length()}b>"
            else:
                text = str(value)
        else:
            try:
                text = str(value if value is not None else "")
            except Exception:
                text = f"<{type(value).__name__}:oversized>"
        if len(text) <= limit:
            return text
        if limit <= 14:
            return text[: max(0, limit)]
        return text[: limit - 14] + "...[truncated]"

    @classmethod
    def _bound_scalar(cls, value: Any, max_str: int) -> Any:
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, int):
            return cls._bound_int(value, min_val=-cls._MAX_SCALAR_INT, max_val=cls._MAX_SCALAR_INT)
        if isinstance(value, float):
            if not math.isfinite(value):
                return str(value)
            if abs(value) <= 1e15:
                return round(value, 6)
            return cls._truncate_str(f"{value:.6e}", min(max_str, 32))
        return cls._truncate_str(value, max_str)

    @classmethod
    def _truncate_nested(cls, value: Any, *, max_str: int = 300, max_items: int = 12, depth: int = 3) -> Any:
        if value is None or isinstance(value, (bool, int, float)):
            return cls._bound_scalar(value, max_str)
        if isinstance(value, str):
            return cls._truncate_str(value, max_str)
        if depth <= 0:
            return cls._truncate_str(value, max_str)
        if isinstance(value, dict):
            out: dict[str, Any] = {}
            for idx, (k, v) in enumerate(value.items()):
                if idx >= max_items:
                    out["_truncated_keys"] = cls._bound_int(len(value) - max_items, min_val=0)
                    break
                key = cls._truncate_str(k, 80)
                out[key] = cls._truncate_nested(v, max_str=max_str, max_items=max_items, depth=depth - 1)
            return out
        if isinstance(value, (list, tuple)):
            items = list(value)
            sliced = items[-max_items:] if len(items) > max_items else items
            return [cls._truncate_nested(x, max_str=max_str, max_items=max_items, depth=depth - 1) for x in sliced]
        return cls._truncate_str(value, max_str)

    @classmethod
    def _has_unbounded_scalar(cls, value: Any, *, depth: int = 6) -> bool:
        if value is None or isinstance(value, bool):
            return False
        if isinstance(value, int):
            return value < -cls._MAX_SCALAR_INT or value > cls._MAX_SCALAR_INT
        if isinstance(value, float):
            return not math.isfinite(value) or abs(value) > 1e15
        if isinstance(value, str):
            return False
        if depth <= 0:
            return True
        if isinstance(value, dict):
            if len(value) > 28:
                return True
            return any(
                cls._has_unbounded_scalar(k, depth=depth - 1) or cls._has_unbounded_scalar(v, depth=depth - 1)
                for k, v in value.items()
            )
        if isinstance(value, (list, tuple)):
            if len(value) > 12:
                return True
            return any(cls._has_unbounded_scalar(x, depth=depth - 1) for x in value)
        return False

    @classmethod
    def _safe_json_len(cls, payload: Any) -> int:
        if cls._has_unbounded_scalar(payload):
            return MAX_ASSESSMENT_STATE_CHARS + 1
        try:
            raw_ascii = json.dumps(
                payload, separators=(",", ":"), allow_nan=False, default=lambda o: cls._truncate_str(o, 120)
            )
            raw_utf8 = json.dumps(
                payload,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
                default=lambda o: cls._truncate_str(o, 120),
            )
            return max(len(raw_ascii), len(raw_utf8))
        except Exception:
            return MAX_ASSESSMENT_STATE_CHARS + 1

    def _bound_assessment_state(self, candidate: dict[str, Any], max_chars: int = MAX_ASSESSMENT_STATE_CHARS) -> dict[str, Any]:
        if self._safe_json_len(candidate) <= max_chars:
            return candidate

        turn_val = candidate.get("turn")
        raw_turn: dict[str, Any] = dict(turn_val) if isinstance(turn_val, dict) else {}
        bounded_turn = {
            "turn_id": self._truncate_str(raw_turn.get("turn_id", ""), 128),
            "admission": self._truncate_str(raw_turn.get("admission", ""), 32),
            "events_seen": self._bound_int(raw_turn.get("events_seen"), min_val=0, max_val=self._MAX_COUNTER_INT),
            "provider_calls": self._bound_int(raw_turn.get("provider_calls"), min_val=0, max_val=self._MAX_COUNTER_INT),
        }

        raw_ep = candidate.get("failure_episode")
        bounded_episode = None
        if isinstance(raw_ep, dict):
            bounded_episode = {
                "fingerprint": self._truncate_str(raw_ep.get("fingerprint", ""), 128),
                "count": self._bound_int(raw_ep.get("count"), min_val=0, max_val=self._MAX_COUNTER_INT),
                "provider_evaluations": self._bound_int(
                    raw_ep.get("provider_evaluations"), min_val=0, max_val=self._MAX_COUNTER_INT
                ),
                "blocked_attempts": self._bound_int(
                    raw_ep.get("blocked_attempts"), min_val=0, max_val=self._MAX_COUNTER_INT
                ),
                "last_control": self._truncate_str(raw_ep.get("last_control", ""), 64),
            }

        types_val = candidate.get("recent_event_types")
        raw_types: list[Any] = list(types_val) if isinstance(types_val, (list, tuple)) else []
        bounded_recent_types = [self._truncate_str(x, 64) for x in raw_types[-12:]]

        ev_val = candidate.get("event")
        orig_event: dict[str, Any] = dict(ev_val) if isinstance(ev_val, dict) else {}
        ordered_keys = [k for k in self._PRIORITY_EVENT_KEYS if k in orig_event] + [
            k for k in orig_event if k not in self._PRIORITY_EVENT_KEYS
        ]

        # Pass 1: Recursive field bounding across all top-level and nested event fields
        pass1_event: dict[str, Any] = {}
        for idx, k in enumerate(ordered_keys):
            if idx >= 28:
                pass1_event["_truncated_keys"] = self._bound_int(len(ordered_keys) - 28, min_val=0)
                break
            key = self._truncate_str(k, 80)
            val = orig_event[k]
            if k == "state" and isinstance(val, dict):
                st = dict(val)
                if "result_preview" in st:
                    st["result_preview"] = self._truncate_str(st["result_preview"], 414)
                if "events" in st and isinstance(st["events"], list) and len(st["events"]) > 3:
                    st["events"] = [
                        self._truncate_nested(x, max_str=200, max_items=8, depth=2) for x in st["events"][-3:]
                    ]
                    st["batched_event_count_truncated"] = True
                if "args" in st and isinstance(st["args"], dict):
                    st["args"] = self._truncate_nested(st["args"], max_str=300, max_items=12, depth=3)
                for sk in list(st.keys()):
                    if sk not in {"result_preview", "events", "batched_event_count_truncated", "args"}:
                        st[sk] = self._truncate_nested(st[sk], max_str=300, max_items=12, depth=2)
                pass1_event[key] = st
            else:
                pass1_event[key] = self._truncate_nested(val, max_str=300, max_items=12, depth=3)

        out: dict[str, Any] = {
            "turn": bounded_turn,
            "event": pass1_event,
            "failure_episode": bounded_episode,
            "recent_event_types": bounded_recent_types,
        }
        if self._safe_json_len(out) <= max_chars:
            return out

        # Pass 2: Priority event keys only with compact strings and state summary
        bounded_state_for_preview = self._truncate_nested(orig_event.get("state"), max_str=200, max_items=8, depth=2)
        raw_state_preview = json.dumps(
            bounded_state_for_preview, separators=(",", ":"), default=lambda o: self._truncate_str(o, 80)
        )
        pass2_event: dict[str, Any] = {}
        for k in self._PRIORITY_EVENT_KEYS:
            if k not in orig_event or k == "state":
                continue
            pass2_event[k] = self._truncate_nested(orig_event[k], max_str=120, max_items=6, depth=2)
        pass2_event["state"] = {
            "truncated_by_bound": True,
            "preview": self._truncate_str(raw_state_preview, 600),
        }
        out["event"] = pass2_event
        if self._safe_json_len(out) <= max_chars:
            return out

        # Pass 3: Hard structural envelope guaranteed <= max_chars
        minimal_keys = (
            "event_id",
            "turn_id",
            "session_id",
            "type",
            "tool_name",
            "status",
            "failure_fingerprint",
            "action_fingerprint",
        )
        pass3_event: dict[str, Any] = {
            k: self._truncate_str(orig_event[k], 64) for k in minimal_keys if k in orig_event
        }
        pass3_event["state"] = {"truncated_by_bound": True, "preview": ""}
        out = {
            "turn": bounded_turn,
            "event": pass3_event,
            "failure_episode": bounded_episode,
            "recent_event_types": [self._truncate_str(x, 32) for x in bounded_recent_types[-6:]],
        }
        base_len = self._safe_json_len(out)
        budget = max(0, (max_chars - base_len) // 2)
        if budget > 20:
            pass3_event["state"]["preview"] = self._truncate_str(raw_state_preview, budget)
            if self._safe_json_len(out) > max_chars:
                pass3_event["state"]["preview"] = ""
        if self._safe_json_len(out) > max_chars:
            out["recent_event_types"] = [self._truncate_str(x, 16) for x in bounded_recent_types[-3:]]
            out["event"] = {
                "event_id": self._truncate_str(orig_event.get("event_id", ""), 32),
                "type": self._truncate_str(orig_event.get("type", ""), 32),
                "state": {"truncated_by_bound": True},
            }
        if self._safe_json_len(out) > max_chars:
            out["failure_episode"] = None
            out["recent_event_types"] = []
            out["turn"] = {
                "turn_id": self._truncate_str(bounded_turn.get("turn_id", ""), 16),
                "admission": self._truncate_str(bounded_turn.get("admission", ""), 8),
                "events_seen": self._bound_int(bounded_turn.get("events_seen"), min_val=0, max_val=999_999),
                "provider_calls": self._bound_int(bounded_turn.get("provider_calls"), min_val=0, max_val=999_999),
            }
            out["event"] = {
                "event_id": self._truncate_str(orig_event.get("event_id", ""), 16),
                "type": self._truncate_str(orig_event.get("type", ""), 16),
                "state": {"truncated_by_bound": True},
            }
        return out

    def _assessment_state(self, state: TurnState, event: dict[str, Any]) -> dict[str, Any]:
        failure_episode = None
        fail_fp = str(event.get("failure_fingerprint") or "")
        if fail_fp:
            episode = state.failure_episodes.get(fail_fp)
            if episode:
                failure_episode = {
                    "fingerprint": self._truncate_str(episode.fingerprint, 128),
                    "count": self._bound_int(episode.count, min_val=0, max_val=self._MAX_COUNTER_INT),
                    "provider_evaluations": self._bound_int(
                        episode.provider_evaluations, min_val=0, max_val=self._MAX_COUNTER_INT
                    ),
                    "blocked_attempts": self._bound_int(
                        episode.blocked_attempts, min_val=0, max_val=self._MAX_COUNTER_INT
                    ),
                    "last_control": self._truncate_str(episode.last_control, 64),
                }
        candidate = {
            "turn": {
                "turn_id": self._truncate_str(state.turn_id, 128),
                "admission": self._truncate_str(state.admission, 32),
                "events_seen": self._bound_int(state.events_seen, min_val=0, max_val=self._MAX_COUNTER_INT),
                "provider_calls": self._bound_int(state.provider_calls, min_val=0, max_val=self._MAX_COUNTER_INT),
            },
            "event": event,
            "failure_episode": failure_episode,
            "recent_event_types": [self._truncate_str(x.get("type") or "", 64) for x in list(state.recent_events)[-12:]],
        }
        return self._bound_assessment_state(candidate)

    def pop_challenge(self, *, turn_id: str = "", session_id: str = "") -> dict[str, Any] | None:
        state = self._resolve_turn(turn_id=turn_id, session_id=session_id)
        if state is None:
            return None
        with self._lock:
            while state.pending_challenges:
                challenge: Challenge = state.pending_challenges.popleft()
                if challenge.state_version and state.last_state_version and challenge.state_version != state.last_state_version:
                    # A failure-control lease may remain semantically current even
                    # when the monotonic state version advanced. Execution
                    # enforcement uses action/failure fingerprints; prose challenge
                    # delivery remains conservative and stale-by-version.
                    challenge.stale = True
                    self._metrics["challenges_stale"] += 1
                    self._log("challenge_stale", challenge.as_dict())
                    continue
                self._metrics["challenges_delivered"] += 1
                return challenge.as_dict()
        return None

    def inject_challenge(self, result: str, *, turn_id: str = "", session_id: str = "") -> str | None:
        if not self._config.enabled:
            return None
        challenge = self.pop_challenge(turn_id=turn_id, session_id=session_id)
        if challenge is None or self._config.mode == "shadow":
            return None
        state = self._resolve_turn(turn_id=turn_id, session_id=session_id)
        if state is not None:
            with self._lock:
                directive = state.active_control
                if directive and directive.decision_id == challenge.get("decision_id") and not directive.delivered:
                    directive.delivered = True
                    self._metrics["controls_delivered"] += 1
                    self._record_control_lifecycle(state, directive, stage="delivered", disposition="model-context")
        reason = str(challenge.get("reason") or "")
        if reason.startswith("local-deterministic-failure:"):
            instruction = (
                "The last tool action failed deterministically. Do not repeat the same tool with the same arguments. "
                "Choose a materially different allowed recovery or diagnostic step; if no viable alternative exists, escalate."
            )
        elif reason.startswith("local-progress-stall:"):
            instruction = (
                "This turn explicitly requires implementation but has spent many actions without task-relative progress. "
                "Stop broad inspection. Mutation tools remain available; make the smallest evidence-backed change to the "
                "requested artifact. Scratch/repro-only edits do not count as progress."
            )
        else:
            instruction = (
                "Reconsider the next action using this independent bounded judgment. Do not blindly undo completed "
                "irreversible work; if the referenced state is no longer current, treat this as advisory evidence."
            )
        payload = {
            "type": "JEV_DECISION_CHALLENGE",
            "instruction": instruction,
            **challenge,
        }
        return str(result) + "\n\n<JEV_NERVOUS_SYSTEM>\n" + json.dumps(payload, sort_keys=True) + "\n</JEV_NERVOUS_SYSTEM>"

    def defer_completion_to_work_supervision(
        self,
        *,
        turn_id: str = "",
        session_id: str = "",
        task_id: str = "",
        turn_provenance: Any = None,
    ) -> bool:
        """Record explicit completion-gate deferral when work_supervision holds authority."""
        if not self._config.enabled:
            return False
        eff_session_id = self._maybe_rebind_from_provenance(
            turn_provenance,
            session_id=str(session_id or ""),
            turn_id=str(turn_id or ""),
        )
        state = self._resolve_turn(turn_id=str(turn_id or ""), session_id=eff_session_id)
        defer_receipt: dict[str, Any] | None = None
        if state is None:
            with self._lock:
                self._metrics["completion_deferred_to_work_supervision"] += 1
            self._log(
                "completion_deferred_to_work_supervision",
                {
                    "turn_id": str(turn_id or ""),
                    "session_id": eff_session_id,
                    "task_id": str(task_id or ""),
                },
            )
            return True
        prereq_snap = self._snapshot_prerequisite_capacity(state)
        with self._lock:
            self._metrics["completion_deferred_to_work_supervision"] += 1
            defer_receipt = self._try_build_receipt_locked(
                state,
                stage="completion_gate",
                tool_call_id="completion-gate",
                guard_disposition="deferred_to_work_supervision",
                decision="allow",
                outcome="deferred_to_work_supervision",
                prereq_snap=prereq_snap,
            )
            resolved_tid = state.turn_id
            resolved_sid = state.session_id
        self._log(
            "completion_deferred_to_work_supervision",
            {
                "turn_id": resolved_tid,
                "session_id": resolved_sid,
                "task_id": str(task_id or ""),
            },
        )
        self._log_receipt(defer_receipt)
        return True

    def completion_gate(self, **kwargs: Any) -> dict[str, str] | None:
        if not self._config.enabled:
            return None
        comp_turn_id = str(kwargs.get("turn_id") or "")
        comp_tp = kwargs.get("turn_provenance")
        comp_session_id = self._maybe_rebind_from_provenance(
            comp_tp, session_id=str(kwargs.get("session_id") or ""), turn_id=comp_turn_id,
        )
        state = self._resolve_turn(turn_id=comp_turn_id, session_id=comp_session_id)
        if state is None or state.admission == "OFF":
            return None
        if comp_tp is not None:
            comp_policy = self._provenance_adapter.normalize(
                user_message="",
                turn_provenance=comp_tp,
                session_id=comp_session_id or state.session_id,
                turn_id=state.turn_id,
            )
            with self._lock:
                if comp_policy.trusted and comp_policy.turn_id == state.turn_id:
                    state.turn_provenance_trust = comp_policy.trust
                    state.release_receipt_verified = comp_policy.release_receipt_verified
                else:
                    state.release_receipt_verified = False
        if "no_edit_assignment_id" in kwargs and (
            not self._config.enabled or state.finished or not state.change_required or
            (state.task_intent_disposition != "trusted" and state.turn_provenance_trust != "trusted_host") or
            not state.assignment_id or
            state.assignment_id != kwargs["no_edit_assignment_id"]
        ):
            return None
        changed_paths_present = "changed_paths" in kwargs
        changed_paths = list(kwargs.get("changed_paths") or [])
        with self._lock:
            verified_wt_paths = sorted(state.progress.verified_worktree_paths)
            req_paths = state.requested_paths
            req_outputs = state.required_outputs
            scope_for_comp = state.target_scope
            report_only_comp = state.report_only_review
            receipt_verified = state.turn_provenance_trust == "trusted_host" and state.release_receipt_verified
        effective_changed_paths = list(dict.fromkeys([*changed_paths, *verified_wt_paths]))
        effective_present = changed_paths_present or bool(verified_wt_paths)
        trusted_output = state.task_intent_disposition == "trusted" and state.change_required
        coding_change = trusted_output or (state.change_required and (bool(kwargs.get("coding")) or effective_present))
        if effective_present:
            if (scope_for_comp.authorized_roots or report_only_comp) and effective_changed_paths:
                comp_eval = self._scope_resolver.evaluate_all if report_only_comp else self._scope_resolver.evaluate
                if report_only_comp:
                    relevant_persisted = comp_eval(effective_changed_paths, scope_for_comp).relevant
                else:
                    relevant_persisted = (
                        bool(changed_paths and comp_eval(changed_paths, scope_for_comp).relevant)
                        or bool(
                            verified_wt_paths
                            and comp_eval(verified_wt_paths, scope_for_comp, allow_hermes_home=True).relevant
                        )
                    )
            else:
                relevant_persisted = changed_paths_relevant(effective_changed_paths, req_paths)
        else:
            relevant_persisted = None
        persisted_output_matches = {
            target: changed_paths_relevant(effective_changed_paths, (target,))
            for target in req_outputs
        }
        prereq_snap = self._snapshot_prerequisite_capacity(state)
        cap_suppressed = False
        with self._lock:
            if receipt_verified:
                no_relevant_attempt = False
                no_relevant_persisted = False
                missing_verification = False
            else:
                no_relevant_attempt = coding_change and state.progress.relevant_mutation_attempts == 0
                no_relevant_persisted = coding_change and relevant_persisted is False
                if trusted_output:
                    no_relevant_persisted = not state.progress.successful_relevant_mutations or relevant_persisted is not True
                    if state.required_outputs:
                        no_relevant_persisted = not all(
                            target in state.progress.produced_outputs and persisted_output_matches.get(target, False)
                            for target in state.required_outputs
                        )
                missing_verification = (
                    coding_change and state.verification_required and state.progress.verified_test_passes == 0
                )
            if no_relevant_attempt or no_relevant_persisted or missing_verification:
                shadow_mode = self._config.mode == "shadow"
                if (
                    not shadow_mode
                    and state.task_intent_disposition != "trusted"
                    and state.progress.completion_nudges >= MAX_UNSUPERVISED_COMPLETION_NUDGES
                ):
                    cap_suppressed = True
                    self._metrics["progress_completion_nudge_cap_reached"] += 1
                    comp_receipt = self._try_build_receipt_locked(
                        state,
                        stage="completion_gate",
                        tool_call_id="completion-gate",
                        guard_disposition="completion_nudge_cap_reached",
                        decision="allow",
                        outcome="allowed",
                        prereq_snap=prereq_snap,
                        outputs_satisfied_override=not (no_relevant_attempt or no_relevant_persisted),
                    )
                else:
                    if not shadow_mode and state.task_intent_disposition != "trusted":
                        state.progress.completion_nudges += 1
                    self._metrics["progress_false_completion_prevented"] += 1
                    outcome_tok = (
                        "no_relevant_mutation"
                        if no_relevant_attempt
                        else ("no_relevant_persisted" if no_relevant_persisted else "missing_verification")
                    )
                    if shadow_mode:
                        self._metrics["progress_completion_block_shadowed"] += 1
                    comp_receipt = self._try_build_receipt_locked(
                        state,
                        stage="completion_gate",
                        tool_call_id="completion-gate",
                        guard_disposition="completion_shadow_blocked" if shadow_mode else "completion_blocked",
                        decision="observe" if shadow_mode else "continue",
                        outcome=outcome_tok,
                        prereq_snap=prereq_snap,
                        outputs_satisfied_override=not (no_relevant_attempt or no_relevant_persisted),
                    )
        if no_relevant_attempt or no_relevant_persisted or missing_verification:
            if cap_suppressed:
                self._log("progress_completion_nudge_cap_reached", {
                    "turn_id": state.turn_id,
                    "session_id": state.session_id,
                    "completion_nudges": state.progress.completion_nudges,
                })
                self._log_receipt(comp_receipt)
                return None
            if no_relevant_attempt:
                reason = "no task-relevant mutation was attempted"
            elif no_relevant_persisted:
                reason = "verification reports no task-relevant changed path"
            else:
                reason = "the requested verification/test has not passed"
            self._log("progress_completion_blocked", {
                "turn_id": state.turn_id,
                "session_id": state.session_id,
                "tool_actions": state.progress.tool_actions,
                "mutation_attempts": state.progress.mutation_attempts,
                "relevant_mutation_attempts": state.progress.relevant_mutation_attempts,
                "verified_test_passes": state.progress.verified_test_passes,
                "requested_paths": list(state.requested_paths),
                "changed_paths": changed_paths,
                "reason": reason,
                "shadow": self._config.mode == "shadow",
            })
            self._log_receipt(comp_receipt)
            if self._config.mode == "shadow":
                return None
            return {
                "action": "continue",
                "message": (
                    f"Nerve completion integrity check: {reason}. Do not claim completion; "
                    "make and verify the required task-relative change."
                ),
            }
        event = {
            "type": "COMPLETION_CANDIDATE",
            "turn_id": state.turn_id,
            "session_id": state.session_id,
            "completion_candidate": True,
            "materiality": 1.0,
            "consequence": 0.85,
            "novelty": 0.8,
            "goal": "Finish the current Hermes turn only if its objective and verification obligations are actually satisfied.",
            "hermes_decision": "DONE",
            "choices": ["DONE", "NEEDS_VERIFICATION", "REPLAN", "ESCALATE"],
            "state": {
                "final_response_preview": str(kwargs.get("final_response") or "")[: self._config.event_preview_chars],
                "changed_paths": list(kwargs.get("changed_paths") or []),
                "coding": bool(kwargs.get("coding")),
                "attempt": kwargs.get("attempt"),
            },
        }
        self.emit_event(event)
        challenge_reply: dict[str, str] | None = None
        if self._config.mode == "precommit":
            challenge = self.pop_challenge(turn_id=state.turn_id)
            if challenge and challenge.get("jev_decision") not in {"DONE", "CONTINUE"}:
                challenge_reply = {
                    "action": "continue",
                    "message": f"Jev completion challenge: {challenge.get('jev_decision')} ({challenge.get('confidence'):.3f}). Re-verify before finishing.",
                }
        with self._lock:
            done_receipt = self._try_build_receipt_locked(
                state,
                stage="completion_gate",
                tool_call_id="completion-gate",
                guard_disposition="completion_challenged" if challenge_reply is not None else "completion_allowed",
                decision="continue" if challenge_reply is not None else "allow",
                outcome="challenged" if challenge_reply is not None else "verified",
                prereq_snap=prereq_snap,
                outputs_satisfied_override=True,
            )
        self._log_receipt(done_receipt)
        return challenge_reply

    def finish_turn(self, *, turn_id: str = "", session_id: str = "", assistant_response: str = "") -> None:
        self._finish_turn(turn_id=turn_id, session_id=session_id, assistant_response=assistant_response, outcome="COMPLETED")

    def _finish_turn(self, *, turn_id: str, session_id: str, assistant_response: str, outcome: str) -> None:
        state = self._resolve_turn(turn_id=turn_id, session_id=session_id)
        if state is None:
            return
        seal: dict[str, Any] | None = None
        with self._lock:
            if state.finished:
                return
            if state.active_control is not None:
                self._metrics["controls_expired"] += 1
                self._record_control_lifecycle(state, state.active_control, stage="expired", disposition="turn-ended")
                state.active_control = None
            state.pending_worktree_snapshots.clear()
            state.pending_digests.clear()
            state.finished = True
            completion = {
                "turn_id": state.turn_id,
                "session_id": state.session_id,
                "admission": state.admission,
                "outcome": outcome,
                "events_seen": state.events_seen,
                "events_forwarded": state.events_forwarded,
                "events_suppressed": state.events_suppressed,
                "provider_calls": state.provider_calls,
                "provider_errors": state.provider_errors,
                "challenges": state.challenge_count,
                "failure_episodes": len(state.failure_episodes),
                "response_sha256": canonical_hash(assistant_response),
            }
            self._metrics["turns_finished"] += 1
            self._metrics["turns_evicted"] += 1
            self._metrics[f"turn_outcome_{outcome.lower()}"] += 1
            if state.session_id:
                self._last_turn_outcome[state.session_id] = outcome
                if state.task_intent_disposition != "trusted":
                    seal = {
                        "session_id": state.session_id,
                        "turn_id": state.turn_id,
                        "goal_hash": state.goal_hash,
                        "requested_paths": state.requested_paths,
                        "relevant_mutation_attempts": state.progress.relevant_mutation_attempts,
                        "verified_test_passes": state.progress.verified_test_passes,
                        "outcome": outcome,
                    }
            self._turns.pop(state.turn_id, None)
            if state.session_id and self._session_turn.get(state.session_id) == state.turn_id:
                self._session_turn.pop(state.session_id, None)
        if seal is not None:
            self._seal_turn_progress(seal)
        self._log("turn_complete", completion)

    def status(self, *, turn_id: str = "", session_id: str = "") -> dict[str, Any]:
        state = self._resolve_turn(turn_id=turn_id, session_id=session_id)
        if state is None:
            with self._lock:
                outcome = self._last_turn_outcome.get(str(session_id or ""), "")
            # Keep the historical `{"active": False}` shape when nothing is known.
            return {"active": False, "last_turn_outcome": outcome} if outcome else {"active": False}
        with self._lock:
            return {
                "active": not state.finished,
                "turn_id": state.turn_id,
                "session_id": state.session_id,
                "admission": state.admission,
                "admission_confidence": state.admission_confidence,
                "events_seen": state.events_seen,
                "events_forwarded": state.events_forwarded,
                "events_suppressed": state.events_suppressed,
                "provider_calls": state.provider_calls,
                "provider_errors": state.provider_errors,
                "watch_promotions": state.watch_promotions,
                "change_required": state.change_required,
                "task_intent_disposition": state.task_intent_disposition,
                "turn_provenance_trust": state.turn_provenance_trust,
                "turn_provenance_disposition": state.turn_provenance_disposition,
                "turn_posture": state.turn_posture,
                "execution_posture": state.execution_posture,
                "release_receipt_verified": state.release_receipt_verified,
                "target_scope_mode": state.target_scope.mode,
                "guard_phase": state.guard_phase,
                "report_only_review": state.report_only_review,
                "verification_required": state.verification_required,
                "requested_paths": list(state.requested_paths),
                "tool_actions": state.progress.tool_actions,
                "mutation_attempts": state.progress.mutation_attempts,
                "relevant_mutation_attempts": state.progress.relevant_mutation_attempts,
                "verified_test_passes": state.progress.verified_test_passes,
                "progress_challenge_issued": state.progress_challenge_issued,
                "stall_override_attempts": state.progress.stall_override_attempts,
                "completion_nudges": state.progress.completion_nudges,
                "unverified_dynamic_attempts": state.progress.unverified_dynamic_attempts,
                "inherited_from_ledger": state.inherited_from_ledger,
                "last_turn_outcome": self._last_turn_outcome.get(state.session_id, ""),
                "pending_challenges": len(state.pending_challenges),
                "pending_batch_events": len(state.pending_batch),
                "failure_episodes": len(state.failure_episodes),
                "active_control": state.active_control.as_dict() if state.active_control else None,
                "mode": self._config.mode,
            }

    def drain(self, timeout: float = 5.0) -> bool:
        """Wait for already-queued background work and non-blocking I/O; intended for tests and diagnostics."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() < deadline:
            if self._tasks.unfinished_tasks == 0:
                with self._lock:
                    inflight = any(state.assessment_inflight for state in self._turns.values())
                if not inflight:
                    remaining = max(0.0, deadline - time.monotonic())
                    if not self.flush_io(timeout=remaining):
                        return False
                    if self._tasks.unfinished_tasks == 0:
                        with self._lock:
                            if not any(state.assessment_inflight for state in self._turns.values()):
                                with self._io_cond:
                                    if self._io_pending == 0:
                                        return True
            time.sleep(0.01)
        return False

    def quality_metrics(self) -> dict[str, Any]:
        if not self._defer_io_active():
            self.flush_io(timeout=0.05)
        with self._lock:
            m = dict(self._metrics)
            turns = int(m.get("turns_started", 0))
            events = int(m.get("events_seen", 0))
            calls = int(m.get("provider_calls", 0))
            meaningful = int(m.get("meaningful_decisions", 0))
            suppressed = int(m.get("events_suppressed", 0))
            # repeated_failure_provider_calls_avoided is a labeled subset of
            # events_suppressed; do not double-count it in the aggregate.
            avoided = suppressed + int(m.get("events_batched", 0))
        outcome = self._outcomes.report()
        om = outcome.get("metrics", {})
        useful = int(om.get("useful_disagreements", 0))
        useless = int(om.get("useless_disagreements", 0))
        accepted = int(om.get("controls_followed", 0))
        overridden = int(om.get("controls_overridden", 0))
        success = int(om.get("successful_outcomes", 0))
        outcomes = int(om.get("outcomes", 0))
        challenge_precision = useful / (useful + useless) if (useful + useless) else None
        final_success_rate = success / outcomes if outcomes else None
        return {
            "scope": "current-process + profile outcome ledger (fields labeled below)",
            "total_turns": turns,
            "off_turns": int(m.get("admission_off", 0)),
            "watch_turns": int(m.get("admission_watch", 0)),
            "on_turns": int(m.get("admission_on", 0)),
            "watch_to_on_promotions": int(m.get("watch_promotions", 0)),
            "total_raw_events": events,
            "events_consumed_locally": max(0, events - int(m.get("events_forwarded", 0))),
            "events_suppressed": suppressed,
            "events_batched": int(m.get("events_batched", 0)),
            "events_forwarded_to_jev": int(m.get("events_forwarded", 0)),
            "jev_internal_events_seen": int(m.get("nerve_internal_seen", 0)),
            "nerve_internal_events_suppressed": int(m.get("nerve_internal_suppressed", 0)),
            "provider_calls_by_origin": {
                key.removeprefix("provider_calls_origin_"): value
                for key, value in sorted(m.items()) if key.startswith("provider_calls_origin_")
            },
            "provider_call_avoidance_count": avoided,
            "repeated_failure_provider_calls_avoided": int(m.get("repeated_failure_provider_calls_avoided", 0)),
            "failure_episodes": int(m.get("failure_episodes", 0)),
            "repeated_failures_seen": int(m.get("repeated_failures_seen", 0)),
            "local_loop_breakers": int(m.get("local_loop_breakers", 0)),
            "deterministic_failure_replans": int(m.get("deterministic_failure_replans", 0)),
            "environment_thrash_replans": int(m.get("environment_thrash_replans", 0)),
            "environment_thrash_prevented_calls": int(m.get("environment_thrash_prevented_calls", 0)),
            "progress_stall_replans": int(m.get("progress_stall_replans", 0)),
            "progress_stall_prevented_calls": int(m.get("progress_stall_prevented_calls", 0)),
            "progress_irrelevant_mutations": int(m.get("progress_irrelevant_mutations", 0)),
            "progress_false_completion_prevented": int(m.get("progress_false_completion_prevented", 0)),
            "jev_calls_per_turn": round(calls / turns, 4) if turns else 0.0,
            "jev_calls_per_100_events": round(100.0 * calls / events, 4) if events else 0.0,
            "jev_calls_per_meaningful_decision": round(calls / meaningful, 4) if meaningful else 0.0,
            "meaningful_decisions": meaningful,
            "jev_decisions_followed": accepted,
            "jev_decisions_overridden": overridden,
            "controls_activated": int(m.get("controls_activated", 0)),
            "controls_delivered": int(m.get("controls_delivered", 0)),
            "controls_followed": int(m.get("controls_followed", 0)),
            "controls_enforced": int(m.get("controls_enforced", 0)),
            "control_override_attempts": int(m.get("control_override_attempts", 0)),
            "controls_expired": int(m.get("controls_expired", 0)),
            "agreements": int(m.get("agreements", 0)),
            "disagreements": int(m.get("disagreements", 0)),
            "high_confidence_disagreements": int(m.get("high_confidence_disagreements", 0)),
            "challenges_issued": int(m.get("challenges_created", 0)),
            "challenges_accepted": int(om.get("challenges_accepted", 0)),
            "challenges_rejected": int(om.get("challenges_rejected", 0)),
            "stale_challenges": int(m.get("challenges_stale", 0)),
            "useful_disagreements": useful,
            "useless_disagreements": useless,
            "false_positive_challenges": int(om.get("false_positive_challenges", 0)),
            "false_negative_supervision_events": int(om.get("false_negative_supervision", 0)),
            "retry_count": int(m.get("control_retry", 0)),
            "replan_count": int(m.get("control_replan", 0)),
            "escalate_count": int(m.get("control_escalate", 0)),
            "gather_evidence_count": int(m.get("control_gather_evidence", 0)),
            "completion_assessments": int(m.get("completion_assessments", 0)),
            "false_pass": int(om.get("false_pass", 0)),
            "false_replan": int(om.get("false_replan", 0)),
            "premature_done_catches": int(om.get("premature_done_caught", 0)),
            "decision_lease_reuse": int(m.get("decision_lease_reuse", 0)),
            "decision_lease_invalidations": int(m.get("decision_lease_invalidations", 0)),
            "decision_lease_invalidation_reasons": {
                key.removeprefix("decision_lease_invalidation_"): value
                for key, value in sorted(m.items()) if key.startswith("decision_lease_invalidation_")
            },
            "average_jev_latency_ms": outcome.get("average_latency_ms", 0.0),
            "p50_jev_latency_ms": outcome.get("p50_latency_ms", 0.0),
            "p95_jev_latency_ms": outcome.get("p95_latency_ms", 0.0),
            "jev_tokens": outcome.get("jev_tokens", 0),
            # provider_cost / provider_reported_cost are None when the provider
            # returned no cost for the underlying decisions (the typesafe
            # transport ships no cost field); None reads as "cost unreported",
            # a bare 0.0 would read as "Jev is free". Pair with
            # jev_provider_cost_missing_decisions for the exact split.
            "jev_provider_cost": outcome.get("provider_cost"),
            "jev_provider_reported_cost": outcome.get("provider_reported_cost"),
            "jev_provider_cost_missing_decisions": outcome.get("provider_cost_missing_decisions", 0),
            "estimated_avoided_jev_calls": avoided,
            "estimated_avoided_provider_cost": None,
            "avoided_synchronous_wait_ms": round(float(outcome.get("average_latency_ms", 0.0)) * calls, 3),
            "final_task_success_rate": final_success_rate,
            "decision_correction_success": int(om.get("decision_correction_success", 0)),
            "decision_correction_denominator": int(outcome.get("decision_correction_denominator", 0)),
            "decision_correction_success_rate": outcome.get("decision_correction_success_rate"),
            "router_precision": challenge_precision,
            "router_recall": None,
            "challenge_precision": challenge_precision,
            "confidence_calibration": outcome.get("confidence_calibration", {}),
        }

    def report(self, *, recent_limit: int = 5, include_recent: bool = False, include_outcomes: bool = False) -> dict[str, Any]:
        limit = max(0, min(20, int(recent_limit or 0)))
        with self._lock:
            admissions = {key.removeprefix("admission_"): value for key, value in self._metrics.items() if key.startswith("admission_")}
            active = sum(1 for state in self._turns.values() if not state.finished)
            payload: dict[str, Any] = {
                "scope": {
                    "runtime_metrics": "current-process",
                    "outcome_metrics": "profile-ledger",
                    "recent": "rolling-current-process",
                },
                "enabled": self._config.enabled,
                "mode": self._config.mode,
                "admission_enabled": self._config.admission_enabled,
                "challenge_confidence": self._config.challenge_confidence,
                "call_threshold": self._config.call_threshold,
                "max_provider_calls_per_turn": self._config.max_provider_calls_per_turn,
                "repeated_failure_local_replan_at": self._config.repeated_failure_local_replan_at,
                "local_learning": self._config.local_learning,
                "local_learning_min_samples": self._config.local_learning_min_samples,
                "active_turns": active,
                "metrics": dict(sorted(self._metrics.items())),
                "admissions": admissions,
                "quality_metrics": self.quality_metrics(),
                "path": str(self._log_path()),
                "execution": execution_provenance(live_provider_call=False, transport="local-nervous-system"),
            }
            if include_recent:
                payload["recent_router"] = list(self._recent_router)[-limit:] if limit else []
                payload["recent_challenges"] = list(self._recent_challenges)[-limit:] if limit else []
                payload["recent_controls"] = list(self._recent_controls)[-limit:] if limit else []
                payload["recent_accounting_receipts"] = list(self._recent_receipts)[-limit:] if limit else []
        if include_outcomes:
            payload["outcomes"] = self._outcomes.report()
        return payload


_default = NervousSystem()


def configure(**kwargs: Any) -> None:
    _default.configure(**kwargs)


def shutdown(
    *,
    flush_timeout: float = 0.05,
    join_timeout: float = 0.2,
    drop_pending: bool = True,
) -> bool:
    return _default.shutdown(
        flush_timeout=flush_timeout,
        join_timeout=join_timeout,
        drop_pending=drop_pending,
    )


def flush_io(timeout: float = 5.0) -> bool:
    return _default.flush_io(timeout=timeout)


def drain(timeout: float = 5.0) -> bool:
    return _default.drain(timeout=timeout)


def pre_llm_call(
    *,
    turn_provenance: Any = None,
    **kwargs: Any,
) -> str | None:
    if not _default._config.enabled:
        return None
    _default.start_turn(
        user_message=str(kwargs.get("user_message") or ""),
        session_id=str(kwargs.get("session_id") or ""),
        turn_id=str(kwargs.get("turn_id") or ""),
        parent_session_id=str(kwargs.get("parent_session_id") or ""),
        task_intent=kwargs.get("task_intent"),
        turn_provenance=turn_provenance,
    )
    if _default._config.emit_prompt_hint:
        return (
            "Nerve nervous supervision is active for this turn. For a material bounded decision with explicit "
            "alternatives, you may call nerve_nervous_event once with your proposed choice; routine reads and tool calls "
            "do not need explicit Jev calls."
        )
    return None


def pre_tool_call(
    tool_name: str = "",
    args: dict[str, Any] | None = None,
    *,
    turn_provenance: Any = None,
    **kwargs: Any,
) -> dict[str, Any] | None:
    if tool_name:
        kwargs["tool_name"] = tool_name
    if args is not None:
        kwargs["args"] = args
    if turn_provenance is not None:
        kwargs["turn_provenance"] = turn_provenance
    return _default.before_tool_call(**kwargs)


def bind_pre_tool_call(ctx):
    """Capture the optional host capability from plugin registration, not hook arguments."""
    reserve = getattr(ctx, "reserve_prerequisite_read", None)

    def bound(*args: Any, turn_provenance: Any = None, **kwargs: Any):
        kwargs["reserve_prerequisite_read"] = reserve
        if turn_provenance is not None:
            kwargs["turn_provenance"] = turn_provenance
        return pre_tool_call(*args, **kwargs)

    return bound


def post_tool_call(
    *,
    turn_provenance: Any = None,
    **kwargs: Any,
) -> None:
    if turn_provenance is not None:
        kwargs["turn_provenance"] = turn_provenance
    _default.observe_tool_call(**kwargs)


def transform_tool_result(**kwargs: Any) -> str | None:
    return _default.inject_challenge(
        str(kwargs.get("result") or ""),
        turn_id=str(kwargs.get("turn_id") or ""),
        session_id=str(kwargs.get("session_id") or ""),
    )


def defer_completion_to_work_supervision(
    *,
    turn_id: str = "",
    session_id: str = "",
    task_id: str = "",
    turn_provenance: Any = None,
) -> bool:
    return _default.defer_completion_to_work_supervision(
        turn_id=turn_id,
        session_id=session_id,
        task_id=task_id,
        turn_provenance=turn_provenance,
    )


def pre_verify_no_edits(
    *,
    assignment_id: str = "",
    session_id: str = "",
    turn_id: str = "",
    task_id: str = "",
    turn_provenance: Any = None,
    **kwargs: Any,
) -> dict[str, str] | None:
    return _default.completion_gate(
        session_id=session_id,
        turn_id=turn_id,
        task_id=task_id,
        turn_provenance=turn_provenance,
        no_edit_assignment_id=assignment_id,
        changed_paths=[],
    )


def rebind_session(old_id: str, new_id: str) -> bool:
    return _default.rebind_session(old_id, new_id)


def pre_verify(
    *,
    session_id: str = "",
    turn_id: str = "",
    task_id: str = "",
    turn_provenance: Any = None,
    **kwargs: Any,
) -> dict[str, str] | None:
    if session_id:
        kwargs["session_id"] = session_id
    if turn_id:
        kwargs["turn_id"] = turn_id
    if task_id:
        kwargs["task_id"] = task_id
    if turn_provenance is not None:
        kwargs["turn_provenance"] = turn_provenance
    return _default.completion_gate(**kwargs)


def post_llm_call(**kwargs: Any) -> None:
    _default.finish_turn(
        turn_id=str(kwargs.get("turn_id") or ""),
        session_id=str(kwargs.get("session_id") or ""),
        assistant_response=str(kwargs.get("assistant_response") or ""),
    )


def on_session_end(**kwargs: Any) -> None:
    session_id = str(kwargs.get("session_id") or "")
    state = _default._resolve_turn(session_id=session_id)
    if state:
        _default.finish_turn(turn_id=state.turn_id, session_id=session_id)


def emit_event(event: dict[str, Any]) -> dict[str, Any]:
    return _default.emit_event(event)


def status(turn_id: str = "", session_id: str = "") -> dict[str, Any]:
    return _default.status(turn_id=turn_id, session_id=session_id)


def report(*, recent_limit: int = 5, include_recent: bool = False, include_outcomes: bool = False) -> dict[str, Any]:
    return _default.report(recent_limit=recent_limit, include_recent=include_recent, include_outcomes=include_outcomes)


def accounting_receipts(
    *,
    session_id: str = "",
    turn_id: str = "",
    assignment_id: str = "",
    limit: int = 128,
) -> list[dict[str, Any]]:
    return _default.accounting_receipts(
        session_id=session_id,
        turn_id=turn_id,
        assignment_id=assignment_id,
        limit=limit,
    )


def verify_accounting_receipt(
    receipt: dict[str, Any],
    *,
    actor_session_id: str,
    assignment_id: str,
) -> bool:
    return _default.verify_accounting_receipt(
        receipt,
        actor_session_id=actor_session_id,
        assignment_id=assignment_id,
    )
