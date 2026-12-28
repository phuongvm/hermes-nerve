"""Guard v3 module 1: normalize host turn provenance into an immutable turn policy.

The Hermes host passes ``turn_provenance`` as a published, additive, wire-safe
hook keyword argument (a plain JSON-serializable ``dict`` with
``schema_version == 1``). Nerve never imports a private host module to obtain
it, so this adapter is the single seam that decides how much authority a turn
carries:

* a well-formed, active, session-consistent payload becomes ``trusted_host``
  and its host-computed ``execution_posture`` is honoured verbatim;
* anything else (missing, malformed, type-mismatched, inactive, mismatched
  session) degrades fail-closed to ``untrusted_legacy`` and the turn is
  classified with the hardened legacy prose fallback.

Prompt or tool text can never produce ``trusted_host``: only the hook kwarg
object is inspected for provenance, never the message body.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from . import progress_integrity as _pi

TrustLevel = Literal["trusted_host", "untrusted_legacy"]
TurnPosture = Literal[
    "exempt_peer_reply", "exempt_cron_or_system", "read_only_review", "mutable_task", "open_turn",
]

SCHEMA_VERSION = 1
EXECUTION_POSTURES = (
    "terminal_or_relay",
    "read_only_review",
    "continuation_dispatch_only",
    "authorized_worktree_apply",
    "escalation_stop",
    "interactive_task",
)
PRINCIPAL_KINDS = frozenset({
    "human", "peer_bridge", "subagent_delegate", "cron", "kanban_worker", "system",
})
_NON_APPLY_POSTURES = frozenset({
    "terminal_or_relay", "read_only_review", "continuation_dispatch_only", "escalation_stop",
})
_EXEMPT_PRINCIPALS = frozenset({"cron", "system"})
# Principals whose message body is someone else's report, never a local imperative.
_PROSE_UNTRUSTED_PRINCIPALS = frozenset({"peer_bridge"})

_STR_FIELDS = (
    "session_id", "previous_session_id", "turn_id", "task_id", "principal_kind",
    "bridge_intent", "safety_mode", "execution_posture", "correlation_id", "mission_id",
)
_BOOL_FIELDS = ("is_bot_author", "release_receipt_verified", "authority_active")
_LIST_FIELDS = ("authorized_roots", "explicit_pinned_paths")


@dataclass(frozen=True)
class NormalizedTurnPolicy:
    """Immutable per-turn authority decision consumed by the progress guard."""

    trust: TrustLevel
    posture: TurnPosture
    execution_posture: str
    change_required: bool
    verification_required: bool
    goal_source_text: str
    authorized_roots: tuple[str, ...]
    explicit_pinned_paths: tuple[str, ...]
    release_receipt_verified: bool
    turn_id: str
    session_id: str
    previous_session_id: str
    task_id: str
    principal_kind: str = ""
    disposition: str = "missing"
    report_only_review: bool = False

    @property
    def trusted(self) -> bool:
        return self.trust == "trusted_host"


def _validated(turn_provenance: Any, hook_session_id: str) -> tuple[dict[str, Any] | None, str]:
    """Return ``(payload, disposition)``; payload is None unless every rule holds."""
    if turn_provenance is None:
        return None, "missing"
    if not isinstance(turn_provenance, dict):
        return None, "invalid"
    tp = turn_provenance
    try:
        version = tp.get("schema_version")
        if type(version) is not int or version != SCHEMA_VERSION:
            return None, "invalid"
        for key in _STR_FIELDS:
            if type(tp.get(key)) is not str:
                return None, "invalid"
        for key in _BOOL_FIELDS:
            if type(tp.get(key)) is not bool:
                return None, "invalid"
        for key in _LIST_FIELDS:
            value = tp.get(key)
            if type(value) is not list or not all(type(item) is str for item in value):
                return None, "invalid"
        goal = tp.get("authoritative_goal_text")
        if goal is not None and type(goal) is not str:
            return None, "invalid"
        if not tp["turn_id"].strip() or not tp["session_id"].strip():
            return None, "invalid"
        if tp["principal_kind"] not in PRINCIPAL_KINDS or tp["execution_posture"] not in EXECUTION_POSTURES:
            return None, "invalid"
    except Exception:  # hostile mappings must never raise into the host turn
        return None, "invalid"
    if tp["authority_active"] is not True:
        return dict(tp), "inactive"
    disposition = "trusted_host"
    if hook_session_id and hook_session_id != tp["session_id"]:
        if tp["previous_session_id"] and tp["previous_session_id"] == hook_session_id:
            disposition = "trusted_host_rebind"
        else:
            return None, "session_mismatch"
    return dict(tp), disposition


class TurnProvenanceAdapter:
    """Stateless adapter: ``normalize(...)`` is the whole interface."""

    def normalize(
        self,
        *,
        user_message: str,
        turn_provenance: Any = None,
        session_id: str = "",
        turn_id: str = "",
        task_id: str = "",
    ) -> NormalizedTurnPolicy:
        hook_session = str(session_id or "")
        payload, disposition = _validated(turn_provenance, hook_session)
        if payload is not None and disposition in {"trusted_host", "trusted_host_rebind"}:
            return self._trusted(payload, str(user_message or ""), disposition)
        if payload is not None and disposition == "inactive" and payload["principal_kind"] == "peer_bridge":
            # Replayed peer record: keep source identity, grant zero authority.
            return NormalizedTurnPolicy(
                trust="untrusted_legacy", posture="exempt_peer_reply",
                execution_posture=payload["execution_posture"], change_required=False,
                verification_required=False, goal_source_text="", authorized_roots=(),
                explicit_pinned_paths=(), release_receipt_verified=False,
                turn_id=str(turn_id or payload["turn_id"]), session_id=hook_session or payload["session_id"],
                previous_session_id="", task_id=str(task_id or payload["task_id"]),
                principal_kind="peer_bridge", disposition="inactive",
            )
        return self._legacy(str(user_message or ""), hook_session, str(turn_id or ""), str(task_id or ""),
                            "invalid" if disposition == "inactive" else disposition)

    @staticmethod
    def _trusted(tp: dict[str, Any], user_message: str, disposition: str) -> NormalizedTurnPolicy:
        principal = tp["principal_kind"]
        execution = tp["execution_posture"]
        goal = (tp.get("authoritative_goal_text") or "").strip()
        base = dict(
            trust="trusted_host", execution_posture=execution,
            authorized_roots=tuple(tp["authorized_roots"]),
            explicit_pinned_paths=tuple(tp["explicit_pinned_paths"]),
            release_receipt_verified=bool(tp["release_receipt_verified"]),
            turn_id=tp["turn_id"], session_id=tp["session_id"],
            previous_session_id=tp["previous_session_id"], task_id=tp["task_id"],
            principal_kind=principal, disposition=disposition,
        )
        if principal in _EXEMPT_PRINCIPALS:
            return NormalizedTurnPolicy(posture="exempt_cron_or_system", change_required=False,
                                        verification_required=False, goal_source_text="", **base)
        if execution in _NON_APPLY_POSTURES:
            posture = "read_only_review" if execution == "read_only_review" else "exempt_peer_reply"
            return NormalizedTurnPolicy(posture=posture, change_required=False,
                                        verification_required=False, goal_source_text="", **base)
        if execution == "authorized_worktree_apply" or principal in _PROSE_UNTRUSTED_PRINCIPALS:
            # Only a locally anchored objective may arm supervision; never peer prose.
            text = goal
        else:
            text = goal or user_message
        if not text.strip():
            return NormalizedTurnPolicy(posture="open_turn", change_required=False,
                                        verification_required=False, goal_source_text="", **base)
        with _pi.host_attested_text():
            read_only = _pi.read_only_audit_message(text)
            report_only = (not read_only) and _pi.report_only_review_message(text)
            change = (not read_only) and _pi.change_required(text)
            verify = (
                _pi.review_test_execution_required(text)
                if report_only
                else ((not read_only) and _pi.verification_required(text))
            )
        posture: TurnPosture = "read_only_review" if read_only else ("mutable_task" if change else "open_turn")
        return NormalizedTurnPolicy(posture=posture, change_required=change, verification_required=verify,
                                    goal_source_text=text, report_only_review=report_only, **base)

    @staticmethod
    def _legacy(user_message: str, session_id: str, turn_id: str, task_id: str,
                disposition: str) -> NormalizedTurnPolicy:
        base = dict(
            trust="untrusted_legacy", execution_posture="", authorized_roots=(), explicit_pinned_paths=(),
            release_receipt_verified=False, turn_id=turn_id, session_id=session_id,
            previous_session_id="", task_id=task_id, disposition=disposition,
        )
        stripped = user_message.strip()
        if _pi.SYSTEM_DELIVERY_RE.search(stripped) or _pi.harness_instructions_message(stripped):
            return NormalizedTurnPolicy(posture="exempt_cron_or_system", change_required=False,
                                        verification_required=False, goal_source_text="", **base)
        projected, is_bridge = _pi.bridge_projection(user_message)
        report_only = _pi.report_only_review_message(user_message)
        change = _pi.change_required(user_message)
        verify = (
            _pi.review_test_execution_required(user_message)
            if report_only
            else _pi.verification_required(user_message)
        )
        if is_bridge:
            # Byte-0 peer header: only the header-block objective may arm work.
            posture: TurnPosture = "mutable_task" if change else "exempt_peer_reply"
            return NormalizedTurnPolicy(posture=posture, change_required=change, verification_required=verify,
                                        goal_source_text=projected if change else "", principal_kind="peer_bridge",
                                        report_only_review=report_only, **base)
        if _pi.read_only_audit_message(user_message):
            return NormalizedTurnPolicy(posture="read_only_review", change_required=False,
                                        verification_required=False, goal_source_text=projected, **base)
        posture = "mutable_task" if change else "open_turn"
        return NormalizedTurnPolicy(posture=posture, change_required=change, verification_required=verify,
                                    goal_source_text=projected, report_only_review=report_only, **base)


_DEFAULT = TurnProvenanceAdapter()


def normalize_turn_policy(**kwargs: Any) -> NormalizedTurnPolicy:
    return _DEFAULT.normalize(**kwargs)


__all__ = [
    "EXECUTION_POSTURES",
    "NormalizedTurnPolicy",
    "PRINCIPAL_KINDS",
    "SCHEMA_VERSION",
    "TurnProvenanceAdapter",
    "normalize_turn_policy",
]
