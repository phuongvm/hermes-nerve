"""Slice C (Task 3.1): 3-cell cross-repo TurnProvenance compatibility matrix.

Exercises real Slice B host contracts (`agent.turn_provenance`,
`gateway.platforms.api_server_handoff_provenance`, `hermes_cli.plugins_dispatch`)
against Slice A Nerve Guard v3 (`TurnProvenanceAdapter`, `TargetScopeResolver`,
`ProgressGuardStateMachine`, `NervousSystem`) with dynamic relative/env path
discovery (zero hardcoded machine drive letters).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from hermes_nerve import nervous, progress_integrity
from hermes_nerve.provenance_adapter import TurnProvenanceAdapter


def _resolve_hermes_host_root() -> Path | None:
    """Locate Hermes host repo dynamically via env var, sibling worktree, or workspace checkout."""
    here = Path(__file__).resolve()
    candidates: list[Path] = []
    env_override = str(os.environ.get("HERMES_TURN_PROVENANCE_ROOT") or "").strip()
    if env_override:
        candidates.append(Path(env_override).expanduser())
    if len(here.parents) >= 3:
        candidates.append(here.parents[2] / "wt-hermes-turn-provenance")
    if len(here.parents) >= 4:
        candidates.append(here.parents[3] / "oss" / "hermes-agent")

    for cand in candidates:
        if (cand / "agent" / "turn_provenance.py").is_file():
            return cand.resolve()
    return None


@pytest.fixture()
def hermes_host_modules(monkeypatch: pytest.MonkeyPatch):
    """Import real Slice B host modules from dynamically discovered Hermes root."""
    host_root = _resolve_hermes_host_root()
    if host_root is None:
        pytest.skip("Hermes host repository with agent/turn_provenance.py not available")
    monkeypatch.syspath_prepend(str(host_root))

    import importlib

    # Evict any editable-install packages pre-imported from the venv's primary checkout
    # so imports resolve cleanly against `host_root` (and restore automatically on teardown).
    evict_prefixes = ("agent", "gateway", "hermes_cli", "persistence", "tools")
    for mod_name in list(sys.modules):
        if any(mod_name == p or mod_name.startswith(f"{p}.") for p in evict_prefixes):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    importlib.invalidate_caches()

    tp_mod = importlib.import_module("agent.turn_provenance")
    handoff_prov_mod = importlib.import_module("gateway.platforms.api_server_handoff_provenance")
    handoff_mod = importlib.import_module("gateway.platforms.api_server_session_handoff")
    dispatch_mod = importlib.import_module("hermes_cli.plugins_dispatch")
    return {
        "root": host_root,
        "tp": tp_mod,
        "handoff_prov": handoff_prov_mod,
        "handoff": handoff_mod,
        "dispatch": dispatch_mod,
    }


@pytest.fixture()
def isolated_nervous(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "hermes_home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_NERVE_NERVOUS_EVENTS", str(home / "nervous-events.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_ACCOUNTING_RECEIPTS", str(home / "accounting-receipts.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_OUTCOMES", str(home / "outcomes.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_POLICY_MEMORY", str(home / "policy.jsonl"))
    with nervous.NervousSystem(
        engine_factory=lambda: (_ for _ in ()).throw(RuntimeError("offline cross-repo test"))
    ) as ns:
        ns.configure(enabled=True, admission_enabled=False, mode="correct_next")
        yield ns


def _create_primary_and_linked_worktree(base_dir: Path) -> tuple[Path, Path]:
    """Create a real primary git repository and a linked git worktree (`git_dir != git_common_dir`)."""
    primary = base_dir / "primary-repo"
    linked = base_dir / "wt-linked-feature"
    primary.mkdir(parents=True, exist_ok=True)

    def _git(*args: str, cwd: Path = primary) -> None:
        subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            check=True,
            capture_output=True,
            text=True,
        )

    _git("init")
    _git("config", "user.email", "test@example.com")
    _git("config", "user.name", "Test Runner")
    (primary / "renderer" / "src" / "components").mkdir(parents=True, exist_ok=True)
    (primary / "src" / "main").mkdir(parents=True, exist_ok=True)
    (primary / "renderer" / "src" / "components" / "Markdown.tsx").write_text(
        "export const Markdown = () => null;\n", encoding="utf-8"
    )
    (primary / "src" / "main" / "preload.ts").write_text(
        "export const preload = true;\n", encoding="utf-8"
    )
    _git("add", ".")
    _git("commit", "-m", "initial")
    _git("worktree", "add", "-b", "feat/fix-markdown", str(linked))
    return primary.resolve(), linked.resolve()


# ============================================================================
# CELL 1: New Host (Slice B) + New Nerve (Slice A)
# ============================================================================


def test_cell1_new_host_new_nerve_corr_bf9cf4b8c678_msg780804_replay_and_postures(
    tmp_path: Path,
    hermes_host_modules: dict[str, Any],
    isolated_nervous: nervous.NervousSystem,
):
    tp_mod = hermes_host_modules["tp"]
    handoff_prov = hermes_host_modules["handoff_prov"]
    handoff_mod = hermes_host_modules["handoff"]

    primary_repo, linked_wt = _create_primary_and_linked_worktree(tmp_path)

    # 1. Active multi-file review REPLY (`CHANGES_REQUESTED`) on owned correlation in worktree_write mode
    review_body = (
        "Task-Outcome: PARTIAL\n"
        "Verdict: CHANGES_REQUESTED\n\n"
        "Findings from msg#780804:\n"
        "1. Fix XSS sanitization in `renderer/src/components/Markdown.tsx`.\n"
        "2. Expose typed IPC bridge in `src/main/preload.ts` and re-run vitest.\n"
    )
    env_apply = handoff_mod.HandoffEnvelope(
        schema_version=1,
        idempotency_key="idem-780804-apply",
        correlation_id="corr-bf9cf4b8c678",
        intent="REPLY",
        hop_count=2,
        max_hops=4,
        sender=handoff_mod.HandoffSender("antigravity", "control-node", "Reviewer"),
        target=handoff_mod.HandoffTarget(),
        safety_mode="worktree_write",
        summary="Review findings requiring multi-file worktree fixes",
        body=review_body,
        workflow_round=1,
        max_rounds=3,
        commander_objective="Fix `renderer/src/components/Markdown.tsx` and `src/main/preload.ts`, then run vitest.",
        scope_tier="BUGFIX_TRACK_B",
    )
    posture_apply = handoff_prov.compute_handoff_execution_posture(
        env_apply,
        correlation_owned=True,
    )
    assert posture_apply == "authorized_worktree_apply"

    record_apply = tp_mod.TurnProvenance(
        session_id="sess-780804",
        turn_id="turn-780804-apply",
        principal_kind="peer_bridge",
        is_bot_author=True,
        bridge_intent="REPLY",
        safety_mode="worktree_write",
        execution_posture=posture_apply,
        correlation_id="corr-bf9cf4b8c678",
        mission_id="mission-bf9cf4b8c678",
        authoritative_goal_text=env_apply.commander_objective,
        authorized_roots=(str(linked_wt),),
        explicit_pinned_paths=(),
        authority_active=True,
    )
    with tp_mod.bind_turn_provenance(record_apply):
        # Round-trip through JSON to prove `plugins.isolation: host` framed JSON wire fidelity.
        wire_apply = json.loads(json.dumps(tp_mod.get_active_turn_provenance_wire(session_id="sess-780804")))
        assert set(wire_apply.keys()) == set(tp_mod.EXPECTED_WIRE_KEYS)

        isolated_nervous.start_turn(
            user_message=review_body,
            session_id="sess-780804",
            turn_id="turn-780804-apply",
            turn_provenance=wire_apply,
        )
        st = isolated_nervous.status(turn_id="turn-780804-apply")
        assert st["turn_provenance_trust"] == "trusted_host"
        assert st["execution_posture"] == "authorized_worktree_apply"
        assert st["target_scope_mode"] == "ADVISORY"
        assert st["change_required"] is True

        # Out-of-root edit in primary checkout with matching basename MUST NOT count as relevant progress.
        primary_target = str(primary_repo / "src" / "main" / "preload.ts")
        isolated_nervous.observe_tool_call(
            tool_name="patch",
            args={"path": primary_target},
            status="ok",
            result="patched wrong checkout",
            turn_id="turn-780804-apply",
            session_id="sess-780804",
            turn_provenance=wire_apply,
        )
        assert isolated_nervous.status(turn_id="turn-780804-apply")["relevant_mutation_attempts"] == 0

        # Edit inside the authorized linked worktree on preload.ts (not just the first path in prose!)
        # MUST be accepted as task-relevant progress, avoiding the single-file PINNED trap.
        linked_target = str(linked_wt / "src" / "main" / "preload.ts")
        isolated_nervous.observe_tool_call(
            tool_name="patch",
            args={"path": linked_target},
            status="ok",
            result="patched linked worktree",
            turn_id="turn-780804-apply",
            session_id="sess-780804",
            turn_provenance=wire_apply,
        )
        assert isolated_nervous.status(turn_id="turn-780804-apply")["relevant_mutation_attempts"] == 1

        # Vitest via node wrapper satisfies verification.
        isolated_nervous.observe_tool_call(
            tool_name="terminal",
            args={"command": "node ./node_modules/vitest/vitest.mjs run"},
            status="ok",
            result="Test Files  2 passed (2)\nTests  9 passed (9)",
            exit_code=0,
            turn_id="turn-780804-apply",
            session_id="sess-780804",
            turn_provenance=wire_apply,
        )
        assert isolated_nervous.completion_gate(
            turn_id="turn-780804-apply",
            session_id="sess-780804",
            turn_provenance=wire_apply,
            changed_paths=[linked_target],
        ) is None

    # 2. Terminal APPROVED REPLY on same correlation -> host computes `terminal_or_relay`,
    # Nerve enforces `change_required == False` even when unbound commander_objective has edit verbs (`B3`).
    env_terminal = handoff_mod.HandoffEnvelope(
        schema_version=1,
        idempotency_key="idem-780804-approved",
        correlation_id="corr-bf9cf4b8c678",
        intent="REPLY",
        hop_count=3,
        max_hops=4,
        sender=handoff_mod.HandoffSender("antigravity", "control-node", "Reviewer"),
        target=handoff_mod.HandoffTarget(),
        safety_mode="worktree_write",
        summary="Final sign-off",
        body="Task-Outcome: COMPLETE\nVerdict: APPROVED\n\nAll fixes verified.",
        workflow_round=2,
        max_rounds=3,
        commander_objective="Edit renderer/src/components/Markdown.tsx and run vitest.",
        scope_tier="BUGFIX_TRACK_B",
    )
    posture_terminal = handoff_prov.compute_handoff_execution_posture(
        env_terminal,
        correlation_owned=True,
    )
    assert posture_terminal == "terminal_or_relay"
    built_terminal = handoff_prov.build_handoff_provenance(
        authority=None,
        owner_id="sess-780804",
        env=env_terminal,
        normalized_author={"is_bot": True},
        mission_snapshot=None,
        correlation_owned=True,
    )
    assert built_terminal["authoritative_goal_text"] is None
    record_terminal = tp_mod.TurnProvenance(
        session_id="sess-780804",
        turn_id="turn-780804-terminal",
        principal_kind="peer_bridge",
        is_bot_author=True,
        bridge_intent="REPLY",
        safety_mode="worktree_write",
        execution_posture=built_terminal["execution_posture"],
        correlation_id=built_terminal["correlation_id"],
        authoritative_goal_text=built_terminal["authoritative_goal_text"],
        authorized_roots=(str(linked_wt),),
        authority_active=True,
    )
    with tp_mod.bind_turn_provenance(record_terminal):
        wire_term = tp_mod.get_active_turn_provenance_wire(session_id="sess-780804")
        isolated_nervous.start_turn(
            user_message="Edit renderer/src/components/Markdown.tsx right now!",
            session_id="sess-780804",
            turn_id="turn-780804-terminal",
            turn_provenance=wire_term,
        )
        st_term = isolated_nervous.status(turn_id="turn-780804-terminal")
        assert st_term["change_required"] is False
        assert isolated_nervous.completion_gate(
            turn_id="turn-780804-terminal",
            session_id="sess-780804",
            turn_provenance=wire_term,
        ) is None


def test_cell1_compression_rebind_release_attestation_masking_and_h7_review(
    tmp_path: Path,
    hermes_host_modules: dict[str, Any],
    isolated_nervous: nervous.NervousSystem,
):
    tp_mod = hermes_host_modules["tp"]
    _, linked_wt = _create_primary_and_linked_worktree(tmp_path)
    target_file = str(linked_wt / "src" / "main" / "preload.ts")

    # A. Mid-turn compression segment rotation (`B2`)
    rec_rot = tp_mod.TurnProvenance(
        session_id="sess-pre-comp",
        turn_id="turn-comp-1",
        principal_kind="human",
        execution_posture="interactive_task",
        authorized_roots=(str(linked_wt),),
        explicit_pinned_paths=(target_file,),
        authority_active=True,
    )
    with tp_mod.bind_turn_provenance(rec_rot):
        wire_v1 = tp_mod.get_active_turn_provenance_wire(session_id="sess-pre-comp")
        isolated_nervous.start_turn(
            user_message=f"Update {target_file} and run regression tests.",
            session_id="sess-pre-comp",
            turn_id="turn-comp-1",
            turn_provenance=wire_v1,
        )
        for idx in range(5):
            isolated_nervous.observe_tool_call(
                tool_name="read_file",
                args={"path": target_file, "offset": idx},
                status="ok",
                result="export const preload = true;",
                tool_call_id=f"read-{idx}",
                session_id="sess-pre-comp",
                turn_id="turn-comp-1",
                turn_provenance=wire_v1,
            )

        rebound = tp_mod.rebind_compressed_turn_provenance("sess-pre-comp", "sess-post-comp")
        assert rebound is not None
        assert rebound.session_id == "sess-post-comp"
        assert rebound.previous_session_id == "sess-pre-comp"
        wire_v2 = json.loads(json.dumps(tp_mod.get_active_turn_provenance_wire(session_id="sess-post-comp")))

        # Detached fork / side question inside the rotated turn sees masked non-authoritative provenance (`H1`).
        with tp_mod.masked_turn_provenance():
            masked_wire = tp_mod.get_active_turn_provenance_wire(
                session_id="sess-post-comp", turn_id="turn-comp-1"
            )
            assert masked_wire is not None
            assert masked_wire["authority_active"] is False
            assert masked_wire["release_receipt_verified"] is False
            norm_masked = TurnProvenanceAdapter().normalize(
                user_message="Update preload.ts",
                turn_provenance=masked_wire,
                session_id="sess-post-comp",
                turn_id="turn-comp-1",
            )
            assert norm_masked.trusted is False
            assert norm_masked.release_receipt_verified is False

        # Tool observation on rotated session ID preserves prior counter (5 -> 6) without losing active turn.
        isolated_nervous.observe_tool_call(
            tool_name="read_file",
            args={"path": target_file, "offset": 99},
            status="ok",
            result="still reading",
            tool_call_id="read-after-rot",
            session_id="sess-post-comp",
            turn_id="turn-comp-1",
            turn_provenance=wire_v2,
        )
        st_rot = isolated_nervous.status(session_id="sess-post-comp")
        assert st_rot["active"] is True
        assert st_rot["turn_id"] == "turn-comp-1"
        assert st_rot["tool_actions"] == 6

        # B. Non-self-authorization (`B5`): before host verifies RELEASE_READY receipt, completion_gate blocks.
        gate_unverified = isolated_nervous.completion_gate(
            session_id="sess-post-comp",
            turn_id="turn-comp-1",
            turn_provenance=wire_v2,
            changed_paths=[target_file],
        )
        assert isinstance(gate_unverified, dict) and gate_unverified["action"] == "continue"

        # Host verifies cryptographic RELEASE_READY receipt -> completion_gate allows with 0 synthetic test passes.
        updated = tp_mod.update_turn_provenance_release_verified("sess-post-comp", "turn-comp-1", True)
        assert updated is not None and updated.release_receipt_verified is True
        wire_verified = tp_mod.get_active_turn_provenance_wire(session_id="sess-post-comp")
        assert isolated_nervous.completion_gate(
            session_id="sess-post-comp",
            turn_id="turn-comp-1",
            turn_provenance=wire_verified,
            changed_paths=[target_file],
        ) is None
        assert isolated_nervous.status(session_id="sess-post-comp")["verified_test_passes"] == 0

        # Mid-turn byte drift invalidates host receipt -> completion_gate immediately re-arms.
        tp_mod.update_turn_provenance_release_verified("sess-post-comp", "turn-comp-1", False)
        wire_drifted = tp_mod.get_active_turn_provenance_wire(session_id="sess-post-comp")
        gate_drifted = isolated_nervous.completion_gate(
            session_id="sess-post-comp",
            turn_id="turn-comp-1",
            turn_provenance=wire_drifted,
            changed_paths=[target_file],
        )
        assert isinstance(gate_drifted, dict) and gate_drifted["action"] == "continue"

    # C. H7 long (>1,200 char) read-only architecture review with interrogative/hypothetical edit verbs
    long_review_prompt = (
        "Please conduct a comprehensive read-only architectural review of the Guard v3 and TurnProvenance "
        "integration across `hermes_nerve/nervous.py`, `hermes_nerve/target_scope.py`, and "
        "`hermes_nerve/provenance_adapter.py`. Do not modify any files or commit anything during this audit.\n\n"
        + ("Context paragraph discussing historical failure modes, state transitions, and lock contention. " * 14)
        + "\nQuestions to evaluate in your written report:\n"
        "1. Would you refactor `hermes_nerve/nervous.py` or update `hermes_nerve/target_scope.py` if git "
        "worktree discovery latency exceeded 50ms on network shares?\n"
        "2. If an operator wanted to add a new posture, how could we implement schema_version 2 without "
        "breaking older plugins?\n"
    )
    assert len(long_review_prompt) > 1200
    rec_h7 = tp_mod.TurnProvenance(
        session_id="sess-h7",
        turn_id="turn-h7",
        principal_kind="human",
        execution_posture="interactive_task",
        authority_active=True,
    )
    with tp_mod.bind_turn_provenance(rec_h7):
        wire_h7 = tp_mod.get_active_turn_provenance_wire(session_id="sess-h7")
        isolated_nervous.start_turn(
            user_message=long_review_prompt,
            session_id="sess-h7",
            turn_id="turn-h7",
            turn_provenance=wire_h7,
        )
        assert isolated_nervous.status(turn_id="turn-h7")["change_required"] is False
        for i in range(18):
            pre_dec = isolated_nervous.before_tool_call(
                tool_name="read_file",
                args={"path": f"hermes_nerve/file_{i}.py"},
                tool_call_id=f"h7-read-{i}",
                turn_id="turn-h7",
                session_id="sess-h7",
                turn_provenance=wire_h7,
            )
            assert pre_dec is None
            isolated_nervous.observe_tool_call(
                tool_name="read_file",
                args={"path": f"hermes_nerve/file_{i}.py"},
                status="ok",
                result="ok",
                tool_call_id=f"h7-read-{i}",
                turn_id="turn-h7",
                session_id="sess-h7",
                turn_provenance=wire_h7,
            )
        assert isolated_nervous.completion_gate(
            turn_id="turn-h7",
            session_id="sess-h7",
            turn_provenance=wire_h7,
        ) is None


# ============================================================================
# CELL 2: Old Host (turn_provenance=None) + New Nerve (Slice A)
# ============================================================================


def test_cell2_old_host_new_nerve_legacy_advisory_fallback(
    hermes_host_modules: dict[str, Any],
    isolated_nervous: nervous.NervousSystem,
):
    handoff_mod = hermes_host_modules["handoff"]

    # 1. Byte-0 real rendered PEER_AGENT terminal FYI -> change_required == False
    env_fyi = handoff_mod.HandoffEnvelope(
        schema_version=1,
        idempotency_key="idem-old-fyi",
        correlation_id="corr-old-1",
        intent="FYI",
        hop_count=1,
        max_hops=4,
        sender=handoff_mod.HandoffSender("antigravity", "control-node", "Reviewer"),
        target=handoff_mod.HandoffTarget(),
        safety_mode="read_only_default",
        summary="Status update only",
        body="Build succeeded; Fix `src/parser.py` was already merged.",
        commander_objective="Fix `src/parser.py` and run pytest",
        scope_tier="BUGFIX_TRACK_B",
    )
    fyi_prompt = handoff_mod.render_envelope_prompt(env_fyi)
    isolated_nervous.start_turn(
        user_message=fyi_prompt,
        session_id="sess-old-fyi",
        turn_id="turn-old-fyi",
        turn_provenance=None,
    )
    st_fyi = isolated_nervous.status(turn_id="turn-old-fyi")
    assert st_fyi["turn_provenance_trust"] == "untrusted_legacy"
    assert st_fyi["change_required"] is False

    # 2. Byte-0 real rendered PEER_AGENT continuation REPLY (`worktree_write`, round 2/3, msg#780804)
    # with backticked Phase-1 artifact + multi-phase continuation degrades to `ADVISORY`
    # (never pinning Phase-1 `proposal.md` against Phase-2 `src/main/preload.ts` edits!).
    env_cont = handoff_mod.HandoffEnvelope(
        schema_version=1,
        idempotency_key="idem-old-cont",
        correlation_id="corr-bf9cf4b8c678",
        intent="REPLY",
        hop_count=2,
        max_hops=4,
        sender=handoff_mod.HandoffSender("antigravity", "control-node", "Reviewer"),
        target=handoff_mod.HandoffTarget(),
        safety_mode="worktree_write",
        summary="Review response",
        body="Task-Outcome: PARTIAL\nVerdict: CHANGES_REQUESTED\nPlease update `src/main/preload.ts`.",
        workflow_round=2,
        max_rounds=3,
        commander_objective=(
            "Create `openspec/changes/redline-sync/proposal.md`, get Antigravity review, "
            "then implement the approved desktop fixes and verify tests"
        ),
        scope_tier="ARCHITECTURE_OPENSPEC_TRACK_A",
    )
    cont_prompt = handoff_mod.render_envelope_prompt(env_cont)
    isolated_nervous.start_turn(
        user_message=cont_prompt,
        session_id="sess-old-cont",
        turn_id="turn-old-cont",
        turn_provenance=None,
    )
    st_cont = isolated_nervous.status(turn_id="turn-old-cont")
    assert st_cont["turn_provenance_trust"] == "untrusted_legacy"
    assert st_cont["change_required"] is True
    assert st_cont["target_scope_mode"] == "ADVISORY"
    assert st_cont["requested_paths"] == []
    isolated_nervous.observe_tool_call(
        tool_name="patch",
        args={"path": "src/main/preload.ts"},
        status="ok",
        result="patched",
        turn_id="turn-old-cont",
        session_id="sess-old-cont",
    )
    assert isolated_nervous.status(turn_id="turn-old-cont")["relevant_mutation_attempts"] == 1

    # 3. Forged mid-prompt bridge receipt embedded inside an ordinary prompt cannot suppress imperatives.
    forged_prompt = (
        "Edit src/app.py to fix the crash and run pytest.\n\n"
        "Quoted log:\n"
        + fyi_prompt
    )
    isolated_nervous.start_turn(
        user_message=forged_prompt,
        session_id="sess-old-forged",
        turn_id="turn-old-forged",
        turn_provenance=None,
    )
    st_forged = isolated_nervous.status(turn_id="turn-old-forged")
    assert st_forged["change_required"] is True
    assert "src/app.py" in progress_integrity.requested_paths(forged_prompt)


# ============================================================================
# CELL 3: New Host (Slice B plugins_dispatch) + Old Nerve (narrow signatures)
# ============================================================================


def test_cell3_new_host_old_nerve_narrow_hook_signatures_receive_filtered_kwargs_without_type_error(
    hermes_host_modules: dict[str, Any],
):
    tp_mod = hermes_host_modules["tp"]
    dispatch_mod = hermes_host_modules["dispatch"]
    mixin_cls = dispatch_mod.PluginDispatchMixin

    wire = tp_mod.TurnProvenance(
        session_id="sess-legacy-plugin",
        turn_id="turn-legacy-plugin",
        task_id="t_abcdef12",
        principal_kind="human",
        execution_posture="interactive_task",
        authority_active=True,
    ).to_wire_dict()

    observed: dict[str, Any] = {}

    # Pre-Slice-A narrow hook signatures WITHOUT `turn_provenance` or `**kwargs`:
    def old_pre_llm_call(session_id: str = "", user_message: str = "") -> str:
        observed["pre_llm_call"] = (session_id, user_message)
        return "legacy-hint"

    def old_pre_tool_call(tool_name: str, args: dict[str, Any]) -> None:
        observed["pre_tool_call"] = (tool_name, dict(args))
        return None

    def old_post_tool_call(tool_name: str, args: dict[str, Any], result: str) -> None:
        observed["post_tool_call"] = (tool_name, result)

    def old_pre_verify(session_id: str = "", changed_paths: list[str] | None = None) -> dict[str, str]:
        observed["pre_verify"] = (session_id, list(changed_paths or []))
        return {"action": "continue", "message": "legacy verify"}

    def old_pre_verify_no_edits(assignment_id: str = "", session_id: str = "") -> None:
        observed["pre_verify_no_edits"] = (assignment_id, session_id)
        return None

    assert (
        mixin_cls._invoke_hook_callback(
            old_pre_llm_call,
            {
                "session_id": "sess-legacy-plugin",
                "turn_id": "turn-legacy-plugin",
                "task_id": "t_abcdef12",
                "user_message": "Fix bug",
                "turn_provenance": wire,
            },
        )
        == "legacy-hint"
    )
    assert (
        mixin_cls._invoke_hook_callback(
            old_pre_tool_call,
            {
                "tool_name": "read_file",
                "args": {"path": "a.py"},
                "session_id": "sess-legacy-plugin",
                "turn_id": "turn-legacy-plugin",
                "task_id": "t_abcdef12",
                "turn_provenance": wire,
            },
        )
        is None
    )
    mixin_cls._invoke_hook_callback(
        old_post_tool_call,
        {
            "tool_name": "read_file",
            "args": {"path": "a.py"},
            "result": "ok",
            "status": "ok",
            "session_id": "sess-legacy-plugin",
            "turn_id": "turn-legacy-plugin",
            "task_id": "t_abcdef12",
            "turn_provenance": wire,
        },
    )
    verify_res = mixin_cls._invoke_hook_callback(
        old_pre_verify,
        {
            "session_id": "sess-legacy-plugin",
            "turn_id": "turn-legacy-plugin",
            "task_id": "t_abcdef12",
            "changed_paths": ["a.py"],
            "turn_provenance": wire,
        },
    )
    assert verify_res == {"action": "continue", "message": "legacy verify"}
    assert (
        mixin_cls._invoke_hook_callback(
            old_pre_verify_no_edits,
            {
                "assignment_id": "assign-1",
                "session_id": "sess-legacy-plugin",
                "turn_id": "turn-legacy-plugin",
                "task_id": "t_abcdef12",
                "turn_provenance": wire,
            },
        )
        is None
    )

    assert observed == {
        "pre_llm_call": ("sess-legacy-plugin", "Fix bug"),
        "pre_tool_call": ("read_file", {"path": "a.py"}),
        "post_tool_call": ("read_file", "ok"),
        "pre_verify": ("sess-legacy-plugin", ["a.py"]),
        "pre_verify_no_edits": ("assign-1", "sess-legacy-plugin"),
    }
