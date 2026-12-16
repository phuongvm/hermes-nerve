"""Guard v3 state machine, session rebinding, and release receipt tests (Task 1.4).

Seams under test:
* ``ProgressGuardStateMachine`` pure transitions and stall decisions
* ``NervousSystem`` Guard v3 ramp (12..15 CHALLENGE -> >=16 GUARDED on ADVISORY/OPEN,
  immediate 12-action GUARDED on trusted TaskIntent and PINNED imperatives)
* Non-inflating self-blocks (``tool_actions`` unchanged, ``stall_override_attempts`` tracked)
* Up to 2 TDD/baseline test runs under ``GUARDED`` regardless of ``mutation_attempts``
* ``NervousSystem.rebind_session(old_id, new_id)`` and auto-rebind via ``previous_session_id``
* ``release_receipt_verified`` attestation vs ``SessionProgressLedger`` non-self-authorization
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from hermes_nerve import nervous
from hermes_nerve.nervous import NervousSystem
from hermes_nerve.progress_guard import ProgressGuardStateMachine
from hermes_nerve.session_progress_ledger import ProgressSnapshot, SessionProgressLedger


def _offline_engine():
    raise AssertionError("No remote provider calls permitted in Guard v3 unit tests")


def _wire_provenance(**overrides):
    base = {
        "schema_version": 1,
        "session_id": "sess-1",
        "previous_session_id": "",
        "turn_id": "turn-1",
        "task_id": "",
        "principal_kind": "human",
        "is_bot_author": False,
        "bridge_intent": "NONE",
        "safety_mode": "standard",
        "execution_posture": "interactive_task",
        "correlation_id": "",
        "mission_id": "",
        "authoritative_goal_text": None,
        "authorized_roots": [],
        "explicit_pinned_paths": [],
        "release_receipt_verified": False,
        "authority_active": True,
    }
    base.update(overrides)
    return base


class _FakeTaskIntent:
    def __init__(self, *, actor_session_id: str, parent_session_id: str, assignment_id: str, goal_text: str) -> None:
        self.actor_session_id = actor_session_id
        self.parent_session_id = parent_session_id
        self.assignment_id = assignment_id
        self.goal_text = goal_text
        self.proposal_selection = None


def _install_fake_task_intent_host(monkeypatch: pytest.MonkeyPatch, active: dict[tuple[str, str], _FakeTaskIntent]):
    agent_pkg = types.ModuleType("agent")
    dc_mod = types.ModuleType("agent.delegation_context")

    def current_task_intent(session_id: str, parent_session_id: str):
        return active.get((session_id, parent_session_id))

    dc_mod.current_task_intent = current_task_intent  # type: ignore[attr-defined]
    agent_pkg.delegation_context = dc_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agent", agent_pkg)
    monkeypatch.setitem(sys.modules, "agent.delegation_context", dc_mod)


@pytest.fixture
def system(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_NERVE_NERVOUS_EVENTS", str(tmp_path / "nervous.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_OUTCOMES", str(tmp_path / "outcomes.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_POLICY_MEMORY", str(tmp_path / "policy.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_EXPERIENCE", str(tmp_path / "experience.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_SESSION_PROGRESS_LEDGER", str(tmp_path / "ledger.json"))
    with NervousSystem(engine_factory=_offline_engine) as ns:
        ns.configure(
            enabled=True,
            admission_enabled=False,
            mode="correct_next",
            call_threshold=1.0,
            local_learning=False,
            policy_memory_enabled=False,
            repeated_failure_local_replan_at=3,
        )
        yield ns


def test_pure_guard_state_machine_transitions():
    sm = ProgressGuardStateMachine()
    assert sm.initial_phase(change_required=False, immediate_block=False) == "EXEMPT"
    assert sm.initial_phase(change_required=True, immediate_block=False) == "OBSERVE"
    assert sm.initial_phase(change_required=True, immediate_block=True, tool_actions=12) == "GUARDED"
    assert sm.initial_phase(change_required=True, immediate_block=False, tool_actions=12) == "CHALLENGE"
    assert sm.initial_phase(change_required=True, immediate_block=False, tool_actions=16) == "GUARDED"
    assert sm.initial_phase(
        change_required=True, immediate_block=True, tool_actions=20, relevant_mutation_attempts=1
    ) == "CLEARED"

    t12 = sm.after_observation(
        current_phase="OBSERVE",
        change_required=True,
        immediate_block=False,
        tool_actions=12,
        relevant_mutation_attempts=0,
        challenge_already_issued=False,
        stall_control_active=False,
    )
    assert (t12.next_phase, t12.issue_soft_challenge, t12.activate_stall_control) == ("CHALLENGE", True, False)

    t16 = sm.after_observation(
        current_phase="CHALLENGE",
        change_required=True,
        immediate_block=False,
        tool_actions=16,
        relevant_mutation_attempts=0,
        challenge_already_issued=True,
        stall_control_active=False,
    )
    assert (t16.next_phase, t16.issue_soft_challenge, t16.activate_stall_control) == ("GUARDED", False, True)


@pytest.mark.parametrize(
    "prompt,expected_scope",
    [
        (
            "Implement the authentication refactor.\n\n## Details\n"
            "- Update src/auth/token.py and src/auth/session.py\n"
            "- Add regression coverage in tests/test_auth.py\n",
            "ADVISORY",
        ),
        (
            "Refactor the authentication subsystem across the repository and add regression tests.",
            "OPEN",
        ),
    ],
)
def test_root_advisory_and_open_turns_ramp_challenge_12_to_15_then_guarded_16(
    system: NervousSystem, prompt: str, expected_scope: str
):
    system.start_turn(user_message=prompt, session_id="s-ramp", turn_id="t-ramp")
    st0 = system.status(turn_id="t-ramp")
    assert st0["target_scope_mode"] == expected_scope
    assert st0["guard_phase"] == "OBSERVE"

    # Actions 1..11 remain in OBSERVE.
    for idx in range(11):
        assert system.before_tool_call(
            session_id="s-ramp", turn_id="t-ramp", tool_name="read_file",
            args={"path": f"src/m{idx}.py"}, tool_call_id=f"r-{idx}",
        ) is None
        system.observe_tool_call(
            session_id="s-ramp", turn_id="t-ramp", tool_name="read_file",
            args={"path": f"src/m{idx}.py"}, tool_call_id=f"r-{idx}", status="ok", result="ok",
        )
    assert system.status(turn_id="t-ramp")["guard_phase"] == "OBSERVE"

    # Action 12 transitions OBSERVE -> CHALLENGE: soft REPLAN challenge queued, no hard block yet!
    system.observe_tool_call(
        session_id="s-ramp", turn_id="t-ramp", tool_name="read_file",
        args={"path": "src/m11.py"}, tool_call_id="r-11", status="ok", result="ok",
    )
    st12 = system.status(turn_id="t-ramp")
    assert st12["tool_actions"] == 12
    assert st12["guard_phase"] == "CHALLENGE"
    assert st12["progress_challenge_issued"] is True
    assert st12["active_control"] is None
    injected = system.inject_challenge("content", turn_id="t-ramp", session_id="s-ramp")
    assert injected is not None and "JEV_DECISION_CHALLENGE" in injected

    # Actions 13, 14, 15 remain allowed under CHALLENGE; Action 16 enters GUARDED.
    for action_no in (13, 14, 15, 16):
        cid = f"r-{action_no}"
        assert system.before_tool_call(
            session_id="s-ramp", turn_id="t-ramp", tool_name="read_file",
            args={"path": f"src/extra_{action_no}.py"}, tool_call_id=cid,
        ) is None
        system.observe_tool_call(
            session_id="s-ramp", turn_id="t-ramp", tool_name="read_file",
            args={"path": f"src/extra_{action_no}.py"}, tool_call_id=cid, status="ok", result="ok",
        )
        cur = system.status(turn_id="t-ramp")
        if action_no < 16:
            assert cur["guard_phase"] == "CHALLENGE"
            assert cur["active_control"] is None
        else:
            assert cur["guard_phase"] == "GUARDED"
            assert cur["active_control"]["source"] == "local-progress-stall"

    # Under GUARDED: self-blocked reads NEVER increment tool_actions, while tracking stall_override_attempts.
    for attempt in range(1, 4):
        blk_id = f"blocked-{attempt}"
        verdict = system.before_tool_call(
            session_id="s-ramp", turn_id="t-ramp", tool_name="read_file",
            args={"path": f"src/denied_{attempt}.py"}, tool_call_id=blk_id,
        )
        assert verdict is not None and verdict["action"] == "block"
        obs = system.observe_tool_call(
            session_id="s-ramp", turn_id="t-ramp", tool_name="read_file",
            args={"path": f"src/denied_{attempt}.py"}, tool_call_id=blk_id,
            status="blocked", error_type="plugin_block",
        )
        assert obs["reason"] == "progress-stall-blocked"
        st_blk = system.status(turn_id="t-ramp")
        assert st_blk["tool_actions"] == 16
        assert st_blk["stall_override_attempts"] == attempt
    assert system.quality_metrics()["local_loop_breakers"] >= 1

    # Scratch write increases mutation_attempts to 1 without clearing GUARDED, AND 2 TDD test runs are still allowed!
    assert system.before_tool_call(
        session_id="s-ramp", turn_id="t-ramp", tool_name="write_file",
        args={"path": "repro.py", "content": "x = 1\n"}, tool_call_id="w-scratch",
    ) is None
    system.observe_tool_call(
        session_id="s-ramp", turn_id="t-ramp", tool_name="write_file",
        args={"path": "repro.py", "content": "x = 1\n"}, tool_call_id="w-scratch", status="ok", result="ok",
    )
    assert system.status(turn_id="t-ramp")["mutation_attempts"] == 1
    assert system.status(turn_id="t-ramp")["guard_phase"] == "GUARDED"

    for t_idx in (0, 1):
        t_cmd = {"command": f"pytest -q tests/test_case_{t_idx}.py"}
        assert system.before_tool_call(
            session_id="s-ramp", turn_id="t-ramp", tool_name="terminal",
            args=t_cmd, tool_call_id=f"tdd-{t_idx}",
        ) is None
    third_test = system.before_tool_call(
        session_id="s-ramp", turn_id="t-ramp", tool_name="terminal",
        args={"command": "pytest -q tests/test_case_2.py"}, tool_call_id="tdd-2",
    )
    assert third_test is not None and third_test["action"] == "block"

    # Real authorized non-scratch mutation transitions GUARDED -> CLEARED and restores full freedom.
    assert system.before_tool_call(
        session_id="s-ramp", turn_id="t-ramp", tool_name="patch",
        args={"path": "src/auth/token.py"}, tool_call_id="real-patch",
    ) is None
    system.observe_tool_call(
        session_id="s-ramp", turn_id="t-ramp", tool_name="patch",
        args={"path": "src/auth/token.py"}, tool_call_id="real-patch", status="ok", result="patched",
    )
    st_cleared = system.status(turn_id="t-ramp")
    assert st_cleared["guard_phase"] == "CLEARED"
    assert st_cleared["active_control"] is None
    assert system.before_tool_call(
        session_id="s-ramp", turn_id="t-ramp", tool_name="read_file",
        args={"path": "src/auth/session.py"}, tool_call_id="post-clear-read",
    ) is None


def test_resumed_exhausted_trusted_task_intent_blocks_immediately_at_12_across_rotation(
    system: NervousSystem, monkeypatch: pytest.MonkeyPatch
):
    intent = _FakeTaskIntent(
        actor_session_id="child-old",
        parent_session_id="parent-1",
        assignment_id="assign-rot-1",
        goal_text="Implement the multi-paragraph auth service refactor across modules.\n\n## Notes\nKeep interfaces deep.",
    )
    active = {("child-old", "parent-1"): intent}
    _install_fake_task_intent_host(monkeypatch, active)

    system.start_turn(
        user_message=intent.goal_text,
        session_id="child-old",
        parent_session_id="parent-1",
        turn_id="t-1",
        task_intent=intent,
    )
    for idx in range(12):
        system.observe_tool_call(
            session_id="child-old", turn_id="t-1", tool_name="read_file",
            args={"path": f"doc_{idx}.md"}, tool_call_id=f"rd-{idx}", status="ok", result="ok",
        )
    assert system.status(turn_id="t-1")["guard_phase"] == "GUARDED"
    system.finish_turn(turn_id="t-1", session_id="child-old")

    # Simulate compression segment rotation of TaskIntent from child-old -> child-new.
    active.pop(("child-old", "parent-1"))
    intent.actor_session_id = "child-new"
    active[("child-new", "parent-1")] = intent

    system.start_turn(
        user_message="Continue from compacted context.",
        session_id="child-new",
        parent_session_id="parent-1",
        turn_id="t-2",
        task_intent=intent,
    )
    st2 = system.status(turn_id="t-2")
    assert st2["task_intent_disposition"] == "trusted"
    assert st2["tool_actions"] == 12
    assert st2["guard_phase"] == "GUARDED"
    denial = system.before_tool_call(
        session_id="child-new", turn_id="t-2", tool_name="read_file",
        args={"path": "notes.md"}, tool_call_id="first-resumed-read",
    )
    assert denial is not None and denial["action"] == "block"


def test_rebind_session_mid_turn_retires_old_id_and_subsequent_human_turn_starts_clean(system: NervousSystem):
    tp_peer = _wire_provenance(
        session_id="seg-old",
        turn_id="turn-peer",
        principal_kind="peer_bridge",
        is_bot_author=True,
        bridge_intent="REPLY",
        safety_mode="worktree_auto_iterate",
        execution_posture="authorized_worktree_apply",
        authoritative_goal_text="Implement src/feature.py and run pytest",
    )
    system.start_turn(
        user_message="Peer report body mentioning reviews/findings.md",
        session_id="seg-old",
        turn_id="turn-peer",
        turn_provenance=tp_peer,
    )
    system.observe_tool_call(
        session_id="seg-old", turn_id="turn-peer", tool_name="write_file",
        args={"path": "src/feature.py"}, tool_call_id="w1", status="ok", result="ok",
    )

    # Reject invalid / conflicting rebinds.
    system.start_turn(user_message="Other session", session_id="seg-conflict", turn_id="turn-conflict")
    assert system.rebind_session("seg-old", "seg-conflict") is False
    assert system.rebind_session("", "seg-new") is False
    assert system.rebind_session("seg-old", "seg-old") is False
    system.finish_turn(turn_id="turn-conflict", session_id="seg-conflict")

    # Auto-rebind via previous_session_id on post-rotation hook call!
    tp_rotated = _wire_provenance(
        session_id="seg-new",
        previous_session_id="seg-old",
        turn_id="turn-peer",
        principal_kind="peer_bridge",
        is_bot_author=True,
        bridge_intent="REPLY",
        safety_mode="worktree_auto_iterate",
        execution_posture="authorized_worktree_apply",
        authoritative_goal_text="Implement src/feature.py and run pytest",
    )
    system.observe_tool_call(
        session_id="seg-new",
        turn_id="turn-peer",
        tool_name="terminal",
        args={"command": "pytest -q"},
        tool_call_id="t1",
        status="ok",
        result='{"exit_code": 0, "output": "3 passed in 0.02s", "error": null}',
        turn_provenance=tp_rotated,
    )

    # Old session ID is immediately retired; new session ID and turn_id-first lookup resolve cleanly.
    assert system.status(session_id="seg-old")["active"] is False
    st_rebound = system.status(session_id="seg-new")
    assert st_rebound["active"] is True
    assert st_rebound["turn_id"] == "turn-peer"
    assert st_rebound["relevant_mutation_attempts"] == 1
    assert st_rebound["verified_test_passes"] == 1
    assert system.completion_gate(
        session_id="seg-new", turn_id="turn-peer", coding=True,
        changed_paths=["src/feature.py"], turn_provenance=tp_rotated,
    ) is None
    system.finish_turn(session_id="seg-new", turn_id="turn-peer", assistant_response="Applied.")

    # Subsequent independent human turn on seg-new starts clean without inheriting peer posture/authority.
    tp_human = _wire_provenance(
        session_id="seg-new",
        turn_id="turn-human-next",
        principal_kind="human",
        is_bot_author=False,
        execution_posture="interactive_task",
    )
    system.start_turn(
        user_message="Summarize current status only; read-only inspection, do not modify files.",
        session_id="seg-new",
        turn_id="turn-human-next",
        turn_provenance=tp_human,
    )
    st_next = system.status(session_id="seg-new")
    assert st_next["turn_id"] == "turn-human-next"
    assert st_next["execution_posture"] == "interactive_task"
    assert st_next["change_required"] is False
    assert st_next["relevant_mutation_attempts"] == 0


def test_release_receipt_verified_eliminates_retest_while_ledger_never_self_authorizes(
    system: NervousSystem, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = tmp_path / "work"
    repo.mkdir()
    target = repo / "app.py"
    target.write_text("v = 2\n", encoding="utf-8")
    monkeypatch.chdir(repo)

    # 1. Host-attested release_receipt_verified=True satisfies completion_gate with 0 test runs & 0 synthetic passes.
    tp_release = _wire_provenance(
        session_id="s-rel",
        turn_id="t-rel",
        release_receipt_verified=True,
    )
    system.start_turn(
        user_message="Create release tag and run verification check before push",
        session_id="s-rel",
        turn_id="t-rel",
        turn_provenance=tp_release,
    )
    assert system.completion_gate(
        session_id="s-rel", turn_id="t-rel", coding=True,
        changed_paths=["app.py"], turn_provenance=tp_release,
    ) is None
    assert system.status(turn_id="t-rel")["verified_test_passes"] == 0

    # If mid-turn drift causes stop-gate turn_provenance to set release_receipt_verified=False, verification is required!
    tp_drifted = _wire_provenance(
        session_id="s-rel",
        turn_id="t-rel",
        release_receipt_verified=False,
    )
    nudge = system.completion_gate(
        session_id="s-rel", turn_id="t-rel", coding=True,
        changed_paths=["app.py"], turn_provenance=tp_drifted,
    )
    assert nudge is not None and nudge["action"] == "continue"
    system.finish_turn(session_id="s-rel", turn_id="t-rel")

    # 2. SessionProgressLedger with matching repo_tree_sha but verified_test_passes==0 NEVER self-authorizes release!
    goal = "Fix app.py and run regression tests"
    snap = ProgressSnapshot(goal_hash=nervous.ledger_goal_hash(goal), requested_paths=("app.py",))
    ledger = SessionProgressLedger()
    ledger.record(
        session_id="s-ledger",
        turn_id="t-prev",
        snapshot=snap,
        relevant_mutation_attempts=1,
        verified_test_passes=0,
        last_turn_outcome="TRANSPORT_ABORTED",
    )
    system.start_turn(user_message=goal, session_id="s-ledger", turn_id="t-retry")
    assert system.status(turn_id="t-retry")["release_receipt_verified"] is False
    gate = system.completion_gate(
        session_id="s-ledger", turn_id="t-retry", coding=True, changed_paths=["app.py"],
    )
    assert gate is not None and gate["action"] == "continue"
    assert "verification/test has not passed" in gate["message"]


def test_unsupervised_completion_gate_caps_nudges_at_two(system: NervousSystem):
    system.start_turn(user_message="Fix src/parser.py and run tests", session_id="s-cap", turn_id="t-cap")
    first = system.completion_gate(session_id="s-cap", turn_id="t-cap", coding=True, changed_paths=[])
    second = system.completion_gate(session_id="s-cap", turn_id="t-cap", coding=True, changed_paths=[])
    third = system.completion_gate(session_id="s-cap", turn_id="t-cap", coding=True, changed_paths=[])
    assert first is not None and first["action"] == "continue"
    assert second is not None and second["action"] == "continue"
    assert third is None
    assert system.status(turn_id="t-cap")["completion_nudges"] == 2
