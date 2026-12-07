"""End-to-end NervousSystem integration tests for disk-verified Git worktree progress."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path
from typing import Sequence

import pytest

from hermes_nerve import nervous, worktree_progress
from hermes_nerve.accounting_receipts import (
    ACCOUNTING_RECEIPT_SCHEMA,
    classify_operation_category,
)
from hermes_nerve.nervous import NervousSystem


def _no_inference():
    raise AssertionError("Remote inference must not run in deterministic worktree progress tests")


def _configure_isolated_env(monkeypatch: pytest.MonkeyPatch, root: Path) -> Path:
    events_path = root / "nervous-events.jsonl"
    monkeypatch.setenv("HERMES_HOME", str(root / "hermes_home"))
    monkeypatch.setenv("HERMES_NERVE_NERVOUS_EVENTS", str(events_path))
    monkeypatch.setenv("HERMES_NERVE_OUTCOMES", str(root / "outcomes.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_POLICY_MEMORY", str(root / "policy.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_EXPERIENCE", str(root / "experience.jsonl"))
    return events_path


def _git(cwd: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update({
        "GIT_AUTHOR_NAME": "Test Bot",
        "GIT_AUTHOR_EMAIL": "bot@example.com",
        "GIT_COMMITTER_NAME": "Test Bot",
        "GIT_COMMITTER_EMAIL": "bot@example.com",
        "GIT_TERMINAL_PROMPT": "0",
    })
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return proc.stdout.strip()


def _create_repo_and_worktree(root: Path, slug: str = "wt-sync") -> tuple[Path, Path]:
    primary = root / "primary"
    primary.mkdir(parents=True, exist_ok=True)
    _git(primary, "init", "-q", "-b", "main")
    (primary / "src").mkdir(exist_ok=True)
    (primary / "src" / "sync_mod.py").write_text("STATE = 0\n", encoding="utf-8")
    _git(primary, "add", "src/sync_mod.py")
    _git(primary, "commit", "-q", "-m", "initial")

    wt = root / ".worktrees" / slug
    wt.parent.mkdir(parents=True, exist_ok=True)
    _git(primary, "worktree", "add", "-q", "-b", f"feat/{slug}", str(wt), "main")
    return primary, wt


class _FakeTaskIntent:
    def __init__(self, *, actor_session_id: str, parent_session_id: str, assignment_id: str, goal_text: str) -> None:
        self.actor_session_id = actor_session_id
        self.parent_session_id = parent_session_id
        self.assignment_id = assignment_id
        self.goal_text = goal_text
        self.proposal_selection = None


def _install_fake_delegation_context(monkeypatch: pytest.MonkeyPatch, active_intent: _FakeTaskIntent) -> None:
    agent_pkg = types.ModuleType("agent")
    dc_mod = types.ModuleType("agent.delegation_context")

    def current_task_intent(session_id: str, parent_session_id: str):
        if session_id == active_intent.actor_session_id and parent_session_id == active_intent.parent_session_id:
            return active_intent
        return None

    dc_mod.current_task_intent = current_task_intent  # type: ignore[attr-defined]
    agent_pkg.delegation_context = dc_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agent", agent_pkg)
    monkeypatch.setitem(sys.modules, "agent.delegation_context", dc_mod)


def test_accounting_receipt_classification_for_verified_worktree_mutation():
    assert ACCOUNTING_RECEIPT_SCHEMA == "hermes-nerve-accounting-receipt/v1"
    assert (
        classify_operation_category(
            stage="post_tool",
            tool_name="terminal",
            args={"command": "git -C wt commit -m seal"},
            is_prerequisite_read=False,
            change_required=True,
            trusted_intent=False,
            requested_paths=(),
            verified_worktree_mutation=True,
        )
        == "relevant_mutation"
    )
    assert (
        classify_operation_category(
            stage="pre_tool",
            tool_name="terminal",
            args={"command": "git -C wt commit -m seal"},
            is_prerequisite_read=False,
            change_required=True,
            trusted_intent=False,
            requested_paths=(),
            verified_worktree_mutation=False,
        )
        == "read_or_inspect"
    )
    assert (
        classify_operation_category(
            stage="post_tool",
            tool_name="terminal",
            args={"command": "git -C wt commit -m seal"},
            is_prerequisite_read=False,
            change_required=False,
            trusted_intent=True,
            requested_paths=(),
            verified_worktree_mutation=True,
        )
        == "unrelated_mutation"
    )


def test_incident_2026_12_07_watchdog_seal_then_gate_only_never_stalls(monkeypatch: pytest.MonkeyPatch):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        events_path = _configure_isolated_env(monkeypatch, root)
        _primary, wt = _create_repo_and_worktree(root, "wt-hermes-sync-cutoff-2026-12-07")
        wt_win = str(wt).replace("/", "\\")

        with NervousSystem(engine_factory=_no_inference) as system:
            system.configure(
                enabled=True,
                admission_enabled=False,
                mode="correct_next",
                call_threshold=1.0,
                local_learning=False,
                policy_memory_enabled=False,
            )
            prompt = (
                f"Fix remaining upstream sync conflicts, update and seal the candidate in "
                f"{wt.as_posix()}, then run -GateOnly."
            )
            system.start_turn(user_message=prompt, session_id="s-inc", turn_id="t-inc")

            # Actions 1..7: read/search inspection, Action 8: baseline pytest pass
            for idx in range(1, 8):
                assert (
                    system.before_tool_call(
                        turn_id="t-inc",
                        session_id="s-inc",
                        tool_name="read_file",
                        args={"path": f"src/file_{idx}.py"},
                        tool_call_id=f"c-{idx}",
                    )
                    is None
                )
                system.observe_tool_call(
                    turn_id="t-inc",
                    session_id="s-inc",
                    tool_name="read_file",
                    args={"path": f"src/file_{idx}.py"},
                    tool_call_id=f"c-{idx}",
                    status="ok",
                    result="content",
                )

            assert (
                system.before_tool_call(
                    turn_id="t-inc",
                    session_id="s-inc",
                    tool_name="terminal",
                    args={"command": "pytest -q"},
                    tool_call_id="c-8",
                )
                is None
            )
            system.observe_tool_call(
                turn_id="t-inc",
                session_id="s-inc",
                tool_name="terminal",
                args={"command": "pytest -q"},
                tool_call_id="c-8",
                status="ok",
                result="4 passed in 0.12s",
                exit_code=0,
            )

            # Action 9: Watchdog -SealCandidate seals real commit in wt
            seal_cmd = (
                rf'pwsh -NoProfile -File "O:\scripts\daily-sync-watchdog.ps1" '
                rf'-SealCandidate -Worktree "{wt_win}"'
            )
            assert (
                system.before_tool_call(
                    turn_id="t-inc",
                    session_id="s-inc",
                    tool_name="terminal",
                    args={"command": seal_cmd},
                    tool_call_id="c-9",
                )
                is None
            )
            (wt / "src" / "sync_mod.py").write_text("STATE = 1\n", encoding="utf-8")
            _git(wt, "add", "src/sync_mod.py")
            sealed_sha = _git(wt, "commit", "-m", "seal candidate")
            _ = sealed_sha
            system.observe_tool_call(
                turn_id="t-inc",
                session_id="s-inc",
                tool_name="terminal",
                args={"command": seal_cmd},
                tool_call_id="c-9",
                status="ok",
                result="Candidate sealed.",
                exit_code=0,
            )

            # Actions 10..12: 3 more reads bringing tool_actions to 12 == _PROGRESS_CHALLENGE_AFTER
            for idx in range(10, 13):
                assert (
                    system.before_tool_call(
                        turn_id="t-inc",
                        session_id="s-inc",
                        tool_name="read_file",
                        args={"path": f"docs/check_{idx}.md"},
                        tool_call_id=f"c-{idx}",
                    )
                    is None
                )
                system.observe_tool_call(
                    turn_id="t-inc",
                    session_id="s-inc",
                    tool_name="read_file",
                    args={"path": f"docs/check_{idx}.md"},
                    tool_call_id=f"c-{idx}",
                    status="ok",
                    result="notes",
                )

            st = system.status(turn_id="t-inc")
            assert st["tool_actions"] == 12
            assert st["mutation_attempts"] == 1
            assert st["relevant_mutation_attempts"] == 1
            assert st["progress_challenge_issued"] is False
            assert st["active_control"] is None

            # Action 13: -GateOnly runs completely unblocked!
            gate_cmd = (
                rf'pwsh -NoProfile -File "O:\scripts\daily-sync-watchdog.ps1" '
                rf'-GateOnly -Worktree "{wt_win}"'
            )
            assert (
                system.before_tool_call(
                    turn_id="t-inc",
                    session_id="s-inc",
                    tool_name="terminal",
                    args={"command": gate_cmd},
                    tool_call_id="c-13",
                )
                is None
            )

            receipts = system.accounting_receipts(session_id="s-inc", turn_id="t-inc")
            seal_post = next(r for r in receipts if r["tool_call_id"] == "c-9" and r["stage"] == "post_tool")
            assert seal_post["operation_category"] == "relevant_mutation"
            assert seal_post["guard_disposition"] == "worktree_mutation_verified"
            assert system.drain(timeout=2.0)

        rows = [json.loads(ln) for ln in events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert any(r.get("kind") == "worktree_progress_verified" and r.get("turn_id") == "t-inc" for r in rows)


def test_action_12_verified_worktree_commit_increments_before_stall_check(monkeypatch: pytest.MonkeyPatch):
    """Advisory 2: verified transition on exact action #12 must prevent progress_stall_replan."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _configure_isolated_env(monkeypatch, root)
        _primary, wt = _create_repo_and_worktree(root, "wt-twelve")

        with NervousSystem(engine_factory=_no_inference) as system:
            system.configure(
                enabled=True,
                admission_enabled=False,
                mode="correct_next",
                call_threshold=1.0,
                local_learning=False,
                policy_memory_enabled=False,
            )
            system.start_turn(
                user_message=f"Fix conflicts and commit in {wt.as_posix()}.",
                session_id="s-12",
                turn_id="t-12",
            )
            for idx in range(1, 12):
                system.observe_tool_call(
                    turn_id="t-12",
                    session_id="s-12",
                    tool_name="read_file",
                    args={"path": f"src/r{idx}.py"},
                    tool_call_id=f"r-{idx}",
                    status="ok",
                    result="ok",
                )
            assert system.status(turn_id="t-12")["tool_actions"] == 11

            cmd = f'git -C "{wt}" commit -m "twelfth action"'
            assert system.before_tool_call(
                turn_id="t-12", session_id="s-12", tool_name="terminal", args={"command": cmd}, tool_call_id="c-12"
            ) is None
            (wt / "src" / "sync_mod.py").write_text("STATE = 12\n", encoding="utf-8")
            _git(wt, "add", "src/sync_mod.py")
            _git(wt, "commit", "-q", "-m", "twelfth")
            system.observe_tool_call(
                turn_id="t-12",
                session_id="s-12",
                tool_name="terminal",
                args={"command": cmd},
                tool_call_id="c-12",
                status="ok",
                result="committed",
                exit_code=0,
            )
            st = system.status(turn_id="t-12")
            assert st["tool_actions"] == 12
            assert st["relevant_mutation_attempts"] == 1
            assert st["progress_challenge_issued"] is False
            assert st["active_control"] is None


def test_active_stall_deferred_clearance_spoofed_stdout_and_retry_cap(monkeypatch: pytest.MonkeyPatch):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        events_path = _configure_isolated_env(monkeypatch, root)
        _primary, wt = _create_repo_and_worktree(root, "wt-stall")

        with NervousSystem(engine_factory=_no_inference) as system:
            system.configure(
                enabled=True,
                admission_enabled=False,
                mode="correct_next",
                call_threshold=1.0,
                local_learning=False,
                policy_memory_enabled=False,
            )
            system.start_turn(
                user_message=f"Fix sync conflicts and seal {wt.as_posix()}.",
                session_id="s-st",
                turn_id="t-st",
            )
            for idx in range(12):
                system.observe_tool_call(
                    turn_id="t-st",
                    session_id="s-st",
                    tool_name="read_file",
                    args={"path": f"doc_{idx}.txt"},
                    tool_call_id=f"rd-{idx}",
                    status="ok",
                    result="x",
                )
            assert system.status(turn_id="t-st")["active_control"]["source"] == "local-progress-stall"

            # 4 consecutive unverified attempts under stall:
            # 1) --allow-empty commit
            c1 = f'git -C "{wt}" commit --allow-empty -m "empty"'
            assert system.before_tool_call(
                turn_id="t-st", session_id="s-st", tool_name="terminal", args={"command": c1}, tool_call_id="u-1"
            ) is None
            # Crucial invariant: before_tool_call MUST NOT clear active_control pre-tool!
            assert system.status(turn_id="t-st")["active_control"]["source"] == "local-progress-stall"
            _git(wt, "commit", "-q", "--allow-empty", "-m", "empty")
            system.observe_tool_call(
                turn_id="t-st",
                session_id="s-st",
                tool_name="terminal",
                args={"command": c1},
                tool_call_id="u-1",
                status="ok",
                result="[feat/wt-stall abcdef0] empty",
                exit_code=0,
            )
            assert system.status(turn_id="t-st")["active_control"]["source"] == "local-progress-stall"
            # Read/GateOnly remains blocked
            blocked_read = system.before_tool_call(
                turn_id="t-st",
                session_id="s-st",
                tool_name="read_file",
                args={"path": "still_blocked.py"},
                tool_call_id="blk-read",
            )
            assert blocked_read is not None and blocked_read["action"] == "block"

            # 2) Spoofed stdout with non-zero JSON envelope exit_code
            c2 = f'git -C "{wt}" commit -m "spoof"'
            assert system.before_tool_call(
                turn_id="t-st", session_id="s-st", tool_name="terminal", args={"command": c2}, tool_call_id="u-2"
            ) is None
            system.observe_tool_call(
                turn_id="t-st",
                session_id="s-st",
                tool_name="terminal",
                args={"command": c2},
                tool_call_id="u-2",
                status="ok",
                result=json.dumps({"exit_code": 1, "output": "04c3fe30e2fa80b03447de09ff2ef2c1780dce21"}),
            )
            assert system.status(turn_id="t-st")["active_control"]["source"] == "local-progress-stall"

            # 3) No-op git add
            c3 = f'git -C "{wt}" add src/sync_mod.py'
            assert system.before_tool_call(
                turn_id="t-st", session_id="s-st", tool_name="terminal", args={"command": c3}, tool_call_id="u-3"
            ) is None
            system.observe_tool_call(
                turn_id="t-st",
                session_id="s-st",
                tool_name="terminal",
                args={"command": c3},
                tool_call_id="u-3",
                status="ok",
                result="",
                exit_code=0,
            )

            # 4) Scratch-only git add
            c4 = f'git -C "{wt}" add repro.py'
            assert system.before_tool_call(
                turn_id="t-st", session_id="s-st", tool_name="terminal", args={"command": c4}, tool_call_id="u-4"
            ) is None
            (wt / "repro.py").write_text("x = 1\n", encoding="utf-8")
            _git(wt, "add", "repro.py")
            system.observe_tool_call(
                turn_id="t-st",
                session_id="s-st",
                tool_name="terminal",
                args={"command": c4},
                tool_call_id="u-4",
                status="ok",
                result="",
                exit_code=0,
            )
            assert system.status(turn_id="t-st")["active_control"]["source"] == "local-progress-stall"

            # 5th unverified candidate under same stall exceeds cap (4) -> BLOCKED!
            fifth_verdict = system.before_tool_call(
                turn_id="t-st",
                session_id="s-st",
                tool_name="terminal",
                args={"command": c3},
                tool_call_id="u-5",
            )
            assert fifth_verdict is not None and fifth_verdict["action"] == "block"

            # Second turn: verify genuine candidate under stall clears active_control post-tool!
            system.start_turn(
                user_message=f"Fix sync conflicts and seal {wt.as_posix()}.",
                session_id="s-clear",
                turn_id="t-clear",
            )
            for idx in range(12):
                system.observe_tool_call(
                    turn_id="t-clear",
                    session_id="s-clear",
                    tool_name="read_file",
                    args={"path": f"doc_{idx}.txt"},
                    tool_call_id=f"rc-{idx}",
                    status="ok",
                    result="x",
                )
            assert system.status(turn_id="t-clear")["active_control"]["source"] == "local-progress-stall"

            seal_cmd = f'git -C "{wt}" commit -m "real fix"'
            assert system.before_tool_call(
                turn_id="t-clear",
                session_id="s-clear",
                tool_name="terminal",
                args={"command": seal_cmd},
                tool_call_id="real-1",
            ) is None
            assert system.status(turn_id="t-clear")["active_control"]["source"] == "local-progress-stall"

            (wt / "src" / "sync_mod.py").write_text("STATE = 42\n", encoding="utf-8")
            _git(wt, "add", "src/sync_mod.py")
            _git(wt, "commit", "-q", "-m", "real fix")
            system.observe_tool_call(
                turn_id="t-clear",
                session_id="s-clear",
                tool_name="terminal",
                args={"command": seal_cmd},
                tool_call_id="real-1",
                status="ok",
                result="sealed",
                exit_code=0,
            )

            assert system.status(turn_id="t-clear")["active_control"] is None
            assert system.report()["metrics"].get("controls_followed", 0) >= 1
            # Subsequent read / GateOnly is now unblocked!
            assert (
                system.before_tool_call(
                    turn_id="t-clear",
                    session_id="s-clear",
                    tool_name="read_file",
                    args={"path": "after_clear.py"},
                    tool_call_id="after-1",
                )
                is None
            )

            clear_receipts = system.accounting_receipts(session_id="s-clear", turn_id="t-clear")
            pre_r = next(r for r in clear_receipts if r["tool_call_id"] == "real-1" and r["stage"] == "pre_tool")
            post_r = next(r for r in clear_receipts if r["tool_call_id"] == "real-1" and r["stage"] == "post_tool")
            assert pre_r["guard_disposition"] == "worktree_mutation_candidate_under_stall"
            assert post_r["guard_disposition"] == "worktree_mutation_verified"
            assert post_r["operation_category"] == "relevant_mutation"
            assert system.drain(timeout=2.0)

        rows = [json.loads(ln) for ln in events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert any(
            r.get("kind") == "control_lifecycle"
            and r.get("turn_id") == "t-clear"
            and r.get("stage") == "next_action"
            and r.get("challenge_disposition") == "followed"
            for r in rows
        )


def test_trusted_turn_with_reserve_prerequisite_read_does_not_bypass_worktree_candidate_cap(
    monkeypatch: pytest.MonkeyPatch,
):
    """Advisory 1: worktree_snapshot must be captured before prerequisite_read eligibility."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _configure_isolated_env(monkeypatch, root)
        _primary, wt = _create_repo_and_worktree(root, "wt-trusted-prereq")

        goal = f"Fix conflicts and commit in {wt.as_posix()}."
        intent = _FakeTaskIntent(
            actor_session_id="child-sess",
            parent_session_id="parent-sess",
            assignment_id="assign-prereq-1",
            goal_text=goal,
        )
        _install_fake_delegation_context(monkeypatch, intent)

        reserve_calls: list[tuple[str, str]] = []

        def spy_reserve(*, session_id: str, assignment_id: str, tool_call_id: str, tool_name: str) -> str:
            reserve_calls.append((tool_call_id, tool_name))
            return "reserved"

        with NervousSystem(engine_factory=_no_inference) as system:
            system.configure(
                enabled=True,
                admission_enabled=False,
                mode="correct_next",
                call_threshold=1.0,
                local_learning=False,
                policy_memory_enabled=False,
            )
            system.start_turn(
                user_message=goal,
                session_id="child-sess",
                parent_session_id="parent-sess",
                turn_id="t-tp",
                task_intent=intent,
            )
            assert system.status(turn_id="t-tp")["task_intent_disposition"] == "trusted"

            for idx in range(12):
                system.observe_tool_call(
                    turn_id="t-tp",
                    session_id="child-sess",
                    tool_name="read_file",
                    args={"path": f"p_{idx}.md"},
                    tool_call_id=f"r-{idx}",
                    status="ok",
                    result="ok",
                )
            assert system.status(turn_id="t-tp")["active_control"]["source"] == "local-progress-stall"

            # Authorized worktree candidate MUST NOT invoke reserve_prerequisite_read!
            wt_cmd = f'git -C "{wt}" add src/sync_mod.py'
            for attempt in range(4):
                verdict = system.before_tool_call(
                    turn_id="t-tp",
                    session_id="child-sess",
                    tool_name="terminal",
                    args={"command": wt_cmd},
                    tool_call_id=f"wt-cand-{attempt}",
                    reserve_prerequisite_read=spy_reserve,
                )
                assert verdict is None
                system.observe_tool_call(
                    turn_id="t-tp",
                    session_id="child-sess",
                    tool_name="terminal",
                    args={"command": wt_cmd},
                    tool_call_id=f"wt-cand-{attempt}",
                    status="ok",
                    result="",
                    exit_code=0,
                )
            assert reserve_calls == []

            # 5th unverified worktree candidate is blocked (proving cap wasn't bypassed via prerequisite_admitted)
            fifth = system.before_tool_call(
                turn_id="t-tp",
                session_id="child-sess",
                tool_name="terminal",
                args={"command": wt_cmd},
                tool_call_id="wt-cand-4",
                reserve_prerequisite_read=spy_reserve,
            )
            assert fifth is not None and fifth["action"] == "block"
            assert reserve_calls == []

            # Meanwhile, an actual read_file call on the same stalled trusted turn STILL reserves prerequisite read!
            read_verdict = system.before_tool_call(
                turn_id="t-tp",
                session_id="child-sess",
                tool_name="read_file",
                args={"path": "rules/AGENTS.md"},
                tool_call_id="prereq-read-1",
                reserve_prerequisite_read=spy_reserve,
            )
            assert read_verdict is None
            assert reserve_calls == [("prereq-read-1", "read_file")]


def test_git_probes_execute_strictly_outside_nervous_lock(monkeypatch: pytest.MonkeyPatch):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _configure_isolated_env(monkeypatch, root)
        _primary, wt = _create_repo_and_worktree(root, "wt-lock")

        real_runner = worktree_progress._run_git_readonly
        lock_free_observations: list[bool] = []

        with NervousSystem(engine_factory=_no_inference) as system:
            system.configure(
                enabled=True,
                admission_enabled=False,
                mode="correct_next",
                call_threshold=1.0,
                local_learning=False,
                policy_memory_enabled=False,
            )

            def checking_runner(argv: Sequence[str], timeout_s: float) -> tuple[int, bytes]:
                acquired_from_other_thread = [False]

                def probe_lock() -> None:
                    got = system._lock.acquire(blocking=False)
                    if got:
                        acquired_from_other_thread[0] = True
                        system._lock.release()

                t = threading.Thread(target=probe_lock)
                t.start()
                t.join(timeout=1.0)
                lock_free_observations.append(acquired_from_other_thread[0])
                return real_runner(argv, timeout_s)

            monkeypatch.setattr(worktree_progress, "_run_git_readonly", checking_runner)

            system.start_turn(
                user_message=f"Update and commit in {wt.as_posix()}.",
                session_id="s-lk",
                turn_id="t-lk",
            )
            cmd = f'git -C "{wt}" commit -m "lock check"'
            assert system.before_tool_call(
                turn_id="t-lk", session_id="s-lk", tool_name="terminal", args={"command": cmd}, tool_call_id="lk-1"
            ) is None
            (wt / "src" / "sync_mod.py").write_text("STATE = 7\n", encoding="utf-8")
            _git(wt, "add", "src/sync_mod.py")
            _git(wt, "commit", "-q", "-m", "lock check")
            system.observe_tool_call(
                turn_id="t-lk",
                session_id="s-lk",
                tool_name="terminal",
                args={"command": cmd},
                tool_call_id="lk-1",
                status="ok",
                result="ok",
                exit_code=0,
            )

            assert len(lock_free_observations) >= 4
            assert all(lock_free_observations), "system._lock was held during a Git subprocess probe!"


def test_completion_gate_and_pre_verify_no_edits_accept_verified_worktree_paths(
    monkeypatch: pytest.MonkeyPatch,
):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _configure_isolated_env(monkeypatch, root)
        _primary, wt = _create_repo_and_worktree(root, "wt-comp")

        goal = "Create src/deliverable.py and run pytest to verify it."
        intent = _FakeTaskIntent(
            actor_session_id="sess-comp",
            parent_session_id="parent-comp",
            assignment_id="assign-comp-1",
            goal_text=goal,
        )
        _install_fake_delegation_context(monkeypatch, intent)

        with NervousSystem(engine_factory=_no_inference) as system:
            monkeypatch.setattr(nervous, "_default", system)
            system.configure(
                enabled=True,
                admission_enabled=False,
                mode="correct_next",
                call_threshold=1.0,
                local_learning=False,
                policy_memory_enabled=False,
            )
            system.start_turn(
                user_message=goal,
                session_id="sess-comp",
                parent_session_id="parent-comp",
                turn_id="t-comp",
                task_intent=intent,
            )

            # Before any mutation -> no_relevant_mutation
            gate0 = system.completion_gate(turn_id="t-comp", coding=True, changed_paths=[])
            assert gate0 is not None and "no task-relevant mutation" in gate0["message"]

            # Commit src/deliverable.py exclusively through terminal git in linked worktree (changed_paths=[])
            commit_cmd = f'git -C "{wt}" commit -m "add deliverable"'
            assert system.before_tool_call(
                turn_id="t-comp",
                session_id="sess-comp",
                tool_name="terminal",
                args={"command": commit_cmd},
                tool_call_id="c-deliv",
            ) is None
            deliverable = wt / "src" / "deliverable.py"
            deliverable.write_text("DELIVERED = True\n", encoding="utf-8")
            _git(wt, "add", "src/deliverable.py")
            _git(wt, "commit", "-q", "-m", "add deliverable")
            system.observe_tool_call(
                turn_id="t-comp",
                session_id="sess-comp",
                tool_name="terminal",
                args={"command": commit_cmd},
                tool_call_id="c-deliv",
                status="ok",
                result="ok",
                exit_code=0,
            )

            # Persistence & required_outputs are now satisfied, but verification_required still blocks!
            gate_missing_test = system.completion_gate(turn_id="t-comp", coding=True, changed_paths=[])
            assert gate_missing_test is not None
            assert "verification/test has not passed" in gate_missing_test["message"]

            # Record passing pytest run
            system.observe_tool_call(
                turn_id="t-comp",
                session_id="sess-comp",
                tool_name="terminal",
                args={"command": "pytest -q"},
                tool_call_id="c-test",
                status="ok",
                result="1 passed in 0.05s",
                exit_code=0,
            )

            # Both completion_gate(changed_paths=[]) and pre_verify_no_edits now allow completion!
            assert system.completion_gate(turn_id="t-comp", coding=True, changed_paths=[]) is None
            assert nervous.pre_verify_no_edits(assignment_id="assign-comp-1", session_id="sess-comp") is None


def test_repeated_temporary_directory_context_manager_lifecycle_clean(monkeypatch: pytest.MonkeyPatch):
    assert (
        nervous._PROGRESS_CHALLENGE_AFTER,
        nervous._PROGRESS_BLOCK_AFTER,
        nervous._MAX_EXEMPT_BOOT_SKILL_ACTIONS,
        nervous._MAX_BASELINE_TESTS_UNDER_STALL,
    ) == (12, 16, 16, 2)

    for i in range(4):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _configure_isolated_env(monkeypatch, root)
            _primary, wt = _create_repo_and_worktree(root, f"wt-loop-{i}")
            with NervousSystem(engine_factory=_no_inference) as system:
                system.configure(
                    enabled=True,
                    admission_enabled=False,
                    mode="correct_next",
                    call_threshold=1.0,
                    local_learning=False,
                    policy_memory_enabled=False,
                )
                system.start_turn(
                    user_message=f"Update {wt.as_posix()} iteration {i}.",
                    session_id=f"s-loop-{i}",
                    turn_id=f"t-loop-{i}",
                )
                cmd = f'git -C "{wt}" add src/sync_mod.py'
                assert system.before_tool_call(
                    turn_id=f"t-loop-{i}",
                    session_id=f"s-loop-{i}",
                    tool_name="terminal",
                    args={"command": cmd},
                    tool_call_id=f"call-{i}",
                ) is None
                (wt / "src" / "sync_mod.py").write_text(f"STATE = {i + 1}\n", encoding="utf-8")
                _git(wt, "add", "src/sync_mod.py")
                system.observe_tool_call(
                    turn_id=f"t-loop-{i}",
                    session_id=f"s-loop-{i}",
                    tool_name="terminal",
                    args={"command": cmd},
                    tool_call_id=f"call-{i}",
                    status="ok",
                    result="ok",
                    exit_code=0,
                )
                system.finish_turn(turn_id=f"t-loop-{i}", session_id=f"s-loop-{i}")
                assert system.drain(timeout=2.0)
            assert not system._abandoned_io_workers
