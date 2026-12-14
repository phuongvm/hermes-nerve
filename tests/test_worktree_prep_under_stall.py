"""Regression & negative tests for dedicated worktree preparation under Nerve progress stall."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from hermes_nerve.nervous import NervousSystem


def _no_inference():
    raise AssertionError("Remote inference must not run in deterministic worktree prep tests")


def _configure_isolated_env(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setenv("HERMES_HOME", str(root / "hermes_home"))
    monkeypatch.setenv("HERMES_NERVE_NERVOUS_EVENTS", str(root / "nervous-events.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_OUTCOMES", str(root / "outcomes.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_POLICY_MEMORY", str(root / "policy.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_EXPERIENCE", str(root / "experience.jsonl"))


def _trigger_stall(system: NervousSystem, *, session_id: str, turn_id: str, goal: str) -> None:
    system.start_turn(user_message=goal, session_id=session_id, turn_id=turn_id)
    for idx in range(12):
        system.observe_tool_call(
            turn_id=turn_id,
            session_id=session_id,
            tool_name="read_file",
            args={"path": f"file_{idx}.js"},
            tool_call_id=f"r-{idx}",
            status="ok",
            result="ok",
        )
    status = system.status(turn_id=turn_id)
    assert status["active_control"] is not None
    assert status["active_control"]["source"] == "local-progress-stall"


def test_legitimate_dedicated_worktree_add_allowed_without_clearing_stall(monkeypatch: pytest.MonkeyPatch):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _configure_isolated_env(monkeypatch, root)
        sid = "local-d612541f977611b91f492f277979a6b15aa77a63288f31af22e4ee026f147953"
        tid = "t-wt-prep"
        goal = "Fix systemone test warnings in open-sse/handlers/systemoneCore.js inside a dedicated worktree."
        cmd = (
            "git -C O:/workspaces/oss/9router worktree add -b fix/systemone-test-warnings "
            "O:/workspaces/.worktrees/wt-9router-systemone-warnings "
            "6617c791a5bf61f36f8492664f90ebf6feb0d2f1"
        )

        with NervousSystem(engine_factory=_no_inference) as system:
            system.configure(
                enabled=True,
                admission_enabled=False,
                mode="correct_next",
                call_threshold=1.0,
                local_learning=False,
                policy_memory_enabled=False,
            )
            _trigger_stall(system, session_id=sid, turn_id=tid, goal=goal)

            verdict = system.before_tool_call(
                turn_id=tid,
                session_id=sid,
                tool_name="terminal",
                args={"command": cmd},
                tool_call_id="wt-prep-1",
            )
            assert verdict is None

            # Observe successful worktree creation: must NOT count as implementation or clear stall!
            system.observe_tool_call(
                turn_id=tid,
                session_id=sid,
                tool_name="terminal",
                args={"command": cmd},
                tool_call_id="wt-prep-1",
                status="ok",
                result="Preparing worktree (new branch 'fix/systemone-test-warnings')",
                exit_code=0,
            )

            st = system.status(turn_id=tid)
            assert st["active_control"] is not None
            assert st["active_control"]["source"] == "local-progress-stall"
            receipts = system.accounting_receipts(session_id=sid, turn_id=tid)
            pre = next(r for r in receipts if r["tool_call_id"] == "wt-prep-1" and r["stage"] == "pre_tool")
            post = next(r for r in receipts if r["tool_call_id"] == "wt-prep-1" and r["stage"] == "post_tool")
            assert pre["guard_disposition"] == "worktree_prep_under_stall"
            assert post["counters"]["mutation_attempts"] == 0
            assert post["counters"]["relevant_mutation_attempts"] == 0
            assert post["counters"]["successful_relevant_mutations"] == 0

            # Read loops after worktree prep remain blocked while stall is active.
            read_verdict = system.before_tool_call(
                turn_id=tid,
                session_id=sid,
                tool_name="read_file",
                args={"path": "open-sse/handlers/systemoneCore.js"},
                tool_call_id="read-after-prep",
            )
            assert read_verdict is not None and read_verdict["action"] == "block"

            # Repeating the exact same worktree add command is blocked (no retry spam).
            repeat_verdict = system.before_tool_call(
                turn_id=tid,
                session_id=sid,
                tool_name="terminal",
                args={"command": cmd},
                tool_call_id="wt-prep-repeat",
            )
            assert repeat_verdict is not None and repeat_verdict["action"] == "block"

            # Scratch writes under the worktree do NOT clear the stall guard.
            scratch_verdict = system.before_tool_call(
                turn_id=tid,
                session_id=sid,
                tool_name="write_file",
                args={
                    "path": "O:/workspaces/.worktrees/wt-9router-systemone-warnings/repro.py",
                    "content": "print(1)\n",
                },
                tool_call_id="scratch-1",
            )
            assert scratch_verdict is None
            system.observe_tool_call(
                turn_id=tid,
                session_id=sid,
                tool_name="write_file",
                args={
                    "path": "O:/workspaces/.worktrees/wt-9router-systemone-warnings/repro.py",
                    "content": "print(1)\n",
                },
                tool_call_id="scratch-1",
                status="ok",
                result="written",
            )
            assert system.status(turn_id=tid)["active_control"]["source"] == "local-progress-stall"

            # Actual implementation inside the worktree clears the stall guard!
            edit_verdict = system.before_tool_call(
                turn_id=tid,
                session_id=sid,
                tool_name="edit_file",
                args={"path": "O:/workspaces/.worktrees/wt-9router-systemone-warnings/open-sse/handlers/systemoneCore.js"},
                tool_call_id="real-edit-1",
            )
            assert edit_verdict is None
            assert system.status(turn_id=tid)["active_control"] is None
            assert system.drain(timeout=2.0)


@pytest.mark.parametrize(
    "bad_cmd",
    [
        # Preparation is never a forced branch update or a shell wrapper.
        "git -C O:/workspaces/oss/9router worktree add -B main O:/workspaces/.worktrees/wt-ok HEAD",
        "git -C O:/workspaces/oss/9router worktree add --force --detach O:/workspaces/.worktrees/wt-ok HEAD",
        "git -C O:/workspaces/oss/9router worktree add -b fix/x O:/other/.worktrees/wt-ok HEAD",
        "git -C O:/workspaces/oss/9router worktree add -b fix/x O:/workspaces/.worktrees/demo HEAD",
        "git -C O:/other/9router worktree add -b fix/x O:/workspaces/.worktrees/wt-ok HEAD",
        "git -C O:/workspaces/oss/9router worktree add -b fix/x O:/workspaces/.worktrees/wt-ok --force",
        "git -C O:/workspaces/oss/9router worktree add -b fix/x O:/workspaces/.worktrees/wt-ok HEAD &",
        # Unrelated non-.worktrees path
        "git -C O:/workspaces/oss/9router worktree add -b fix/x O:/workspaces/oss/9router-copy HEAD",
        # Primary checkout path
        "git -C O:/workspaces/oss/9router worktree add -b fix/x O:/workspaces/oss/9router HEAD",
        # Path traversal escaping .worktrees
        "git -C O:/workspaces/oss/9router worktree add -b fix/x O:/workspaces/.worktrees/wt-ok/../../oss/9router HEAD",
        "git -C O:/workspaces/oss/9router worktree add -b fix/x ../.worktrees/wt-evil HEAD",
        # Scratch directory under .worktrees
        "git -C O:/workspaces/oss/9router worktree add -b fix/x O:/workspaces/.worktrees/tmp/wt-evil HEAD",
        # Command chaining / injection
        "git -C O:/workspaces/oss/9router worktree add -b fix/x O:/workspaces/.worktrees/wt-ok HEAD && cat O:/workspaces/secret.txt",
        "git -C O:/workspaces/oss/9router worktree add -b fix/x O:/workspaces/.worktrees/wt-ok HEAD; ls",
        "echo hi && git -C O:/workspaces/oss/9router worktree add -b fix/x O:/workspaces/.worktrees/wt-ok HEAD",
        # Non-add worktree subcommands
        "git -C O:/workspaces/oss/9router worktree remove O:/workspaces/.worktrees/wt-ok",
        "git -C O:/workspaces/oss/9router worktree prune",
        # Dangerous git config flag
        "git -c core.fsmonitor=evil -C O:/workspaces/oss/9router worktree add -b fix/x O:/workspaces/.worktrees/wt-ok HEAD",
    ],
)
def test_negative_worktree_commands_remain_blocked_under_stall(monkeypatch: pytest.MonkeyPatch, bad_cmd: str):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _configure_isolated_env(monkeypatch, root)
        sid = "s-neg"
        tid = "t-neg"
        goal = "Fix open-sse/handlers/systemoneCore.js."
        with NervousSystem(engine_factory=_no_inference) as system:
            system.configure(
                enabled=True,
                admission_enabled=False,
                mode="correct_next",
                call_threshold=1.0,
                local_learning=False,
                policy_memory_enabled=False,
            )
            _trigger_stall(system, session_id=sid, turn_id=tid, goal=goal)
            verdict = system.before_tool_call(
                turn_id=tid,
                session_id=sid,
                tool_name="terminal",
                args={"command": bad_cmd},
                tool_call_id="bad-1",
            )
            assert verdict is not None and verdict["action"] == "block"
            assert system.drain(timeout=2.0)


def test_redirection_never_matches_worktree_prep_and_never_clears_stall(monkeypatch: pytest.MonkeyPatch):
    from hermes_nerve.worktree_progress import is_dedicated_worktree_prep_command

    cmd = "git -C O:/workspaces/oss/9router worktree add -b fix/x O:/workspaces/.worktrees/wt-ok HEAD > out.txt"
    assert not is_dedicated_worktree_prep_command(cmd)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _configure_isolated_env(monkeypatch, root)
        sid = "s-redir"
        tid = "t-redir"
        goal = "Fix open-sse/handlers/systemoneCore.js."
        with NervousSystem(engine_factory=_no_inference) as system:
            system.configure(
                enabled=True,
                admission_enabled=False,
                mode="correct_next",
                call_threshold=1.0,
                local_learning=False,
                policy_memory_enabled=False,
            )
            _trigger_stall(system, session_id=sid, turn_id=tid, goal=goal)
            system.before_tool_call(
                turn_id=tid,
                session_id=sid,
                tool_name="terminal",
                args={"command": cmd},
                tool_call_id="redir-1",
            )
            assert system.status(turn_id=tid)["active_control"]["source"] == "local-progress-stall"
            receipts = system.accounting_receipts(session_id=sid, turn_id=tid)
            pre = next(r for r in receipts if r["tool_call_id"] == "redir-1" and r["stage"] == "pre_tool")
            assert pre["guard_disposition"] != "worktree_prep_under_stall"
            assert system.drain(timeout=2.0)


def test_worktree_prep_cap_blocks_third_distinct_attempt(monkeypatch: pytest.MonkeyPatch):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _configure_isolated_env(monkeypatch, root)
        sid = "s-cap"
        tid = "t-cap"
        goal = "Fix open-sse/handlers/systemoneCore.js."
        with NervousSystem(engine_factory=_no_inference) as system:
            system.configure(
                enabled=True,
                admission_enabled=False,
                mode="correct_next",
                call_threshold=1.0,
                local_learning=False,
                policy_memory_enabled=False,
            )
            _trigger_stall(system, session_id=sid, turn_id=tid, goal=goal)
            for idx in (1, 2):
                cmd = f"git -C O:/workspaces/oss/9router worktree add -b fix/wt-{idx} O:/workspaces/.worktrees/wt-{idx} HEAD"
                assert system.before_tool_call(
                    turn_id=tid, session_id=sid, tool_name="terminal", args={"command": cmd}, tool_call_id=f"prep-{idx}"
                ) is None
            third = system.before_tool_call(
                turn_id=tid,
                session_id=sid,
                tool_name="terminal",
                args={"command": "git -C O:/workspaces/oss/9router worktree add -b fix/wt-3 O:/workspaces/.worktrees/wt-3 HEAD"},
                tool_call_id="prep-3",
            )
            assert third is not None and third["action"] == "block"
            assert system.drain(timeout=2.0)


def test_explicit_authorized_worktree_rejects_mismatched_worktree_prep(monkeypatch: pytest.MonkeyPatch):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _configure_isolated_env(monkeypatch, root)
        sid = "s-auth"
        tid = "t-auth"
        goal = "Fix open-sse/handlers/systemoneCore.js strictly in O:/workspaces/.worktrees/wt-allowed."
        with NervousSystem(engine_factory=_no_inference) as system:
            system.configure(
                enabled=True,
                admission_enabled=False,
                mode="correct_next",
                call_threshold=1.0,
                local_learning=False,
                policy_memory_enabled=False,
            )
            _trigger_stall(system, session_id=sid, turn_id=tid, goal=goal)
            mismatch_cmd = (
                "git -C O:/workspaces/oss/9router worktree add -b fix/other "
                "O:/workspaces/.worktrees/wt-other HEAD"
            )
            verdict = system.before_tool_call(
                turn_id=tid,
                session_id=sid,
                tool_name="terminal",
                args={"command": mismatch_cmd},
                tool_call_id="mismatch-1",
            )
            assert verdict is not None and verdict["action"] == "block"
            assert system.drain(timeout=2.0)
