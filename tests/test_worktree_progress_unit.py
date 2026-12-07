"""Unit and adversarial security tests for disk-verified Git worktree progress accounting."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import pytest

from hermes_nerve.worktree_progress import (
    WorktreeSnapshot,
    WorktreeTransition,
    capture_worktree_baseline,
    extract_worktree_targets,
    terminal_command_succeeded,
    verify_worktree_transition,
)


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


def _init_primary_and_worktree(base: Path) -> tuple[Path, Path]:
    primary = base / "primary-repo"
    primary.mkdir(parents=True)
    _git(primary, "init", "-q", "-b", "main")
    (primary / "src").mkdir()
    (primary / "src" / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(primary, "add", "src/app.py")
    _git(primary, "commit", "-q", "-m", "initial")

    wt = base / ".worktrees" / "wt-alpha"
    wt.parent.mkdir(parents=True, exist_ok=True)
    _git(primary, "worktree", "add", "-q", "-b", "feat/alpha", str(wt), "main")
    return primary, wt


def _create_dir_alias(link_path: Path, target_dir: Path) -> None:
    if os.name == "nt":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_dir)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return
    os.symlink(str(target_dir), str(link_path), target_is_directory=True)


def test_extract_worktree_targets_excludes_negated_primary_and_keeps_named_worktree():
    prompt = (
        "Do not modify O:/workspaces/oss/hermes-agent; "
        "fix conflicts and seal O:/workspaces/.worktrees/wt-hermes-sync-cutoff-2026-12-07"
    )
    targets = extract_worktree_targets(prompt)
    assert targets == ("O:/workspaces/.worktrees/wt-hermes-sync-cutoff-2026-12-07",)

    win_prompt = (
        r"Fix conflicts in O:\workspaces\.worktrees\wt-sync "
        r"without modifying O:\workspaces\oss\hermes-nerve or O:\workspaces\oss\crew."
    )
    assert extract_worktree_targets(win_prompt) == ("O:/workspaces/.worktrees/wt-sync",)

    # Quoted examples, harness payloads, and plain relative file prompts extract no worktree root.
    assert extract_worktree_targets('Explain the example "seal O:/workspaces/.worktrees/wt-fake".') == ()
    assert extract_worktree_targets("PAPERCLIP_TASK_ID=123 seal O:/workspaces/.worktrees/wt-fake") == ()
    assert extract_worktree_targets("Fix the bug in src/app.py and run pytest.") == ()


@pytest.mark.parametrize(
    "command",
    [
        "git -C O:/workspaces/.worktrees/wt-a status",
        "git -C O:/workspaces/.worktrees/wt-a log -n 5",
        "git -C O:/workspaces/.worktrees/wt-a diff HEAD",
        "git -C O:/workspaces/.worktrees/wt-a reset --hard HEAD",
        "git -C O:/workspaces/.worktrees/wt-a checkout -- src/app.py",
        "git -C O:/workspaces/.worktrees/wt-a merge --abort",
        "git -C O:/workspaces/.worktrees/wt-a rebase --abort",
        r"pwsh -NoProfile -File O:\scripts\daily-sync-watchdog.ps1 -StatusOnly -Worktree O:\workspaces\.worktrees\wt-a",
        r"pwsh -NoProfile -File O:\scripts\daily-sync-watchdog.ps1 -GateOnly -Worktree O:\workspaces\.worktrees\wt-a",
        "O:/venv/Scripts/python.exe tools/watchdog_prepare.py fetch-mirror --worktree O:/workspaces/.worktrees/wt-a",
        'echo "git -C O:/workspaces/.worktrees/wt-a commit -m fake"',
        'python -c "print(\'daily-sync-watchdog.ps1 -SealCandidate\')"',
        "git commit -m missing_target_cwd",
    ],
)
def test_read_only_commands_printed_decoys_and_missing_cwd_capture_no_baseline(command: str):
    called = []

    def unexpected_runner(argv: Sequence[str], timeout_s: float) -> tuple[int, bytes]:
        called.append((list(argv), timeout_s))
        return 0, b""

    snap = capture_worktree_baseline(
        "terminal",
        {"command": command},
        authorized_worktrees=("O:/workspaces/.worktrees/wt-a",),
        runner=unexpected_runner,
    )
    assert snap is None
    assert called == []


def test_unnamed_task_rejects_primary_checkout_and_alias_but_authorizes_linked_worktree():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        primary, wt = _init_primary_and_worktree(base)
        alias = base / "wt-spoofed-primary"
        _create_dir_alias(alias, primary)

        assert capture_worktree_baseline(
            "terminal",
            {"command": f'git -C "{primary}" commit -m "nope"'},
            authorized_worktrees=(),
        ) is None

        assert capture_worktree_baseline(
            "terminal",
            {"command": f'git -C "{alias}" commit -m "spoof"'},
            authorized_worktrees=(),
        ) is None

        snap = capture_worktree_baseline(
            "terminal",
            {"command": f'& git.exe -C "{wt}" commit -m "ok"'},
            authorized_worktrees=(),
        )
        assert isinstance(snap, WorktreeSnapshot)
        assert snap.is_linked_worktree is True
        assert os.path.normcase(snap.toplevel) == os.path.normcase(os.path.realpath(wt))
        assert len(snap.head_sha) >= 40
        assert len(snap.head_tree_sha) >= 40


def test_named_worktree_authorizes_matching_worktree_and_rejects_unrelated_and_primary():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        primary, wt_target = _init_primary_and_worktree(base)
        wt_other = base / ".worktrees" / "wt-other"
        _git(primary, "worktree", "add", "-q", "-b", "feat/other", str(wt_other), "main")

        prompt = f"Do not modify {primary.as_posix()}; fix conflicts and seal {wt_target.as_posix()}"
        authorized = extract_worktree_targets(prompt)
        assert len(authorized) == 1

        win_wt = str(wt_target).replace("/", "\\")
        watchdog_cmd = (
            rf'pwsh -NoProfile -File "O:\scripts\daily-sync-watchdog.ps1" '
            rf'-SealCandidate -Worktree "{win_wt}"'
        )
        snap_seal = capture_worktree_baseline(
            "terminal",
            {"command": watchdog_cmd},
            authorized_worktrees=authorized,
        )
        assert snap_seal is not None
        assert snap_seal.candidate_kind == "watchdog_seal"

        snap_cd = capture_worktree_baseline(
            "terminal",
            {"command": f'Set-Location "{win_wt}"; git commit -m "seal"'},
            authorized_worktrees=authorized,
        )
        assert snap_cd is not None
        assert snap_cd.candidate_kind == "git_mutation"

        assert capture_worktree_baseline(
            "terminal",
            {"command": f'git -C "{wt_other}" commit -m "wrong"'},
            authorized_worktrees=authorized,
        ) is None
        assert capture_worktree_baseline(
            "terminal",
            {"command": f'git -C "{primary}" commit -m "primary"'},
            authorized_worktrees=authorized,
        ) is None


def test_verified_commit_and_allow_empty_rejection():
    with tempfile.TemporaryDirectory() as tmp:
        _primary, wt = _init_primary_and_worktree(Path(tmp))

        # 1. --allow-empty changes HEAD SHA but leaves HEAD^{tree} identical -> rejected!
        pre_empty = capture_worktree_baseline(
            "terminal",
            {"command": f'git -C "{wt}" commit --allow-empty -m "empty"'},
        )
        assert pre_empty is not None
        _git(wt, "commit", "-q", "--allow-empty", "-m", "empty")
        res_empty = verify_worktree_transition(pre_empty, command_succeeded=True)
        assert res_empty.verified is False
        assert res_empty.reason == "empty_commit_tree"
        assert res_empty.verified_paths == ()

        # 2. Genuine source commit -> verified!
        pre_real = capture_worktree_baseline(
            "terminal",
            {"command": f'python tools/watchdog_prepare.py seal-candidate --worktree "{wt}"'},
        )
        assert pre_real is not None
        assert pre_real.candidate_kind == "watchdog_seal"
        target_file = wt / "src" / "app.py"
        target_file.write_text("VALUE = 2\n", encoding="utf-8")
        _git(wt, "add", "src/app.py")
        _git(wt, "commit", "-q", "-m", "real seal")

        res_real = verify_worktree_transition(pre_real, command_succeeded=True)
        assert isinstance(res_real, WorktreeTransition)
        assert res_real.verified is True
        assert res_real.reason == "verified_commit"
        assert res_real.transition_kind == "commit"
        assert res_real.new_head_sha != pre_real.head_sha
        expected_abs = os.path.normcase(str(Path(os.path.realpath(wt)) / "src" / "app.py"))
        assert [os.path.normcase(p) for p in res_real.verified_paths] == [expected_abs]
        assert [os.path.normcase(p) for p in res_real.non_deleted_paths] == [expected_abs]


def test_verified_git_stage_conflict_resolution_noop_and_unstaging():
    with tempfile.TemporaryDirectory() as tmp:
        primary, wt = _init_primary_and_worktree(Path(tmp))

        # 1. No-op git add -> rejected
        pre_noop = capture_worktree_baseline("terminal", {"command": f'git -C "{wt}" add src/app.py'})
        assert pre_noop is not None
        _git(wt, "add", "src/app.py")
        res_noop = verify_worktree_transition(pre_noop, command_succeeded=True)
        assert res_noop.verified is False
        assert res_noop.reason == "unchanged_git_state"

        # 2. Genuine stage of modified file -> verified
        (wt / "src" / "app.py").write_text("VALUE = 10\n", encoding="utf-8")
        pre_stage = capture_worktree_baseline("terminal", {"command": f'git -C "{wt}" add -- src/app.py'})
        assert pre_stage is not None
        _git(wt, "add", "--", "src/app.py")
        res_stage = verify_worktree_transition(pre_stage, command_succeeded=True)
        assert res_stage.verified is True
        assert res_stage.reason == "verified_stage"
        assert res_stage.transition_kind == "stage"
        assert len(res_stage.verified_paths) == 1

        # 3. Unstaging (reverting index back to HEAD) -> rejected
        pre_unstage = capture_worktree_baseline("terminal", {"command": f'git -C "{wt}" add src/app.py'})
        assert pre_unstage is not None
        _git(wt, "reset", "-q", "HEAD", "--", "src/app.py")
        res_unstage = verify_worktree_transition(pre_unstage, command_succeeded=True)
        assert res_unstage.verified is False
        assert res_unstage.reason == "unchanged_git_state"
        _git(wt, "checkout", "--", "src/app.py")

        # 4. Merge conflict resolution (including resolving to exact HEAD content!)
        (primary / "src" / "app.py").write_text("VALUE = 'theirs'\n", encoding="utf-8")
        _git(primary, "add", "src/app.py")
        _git(primary, "commit", "-q", "-m", "upstream conflict")

        (wt / "src" / "app.py").write_text("VALUE = 'ours'\n", encoding="utf-8")
        _git(wt, "add", "src/app.py")
        _git(wt, "commit", "-q", "-m", "local ours")

        # Trigger unmerged state in wt
        subprocess.run(
            ["git", "-C", str(wt), "merge", "main"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        )
        pre_conflict = capture_worktree_baseline("terminal", {"command": f'git -C "{wt}" add src/app.py'})
        assert pre_conflict is not None
        assert len(pre_conflict.unmerged_entries) == 1

        # Resolve choosing exact HEAD ('ours') content so cached diff vs HEAD is empty,
        # yet unmerged entry disappears -> must STILL verify as forward conflict resolution!
        (wt / "src" / "app.py").write_text("VALUE = 'ours'\n", encoding="utf-8")
        _git(wt, "add", "src/app.py")
        res_conflict = verify_worktree_transition(pre_conflict, command_succeeded=True)
        assert res_conflict.verified is True
        assert res_conflict.reason == "verified_stage"
        assert len(res_conflict.verified_paths) == 1


def test_command_failure_scratch_only_and_irrelevant_paths_rejected():
    # Command success gate edge cases
    assert terminal_command_succeeded(status="ok", result="done", exit_code=0) is True
    assert terminal_command_succeeded(status="error", result="done", exit_code=0) is False
    assert terminal_command_succeeded(status="ok", result="", error_message="boom", exit_code=0) is False
    assert terminal_command_succeeded(status="ok", result="done", exit_code=1) is False
    assert terminal_command_succeeded(status="ok", result="done", exit_code=True) is False
    assert terminal_command_succeeded(
        status="ok", result=json.dumps({"exit_code": 2, "output": "forged sha"}), exit_code=None
    ) is False
    assert terminal_command_succeeded(
        status="ok", result={"exit_code": 0, "error": "transport failure", "output": "ok"}, exit_code=0
    ) is False
    assert terminal_command_succeeded(
        status="ok", result=json.dumps({"exit_code": 0, "error": None, "output": "ok"}), exit_code=0
    ) is True

    with tempfile.TemporaryDirectory() as tmp:
        # Place worktree under a parent folder named 'scratch' to ensure parent path segments
        # do NOT taint tracked worktree source files, while relative scratch files ARE rejected.
        scratch_parent = Path(tmp) / "scratch"
        _primary, wt = _init_primary_and_worktree(scratch_parent)

        # Failed command even if disk changed -> rejected
        pre_fail = capture_worktree_baseline("terminal", {"command": f'git -C "{wt}" add src/app.py'})
        assert pre_fail is not None
        (wt / "src" / "app.py").write_text("VALUE = 99\n", encoding="utf-8")
        _git(wt, "add", "src/app.py")
        res_fail = verify_worktree_transition(pre_fail, command_succeeded=False)
        assert res_fail.verified is False
        assert res_fail.reason == "command_failed"
        _git(wt, "reset", "-q", "HEAD", "--", "src/app.py")
        _git(wt, "checkout", "--", "src/app.py")

        # Scratch-only commit inside worktree -> rejected
        pre_scratch = capture_worktree_baseline("terminal", {"command": f'git -C "{wt}" commit -m "probe"'})
        assert pre_scratch is not None
        (wt / "repro.py").write_text("print('probe')\n", encoding="utf-8")
        (wt / "scratch").mkdir()
        (wt / "scratch" / "tmp_probe.py").write_text("x = 1\n", encoding="utf-8")
        _git(wt, "add", "repro.py", "scratch/tmp_probe.py")
        _git(wt, "commit", "-q", "-m", "scratch only")
        res_scratch = verify_worktree_transition(pre_scratch, command_succeeded=True)
        assert res_scratch.verified is False
        assert res_scratch.reason == "scratch_only_changes"

        # Irrelevant path vs requested_paths -> rejected; matching requested_paths -> verified
        pre_irrel = capture_worktree_baseline(
            "terminal",
            {"command": f'git -C "{wt}" commit -m "other"'},
            requested_paths=("src/expected.py",),
        )
        assert pre_irrel is not None
        (wt / "src" / "app.py").write_text("VALUE = 3\n", encoding="utf-8")
        _git(wt, "add", "src/app.py")
        _git(wt, "commit", "-q", "-m", "wrong target")
        res_irrel = verify_worktree_transition(
            pre_irrel, command_succeeded=True, requested_paths=("src/expected.py",)
        )
        assert res_irrel.verified is False
        assert res_irrel.reason == "irrelevant_paths"

        res_match = verify_worktree_transition(
            pre_irrel, command_succeeded=True, requested_paths=("src/app.py",)
        )
        assert res_match.verified is True
        assert res_match.reason == "verified_commit"


def test_git_env_poisoning_resilience_and_runner_errors_fail_closed(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        _primary, wt = _init_primary_and_worktree(Path(tmp))
        monkeypatch.setenv("GIT_DIR", str(Path(tmp) / "poison-git-dir"))
        monkeypatch.setenv("GIT_WORK_TREE", str(Path(tmp) / "poison-wt"))
        monkeypatch.setenv("GIT_INDEX_FILE", str(Path(tmp) / "poison-index"))

        snap = capture_worktree_baseline("terminal", {"command": f'git -C "{wt}" add src/new_file.py'})
        assert snap is not None
        (wt / "src" / "new_file.py").write_text("OK = True\n", encoding="utf-8")
        _git(wt, "add", "src/new_file.py")

        trans = verify_worktree_transition(snap, command_succeeded=True)
        assert trans.verified is True
        assert trans.reason == "verified_stage"

        # Injected GitRunner raising TimeoutExpired / OSError fails closed
        def timeout_runner(argv: Sequence[str], timeout_s: float) -> tuple[int, bytes]:
            raise subprocess.TimeoutExpired(cmd=list(argv), timeout=timeout_s)

        assert capture_worktree_baseline(
            "terminal",
            {"command": f'git -C "{wt}" commit -m "x"'},
            runner=timeout_runner,
        ) is None
        res_timeout = verify_worktree_transition(snap, command_succeeded=True, runner=timeout_runner)
        assert res_timeout.verified is False
        assert res_timeout.reason == "git_probe_failed"

        # Worktree identity swap between pre and post fails closed
        def swapped_identity_runner(argv: Sequence[str], timeout_s: float) -> tuple[int, bytes]:
            other = str(Path(tmp) / "different-root")
            out = f"{other}\n{other}/.git/worktrees/x\n{other}/.git\n".encode("utf-8")
            return 0, out

        res_swap = verify_worktree_transition(snap, command_succeeded=True, runner=swapped_identity_runner)
        assert res_swap.verified is False
        assert res_swap.reason == "worktree_identity_changed"


def test_requested_paths_anchored_to_worktree_authorizes_containing_root_only():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        primary, wt_a = _init_primary_and_worktree(base)
        wt_b = base / ".worktrees" / "wt-beta"
        _git(primary, "worktree", "add", "-q", "-b", "feat/beta", str(wt_b), "main")

        anchored_req = (f"{wt_a.as_posix()}/src/app.py",)
        assert capture_worktree_baseline(
            "terminal",
            {"command": f'git -C "{wt_a}" commit -m "ok"'},
            authorized_worktrees=(),
            requested_paths=anchored_req,
        ) is not None
        assert capture_worktree_baseline(
            "terminal",
            {"command": f'git -C "{wt_b}" commit -m "wrong wt"'},
            authorized_worktrees=(),
            requested_paths=anchored_req,
        ) is None


def test_unborn_head_stage_and_initial_commit():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        primary, wt = _init_primary_and_worktree(base)
        _git(wt, "checkout", "-q", "--orphan", "fresh-orphan")
        _git(wt, "rm", "-rf", "-q", ".")

        pre_stage = capture_worktree_baseline("terminal", {"command": f'git -C "{wt}" add init_mod.py'})
        assert pre_stage is not None
        assert pre_stage.head_sha == ""
        assert pre_stage.head_tree_sha == ""

        (wt / "init_mod.py").write_text("READY = True\n", encoding="utf-8")
        _git(wt, "add", "init_mod.py")
        res_stage = verify_worktree_transition(pre_stage, command_succeeded=True)
        assert res_stage.verified is True
        assert res_stage.reason == "verified_stage"

        pre_commit = capture_worktree_baseline("terminal", {"command": f'git -C "{wt}" commit -m "first"'})
        assert pre_commit is not None
        assert pre_commit.head_sha == ""
        _git(wt, "commit", "-q", "-m", "first")
        res_commit = verify_worktree_transition(pre_commit, command_succeeded=True)
        assert res_commit.verified is True
        assert res_commit.reason == "verified_commit"
        assert len(res_commit.verified_paths) == 1
