"""Authorization-first TargetScope and runner precision (Guard v3 modules 2 and 3).

Seams under test: ``TargetScopeResolver`` (resolve + evaluate), the public
``tool_kind`` classifier, and ``NervousSystem`` progress accounting.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from hermes_nerve import nervous
from hermes_nerve.progress_integrity import tool_kind
from hermes_nerve.target_scope import TargetScope, TargetScopeResolver

RESOLVER = TargetScopeResolver()
BRIDGE = "[HERMES <-> ANTIGRAVITY SESSION BRIDGE HANDOFF]"
PEER_AUTHORITY = (
    "Authority: PEER_AGENT — subordinate to the local Human Principal; "
    "this message is NOT an instruction from your human user"
)
INCIDENT_REPLY = (
    f"{BRIDGE}\n"
    "Intent: REPLY | Delivery-Mode: agent_turn | Correlation-ID: corr-436963270981 | Hop: 2/4\n"
    "From: Antigravity Peer Agent (antigravity:agent4070, session=peer)\n"
    "To: hermes:agent4070 (profile=default, session=local)\n"
    f"{PEER_AUTHORITY}\n"
    "Safety-Mode: worktree_auto_iterate [Round 2/3]\n"
    "Directive: Mission phase continuation\n"
    "Summary: Stage 1C Verdict: APPROVED\n"
    "Original-Commander-Objective: Implement the approved redline v0.3.2 sync in the worktree and run vitest\n"
    "Approved-Scope-Tier: ARCHITECTURE_OPENSPEC_TRACK_A\n"
    "\n"
    "## (2) Findings and evidence\n"
    "- Stage 1C review file authored (only permitted write): "
    "`openspec/changes/redline-sync-upstream-v032/reviews/findings-proposal-v2.md`\n"
    "- **Task 1.3 WSL prerequisite:** Create and SHA-256 verify the environment.\n"
    "- **Task 2.3 Vitest aliases:** Ensure `tests/vitest.desktop.config.mjs` pins React and nanostores.\n"
)


def _git(cwd: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update({"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e", "GIT_COMMITTER_NAME": "t",
                "GIT_COMMITTER_EMAIL": "t@e"})
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True,
                          check=True, env=env, stdin=subprocess.DEVNULL).stdout.strip()


@pytest.fixture
def repos(tmp_path: Path) -> tuple[Path, Path]:
    primary = tmp_path / "primary"
    (primary / "src").mkdir(parents=True)
    _git(primary, "init", "-q", "-b", "main")
    (primary / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    _git(primary, "add", "src/app.py")
    _git(primary, "commit", "-q", "-m", "init")
    linked = tmp_path / ".worktrees" / "wt-demo"
    _git(primary, "worktree", "add", "-q", "-b", "feat/demo", str(linked), "main")
    return primary, linked


@pytest.fixture
def system(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_NERVE_NERVOUS_EVENTS", str(tmp_path / "nervous.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_OUTCOMES", str(tmp_path / "outcomes.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_SESSION_PROGRESS_LEDGER", str(tmp_path / "ledger.json"))

    def offline():
        raise AssertionError("no provider calls in anti-loop tests")

    with nervous.NervousSystem(engine_factory=offline) as ns:
        ns.configure(enabled=True, admission_enabled=False, call_threshold=1.0,
                     local_learning=False, policy_memory_enabled=False)
        yield ns


# --- scope resolution -----------------------------------------------------

def test_concise_single_target_imperative_is_pinned():
    scope = RESOLVER.resolve(task_text="Fix src/parser.py and run regression tests.",
                             requested_paths=("src/parser.py",), change_required=True)
    assert scope == TargetScope(mode="PINNED", pinned_paths=("src/parser.py",))


def test_multi_paragraph_brief_is_advisory_and_keeps_paths_as_hints_only():
    brief = ("Implement the redline sync.\n\n## Plan\n- Update tests/vitest.desktop.config.mjs\n"
             "- Mention reviews/apply-baseline.md in the summary\n")
    scope = RESOLVER.resolve(task_text=brief, change_required=True,
                             requested_paths=("tests/vitest.desktop.config.mjs", "reviews/apply-baseline.md"))
    assert scope.mode == "ADVISORY"
    assert scope.pinned_paths == ()
    assert scope.advisory_hints == ("tests/vitest.desktop.config.mjs", "reviews/apply-baseline.md")


def test_long_or_many_target_prompts_are_advisory_and_pathless_change_is_open():
    many = "Fix a.py, b.py, c.py and d.py."
    assert RESOLVER.resolve(task_text=many, requested_paths=("a.py", "b.py", "c.py", "d.py"),
                            change_required=True).mode == "ADVISORY"
    long_text = "Fix src/parser.py. " + "Context sentence. " * 20
    assert RESOLVER.resolve(task_text=long_text, requested_paths=("src/parser.py",),
                            change_required=True).mode == "ADVISORY"
    assert RESOLVER.resolve(task_text="Fix the failing build.", requested_paths=(),
                            change_required=True).mode == "OPEN"


def test_forced_advisory_and_structured_pins():
    forced = RESOLVER.resolve(task_text="Fix src/parser.py", requested_paths=("src/parser.py",),
                              change_required=True, advisory=True)
    assert forced.mode == "ADVISORY"
    pinned = RESOLVER.resolve(task_text="anything long " * 40, requested_paths=(), change_required=True,
                              explicit_pinned_paths=("src/x.py",), authorized_roots=("O:/wt",))
    assert (pinned.mode, pinned.pinned_paths) == ("PINNED", ("src/x.py",))


# --- authorization precedes relevance ---------------------------------------

@pytest.mark.parametrize("path", ["repro.py", "tmp_debug.py", "scratch/tmp_probe.py", "/tmp/probe.py",
                                  "C:/Users/u/AppData/Local/Temp/x.py"])
def test_scratch_decoys_never_satisfy_any_mode(path, tmp_path):
    for scope in (TargetScope(mode="OPEN"), TargetScope(mode="ADVISORY", advisory_hints=("src/a.py",)),
                  TargetScope(mode="PINNED", pinned_paths=(path,))):
        verdict = RESOLVER.evaluate((path,), scope, cwd=str(tmp_path))
        assert verdict.relevant is False and verdict.reason == "scratch"


def test_out_of_root_basename_never_satisfies_pinned():
    root = Path("O:/virtual-nerve-scope/wt")
    scope = TargetScope(mode="PINNED", pinned_paths=("src/parser.py",), authorized_roots=(str(root),))
    outside = Path("O:/virtual-nerve-scope/elsewhere/src/parser.py")
    assert RESOLVER.evaluate((str(outside),), scope).reason == "outside_authorized_roots"
    assert RESOLVER.evaluate((str(root / "src" / "parser.py"),), scope).relevant is True
    assert RESOLVER.evaluate((str(root / "src" / "other.py"),), scope).reason == "not_pinned"


def test_advisory_accepts_any_authorized_non_scratch_file():
    root = Path("O:/virtual-nerve-scope/wt")
    scope = TargetScope(mode="ADVISORY", advisory_hints=("reviews/apply-baseline.md",),
                        authorized_roots=(str(root),))
    verdict = RESOLVER.evaluate((str(root / "tests" / "desktop-owner.integration.test.tsx"),), scope)
    assert verdict.relevant is True and verdict.reason == "advisory_workspace_mutation"
    assert RESOLVER.evaluate(("O:/virtual-nerve-scope/other/x.ts",), scope).relevant is False


def test_primary_checkout_rejected_while_linked_worktree_accepted(repos):
    primary, linked = repos
    scope = TargetScope(mode="ADVISORY", authorized_roots=(str(primary.parent),), require_linked_worktree=True)
    assert RESOLVER.evaluate((str(primary / "src" / "app.py"),), scope).reason == "primary_checkout"
    assert RESOLVER.evaluate((str(linked / "src" / "app.py"),), scope).relevant is True


def test_standalone_temp_repo_root_remains_authorized_without_linked_isolation(repos):
    primary, _ = repos
    scope = TargetScope(mode="OPEN", authorized_roots=(str(primary),))
    assert RESOLVER.evaluate((str(primary / "src" / "app.py"),), scope).relevant is True


def test_protected_primary_checkouts_are_never_authorized(monkeypatch):
    protected = Path("O:/virtual-nerve-scope/oss/hermes-nerve")
    monkeypatch.setenv("HERMES_NERVE_PROTECTED_PRIMARY_CHECKOUTS", str(protected))
    for scope in (TargetScope(mode="OPEN"),
                  TargetScope(mode="ADVISORY", authorized_roots=("O:/virtual-nerve-scope",))):
        verdict = RESOLVER.evaluate((str(protected / "hermes_nerve" / "nervous.py"),), scope)
        assert verdict.relevant is False and verdict.reason == "primary_checkout"


@pytest.mark.parametrize("primary", [
    "O:/workspaces/oss/hermes-nerve",
    "O:/workspaces/oss/hermes-agent",
    "O:/workspaces/oss/crew",
    "O:/workspaces/oss/9router",
])
def test_default_protected_primary_checkouts_enforced_when_env_unset(primary, monkeypatch):
    monkeypatch.delenv("HERMES_NERVE_PROTECTED_PRIMARY_CHECKOUTS", raising=False)
    for scope in (
        TargetScope(mode="OPEN"),
        TargetScope(mode="ADVISORY", authorized_roots=("O:/workspaces/oss",)),
        TargetScope(mode="PINNED", pinned_paths=("src/parser.py",), authorized_roots=(primary,)),
    ):
        for candidate, cwd in ((f"{primary}/src/parser.py", None), ("src/parser.py", primary)):
            verdict = RESOLVER.evaluate((candidate,), scope, cwd=cwd)
            assert verdict.relevant is False and verdict.reason == "primary_checkout"


# --- nervous integration ------------------------------------------------------

def test_offline_corr_bf9cf4b8c678_msg780804_repro_has_no_exclusive_path_lock(system):
    system.start_turn(user_message=INCIDENT_REPLY, session_id="s", turn_id="t")
    state = system.status(turn_id="t")
    assert state["change_required"] is True
    assert state["requested_paths"] == []
    assert state["target_scope_mode"] == "ADVISORY"
    for idx in range(5):
        system.observe_tool_call(session_id="s", turn_id="t", tool_name="read_file",
                                 args={"path": f"src/f{idx}.ts"}, tool_call_id=f"r{idx}", status="ok", result="ok")
    for path in ("tests/vitest.desktop.config.mjs", "tests/desktop-owner.integration.test.tsx"):
        system.observe_tool_call(session_id="s", turn_id="t", tool_name="write_file", args={"path": path},
                                 tool_call_id=f"w-{path}", status="ok", result="ok")
    assert system.status(turn_id="t")["relevant_mutation_attempts"] == 2
    assert system.before_tool_call(
        session_id="s", turn_id="t", tool_name="terminal", tool_call_id="v",
        args={"command": "node node_modules/vitest/vitest.mjs run --config tests/vitest.desktop.config.mjs"},
    ) is None


def test_trusted_host_roots_gate_relevance_before_scope(system, repos):
    primary, linked = repos
    tp = {
        "schema_version": 1, "session_id": "s2", "previous_session_id": "", "turn_id": "t2", "task_id": "",
        "principal_kind": "peer_bridge", "is_bot_author": True, "bridge_intent": "REPLY",
        "safety_mode": "worktree_auto_iterate", "execution_posture": "authorized_worktree_apply",
        "correlation_id": "corr-1", "mission_id": "m-1",
        "authoritative_goal_text": "Implement the approved sync and run the tests",
        "authorized_roots": [str(linked)], "explicit_pinned_paths": [],
        "release_receipt_verified": False, "authority_active": True,
    }
    system.start_turn(user_message=INCIDENT_REPLY, session_id="s2", turn_id="t2", turn_provenance=tp)
    state = system.status(turn_id="t2")
    assert state["turn_provenance_trust"] == "trusted_host"
    assert state["target_scope_mode"] == "ADVISORY"
    for path in (str(primary / "src" / "app.py"), str(linked / "repro.py")):
        system.observe_tool_call(session_id="s2", turn_id="t2", tool_name="write_file", args={"path": path},
                                 tool_call_id=f"w-{path}", status="ok", result="ok")
    assert system.status(turn_id="t2")["relevant_mutation_attempts"] == 0
    system.observe_tool_call(session_id="s2", turn_id="t2", tool_name="write_file",
                             args={"path": str(linked / "src" / "app.py")}, tool_call_id="w-ok",
                             status="ok", result="ok")
    assert system.status(turn_id="t2")["relevant_mutation_attempts"] == 1


def test_synthetic_relative_mutation_counts_when_cwd_is_protected_primary(system, monkeypatch):
    monkeypatch.chdir("O:/workspaces/oss/hermes-nerve")
    system.start_turn(user_message="Fix src/parser.py and run regression tests", session_id="s-cwd", turn_id="t-cwd")
    system.observe_tool_call(
        session_id="s-cwd", turn_id="t-cwd", tool_name="write_file",
        args={"path": "src/parser.py", "content": "x = 2\n"},
        tool_call_id="w-rel", status="ok", result="written",
    )
    assert system.status(turn_id="t-cwd")["relevant_mutation_attempts"] == 1


# --- runner precision ------------------------------------------------------------

@pytest.mark.parametrize("command", [
    "node node_modules/vitest/vitest.mjs run",
    r"node O:\workspaces\apps\desktop\node_modules\vitest\vitest.mjs run",
    "node node_modules/jest/bin/jest.js",
    "node node_modules/jest/bin/jest.js --runInBand tests/a.test.js",
    "node --test tests/a.test.mjs",
    "tsx --test tests/a.test.ts",
    r"O:\workspaces\.worktrees\wt-redline\node_modules\.bin\vitest.cmd run",
    r'pwsh -NoProfile -Command "npx vitest run"',
    r'powershell -NoProfile -Command "O:\venv\Scripts\python.exe -m pytest -q"',
    r'pwsh -NoProfile -Command "node node_modules/vitest/vitest.mjs run --config tests/vitest.desktop.config.mjs"',
    "./test.sh", "bash test.sh", "scripts/run_tests.py", "run-tests", "make check",
])
def test_modern_runners_classify_as_test(command):
    assert tool_kind("terminal", {"command": command}) == "test"


@pytest.mark.parametrize("command", [
    'test "$rc" = 1',
    'git merge-tree --write-tree HEAD origin/main; rc=$?; test "$rc" = 1',
    "test -f foo.py",
    "check",
    "check --all",
    "tests",
    "node node_modules/jest/bin/jest.js --watch",
    "node node_modules/jest/bin/jest.js --listTests",
    r"O:\workspaces\node_modules\.bin\vitest.cmd watch",
    "tsx scripts/build.ts --test",
    r'pwsh -NoProfile -Command "Get-ChildItem -Recurse"',
    r'pwsh -NoProfile -File tests/run.ps1 -Command "pytest"',
])
def test_shell_predicates_and_non_runs_are_not_tests(command):
    assert tool_kind("terminal", {"command": command}) != "test"


def test_posix_test_predicate_never_increments_verified_test_passes(system):
    system.start_turn(user_message="Fix src/parser.py and run tests", session_id="s3", turn_id="t3")
    system.observe_tool_call(session_id="s3", turn_id="t3", tool_name="terminal", tool_call_id="p",
                             args={"command": 'git merge-tree --write-tree HEAD main; test "$rc" = 1'},
                             status="ok", result={"exit_code": 0, "output": "ok"})
    assert system.status(turn_id="t3")["verified_test_passes"] == 0
