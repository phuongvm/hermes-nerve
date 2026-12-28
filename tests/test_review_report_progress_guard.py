"""Regression suite for delegated read-only review/QA report progress supervision (T-05).

Seams under test:
1. ``progress_integrity`` Windows path extraction/matching & report-only write/patch accounting:
   ``requested_paths``, ``mutation_is_relevant``, ``changed_paths_relevant``,
   ``update_output_evidence``.
2. ``TargetScopeResolver`` Windows linked-worktree & worktree-relative target matching
   when process ``cwd`` differs from the subagent's ``authorized_roots``.
3. ``NervousSystem`` end-to-end delegated ``reviewer`` / ``qa`` supervision:
   allows >16 read/search/test inspections + authorized report write/patch + report readback
   + post-report source inspection without false "stalled coding" or "no task-relevant mutation"
   blocks, while denying and never crediting application edits, unrelated writes, or scratch decoys.

All fixtures are 100% synthetic (zero credentials, private transcripts, or financial records).
"""
from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from hermes_nerve.nervous import NervousSystem
from hermes_nerve.progress_integrity import (
    changed_paths_relevant,
    mutation_is_relevant,
    requested_paths,
    update_output_evidence,
)
from hermes_nerve.target_scope import TargetScopeResolver

SYNTHETIC_WT_POSIX = "O:/workspaces/.worktrees/wt-fp-cs-002"
SYNTHETIC_WT_WIN = r"O:\workspaces\.worktrees\wt-fp-cs-002"
STANDARDS_REL = "openspec/changes/fp-cs-002/reviews/findings-standards-v4.md"
SPEC_REL = "openspec/changes/fp-cs-002/reviews/findings-spec-v4.md"
STANDARDS_POSIX = f"{SYNTHETIC_WT_POSIX}/{STANDARDS_REL}"
SPEC_POSIX = f"{SYNTHETIC_WT_POSIX}/{SPEC_REL}"
STANDARDS_WIN = rf"{SYNTHETIC_WT_WIN}\openspec\changes\fp-cs-002\reviews\findings-standards-v4.md"
SPEC_WIN = rf"{SYNTHETIC_WT_WIN}\openspec\changes\fp-cs-002\reviews\findings-spec-v4.md"


def _offline_engine():
    raise AssertionError("No remote provider calls permitted in offline progress guard tests")


class _FakeTaskIntent:
    def __init__(
        self,
        *,
        actor_session_id: str,
        parent_session_id: str,
        assignment_id: str,
        goal_text: str,
    ) -> None:
        self.actor_session_id = actor_session_id
        self.parent_session_id = parent_session_id
        self.assignment_id = assignment_id
        self.goal_text = goal_text
        self.proposal_selection = None


def _install_fake_task_intent_host(
    monkeypatch: pytest.MonkeyPatch,
    active: dict[tuple[str, str], _FakeTaskIntent],
) -> None:
    agent_pkg = types.ModuleType("agent")
    dc_mod = types.ModuleType("agent.delegation_context")

    def current_task_intent(session_id: str, parent_session_id: str):
        return active.get((session_id, parent_session_id))

    dc_mod.current_task_intent = current_task_intent  # type: ignore[attr-defined]
    agent_pkg.delegation_context = dc_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agent", agent_pkg)
    monkeypatch.setitem(sys.modules, "agent.delegation_context", dc_mod)


def _subagent_provenance(
    *,
    session_id: str,
    turn_id: str,
    goal_text: str,
    authorized_roots: list[str],
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "session_id": session_id,
        "previous_session_id": "",
        "turn_id": turn_id,
        "task_id": "deleg_7553a1ea",
        "principal_kind": "subagent_delegate",
        "is_bot_author": False,
        "bridge_intent": "NONE",
        "safety_mode": "standard",
        "execution_posture": "interactive_task",
        "correlation_id": "",
        "mission_id": "",
        "authoritative_goal_text": goal_text,
        "authorized_roots": authorized_roots,
        "explicit_pinned_paths": [],
        "release_receipt_verified": False,
        "authority_active": True,
    }


def _git(cwd: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        {
            "GIT_AUTHOR_NAME": "synthetic",
            "GIT_AUTHOR_EMAIL": "synthetic@example.invalid",
            "GIT_COMMITTER_NAME": "synthetic",
            "GIT_COMMITTER_EMAIL": "synthetic@example.invalid",
        }
    )
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        stdin=subprocess.DEVNULL,
    ).stdout.strip()


@pytest.fixture
def system(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_NERVE_NERVOUS_EVENTS", str(tmp_path / "nervous.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_OUTCOMES", str(tmp_path / "outcomes.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_POLICY_MEMORY", str(tmp_path / "policy.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_EXPERIENCE", str(tmp_path / "experience.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_SESSION_PROGRESS_LEDGER", str(tmp_path / "ledger.json"))
    # Simulate parent daemon cwd distinct from the delegated subagent's linked worktree.
    daemon_cwd = tmp_path / "daemon_cwd"
    daemon_cwd.mkdir()
    monkeypatch.chdir(daemon_cwd)
    with NervousSystem(engine_factory=_offline_engine) as ns:
        ns.configure(
            enabled=True,
            admission_enabled=False,
            mode="correct_next",
            call_threshold=1.0,
            local_learning=False,
            policy_memory_enabled=False,
        )
        yield ns


# ---------------------------------------------------------------------------
# Dimension 1: Task-to-output path matching on Windows linked worktrees
# ---------------------------------------------------------------------------


def test_dim1_windows_drive_and_backslash_report_paths_preserve_drive_and_match_worktree_writes():
    standards_brief = (
        "Read-only Standards review of FP-CS-002 in linked worktree "
        f"`{SYNTHETIC_WT_POSIX}`. Inspect `src/module_a.py`, `src/module_b.py`, and "
        "`tests/test_module_a.py`; do not modify application source or tests. "
        f"Only permitted write: `{STANDARDS_POSIX}`."
    )
    spec_brief = (
        "Read-only QA/Spec verification of FP-CS-002. Do not edit `src/module_a.py` or "
        "`tests/test_module_a.py`. Inspect source and tests, run pytest, and write only "
        f"`{SPEC_WIN}`."
    )

    standards_targets = requested_paths(standards_brief)
    spec_targets = requested_paths(spec_brief)

    assert standards_targets == (STANDARDS_POSIX,)
    assert spec_targets == (SPEC_POSIX,)

    # Both full Windows paths (forward/backslash, upper/lower drive) and worktree-relative
    # report paths match the extracted Windows worktree target, while relative decoys and
    # sibling/app paths do not.
    for valid_write in (STANDARDS_POSIX, STANDARDS_WIN, STANDARDS_WIN.lower(), STANDARDS_REL):
        assert mutation_is_relevant("write_file", {"path": valid_write}, standards_targets) is True
        assert changed_paths_relevant([valid_write], standards_targets) is True

    for invalid_write in (
        SPEC_POSIX,
        SPEC_REL,
        "src/module_a.py",
        f"{SYNTHETIC_WT_POSIX}/src/module_a.py",
        f"evil/{STANDARDS_REL}",
        "repro.py",
    ):
        assert mutation_is_relevant("write_file", {"path": invalid_write}, standards_targets) is False

    # TargetScopeResolver resolves worktree-relative writes against authorized_roots even when
    # process cwd is an unrelated daemon directory and synthetic .worktrees subdir is not yet on disk.
    resolver = TargetScopeResolver()
    scope = resolver.resolve(
        task_text=standards_brief,
        requested_paths=standards_targets,
        change_required=True,
        authorized_roots=(SYNTHETIC_WT_WIN,),
        trusted_task_intent=True,
    )
    assert scope.mode == "PINNED"
    assert resolver.evaluate((STANDARDS_REL,), scope).relevant is True
    assert resolver.evaluate((STANDARDS_POSIX,), scope).relevant is True
    assert resolver.evaluate((STANDARDS_WIN,), scope).relevant is True
    assert resolver.evaluate(("src/module_a.py",), scope).relevant is False
    assert resolver.evaluate((f"{SYNTHETIC_WT_POSIX}/src/module_a.py",), scope).relevant is False
    assert resolver.evaluate(("repro.py",), scope).relevant is False


# ---------------------------------------------------------------------------
# Dimension 2: Report-only write_file and V4A patch deliverable accounting
# ---------------------------------------------------------------------------


def test_dim2_report_only_write_and_v4a_patch_credit_deliverables_without_wiping_output_evidence():
    required = (STANDARDS_POSIX,)
    produced: set[str] = set()

    # 1. Initial V4A Add File patch on worktree-relative report path credits deliverable.
    v4a_add = (
        "*** Begin Patch\n"
        f"*** Add File: {STANDARDS_REL}\n"
        "+# Standards Review v4\n"
        "+- Finding 1: synthetic check\n"
        "*** End Patch\n"
    )
    assert mutation_is_relevant("patch", {"mode": "patch", "patch": v4a_add}, required) is True
    update_output_evidence(produced, required, "patch", {"mode": "patch", "patch": v4a_add})
    assert STANDARDS_POSIX in produced

    # 2. Follow-up V4A Update File patch refines the report and MUST preserve produced evidence.
    v4a_update = (
        "*** Begin Patch\n"
        f"*** Update File: {STANDARDS_WIN}\n"
        "@@\n"
        " # Standards Review v4\n"
        " - Finding 1: synthetic check\n"
        "+- Verdict: APPROVED\n"
        "*** End Patch\n"
    )
    update_output_evidence(produced, required, "patch", {"mode": "patch", "patch": v4a_update})
    assert STANDARDS_POSIX in produced

    # 3. A V4A Delete File patch retires deliverable evidence rather than crediting deletion.
    v4a_delete = (
        "*** Begin Patch\n"
        f"*** Delete File: {STANDARDS_REL}\n"
        "*** End Patch\n"
    )
    update_output_evidence(produced, required, "patch", {"mode": "patch", "patch": v4a_delete})
    assert STANDARDS_POSIX not in produced

    # 4. write_file with worktree-relative path restores produced evidence for Windows target.
    update_output_evidence(produced, required, "write_file", {"path": STANDARDS_REL, "content": "x" * 7794})
    assert STANDARDS_POSIX in produced


# ---------------------------------------------------------------------------
# Dimension 3: End-to-end delegated reviewer & QA subagents (>16 inspections,
# 4 passing tests, report write/patch + readback + continued inspection,
# while denying and never crediting app edits, unrelated writes, or scratch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "actor_sid,assign_id,report_target_in_prompt,write_tool,write_args,report_readback_path,report_bytes",
    [
        (
            "sa-0-f3555c37",
            "assign_standards_v4",
            f"Write your review report to `{STANDARDS_POSIX}`",
            "write_file",
            {"path": STANDARDS_REL, "content": "# Standards Findings\n" + ("a" * 7773)},
            STANDARDS_REL,
            7794,
        ),
        (
            "sa-1-87114c26",
            "assign_spec_v4",
            f"Create `{SPEC_WIN}` with your verification findings",
            "patch",
            {
                "mode": "patch",
                "patch": (
                    "*** Begin Patch\n"
                    f"*** Add File: {SPEC_WIN}\n"
                    "+" + ("b" * 6262) + "\n"
                    "*** End Patch\n"
                ),
            },
            SPEC_POSIX,
            6263,
        ),
        (
            "sa-0-only-form",
            "assign_only_form",
            f"Only permitted write: `{STANDARDS_POSIX}`; write only your review report there",
            "write_file",
            {"path": STANDARDS_REL, "content": "# Standards Findings\n" + ("c" * 512)},
            STANDARDS_REL,
            533,
        ),
    ],
)
def test_dim3_delegated_reviewer_and_qa_allow_deep_inspection_report_and_readback_while_denying_app_edits(
    system: NervousSystem,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    actor_sid: str,
    assign_id: str,
    report_target_in_prompt: str,
    write_tool: str,
    write_args: dict[str, object],
    report_readback_path: str,
    report_bytes: int,
):
    assert report_bytes > 0
    goal_text = (
        f"FP-CS-002 independent read-only review in `{SYNTHETIC_WT_POSIX}`. "
        "You may inspect source and test files (`src/engine.py`, `src/store.py`, "
        "`tests/test_engine.py`) and run verification tests, but do not modify application "
        f"source or tests. {report_target_in_prompt}."
    )
    intent = _FakeTaskIntent(
        actor_session_id=actor_sid,
        parent_session_id="parent_deleg_7553a1ea",
        assignment_id=assign_id,
        goal_text=goal_text,
    )
    active = {(actor_sid, "parent_deleg_7553a1ea"): intent}
    _install_fake_task_intent_host(monkeypatch, active)
    tp = _subagent_provenance(
        session_id=actor_sid,
        turn_id=f"turn-{actor_sid}",
        goal_text=goal_text,
        authorized_roots=[SYNTHETIC_WT_POSIX],
    )

    tid = f"turn-{actor_sid}"
    system.start_turn(
        user_message=goal_text,
        session_id=actor_sid,
        parent_session_id="parent_deleg_7553a1ea",
        turn_id=tid,
        task_intent=intent,
        turn_provenance=tp,
    )

    # 1. Perform 18 source/spec inspections + 4 independent passing test runs (>16 actions)
    #    BEFORE writing the review report: read-only review must NOT be blocked as stalled coding!
    for idx in range(14):
        src_path = f"{SYNTHETIC_WT_POSIX}/src/module_{idx}.py"
        pre = system.before_tool_call(
            session_id=actor_sid,
            turn_id=tid,
            tool_name="read_file",
            args={"path": src_path},
            tool_call_id=f"inspect-{idx}",
            turn_provenance=tp,
        )
        assert pre is None, f"Inspection {idx} unexpectedly blocked: {pre}"
        system.observe_tool_call(
            session_id=actor_sid,
            turn_id=tid,
            tool_name="read_file",
            args={"path": src_path},
            tool_call_id=f"inspect-{idx}",
            status="ok",
            result="def synthetic(): return True\n",
            turn_provenance=tp,
        )

    for t_idx in range(4):
        t_args = {"command": f"pytest -q tests/test_suite_{t_idx}.py"}
        pre_t = system.before_tool_call(
            session_id=actor_sid,
            turn_id=tid,
            tool_name="terminal",
            args=t_args,
            tool_call_id=f"pytest-{t_idx}",
            turn_provenance=tp,
        )
        assert pre_t is None, f"Verification test {t_idx} unexpectedly blocked: {pre_t}"
        system.observe_tool_call(
            session_id=actor_sid,
            turn_id=tid,
            tool_name="terminal",
            args=t_args,
            tool_call_id=f"pytest-{t_idx}",
            status="ok",
            result='{"exit_code": 0, "output": "4 passed in 0.03s", "error": null}',
            turn_provenance=tp,
        )

    # 4 more source inspections (total 22 actions > 16) still allowed before writing the report.
    for idx in range(14, 18):
        src_path = f"src/module_{idx}.py"
        pre = system.before_tool_call(
            session_id=actor_sid,
            turn_id=tid,
            tool_name="read_file",
            args={"path": src_path},
            tool_call_id=f"inspect-{idx}",
            turn_provenance=tp,
        )
        assert pre is None, f"Inspection {idx} (>16) unexpectedly blocked: {pre}"
        system.observe_tool_call(
            session_id=actor_sid,
            turn_id=tid,
            tool_name="read_file",
            args={"path": src_path},
            tool_call_id=f"inspect-{idx}",
            status="ok",
            result="def synthetic_extra(): return 1\n",
            turn_provenance=tp,
        )

    # 2. Unauthorized application edits, sibling report writes, mixed-file V4A patches, and
    #    scratch decoys MUST be denied at pre_tool_call AND never credited if observed.
    own_rel = STANDARDS_REL if "standards" in report_target_in_prompt.lower() else SPEC_REL
    other_report = SPEC_REL if own_rel == STANDARDS_REL else STANDARDS_REL
    smuggled_multi_patch = (
        "*** Begin Patch\n"
        f"*** Add File: {own_rel}\n"
        "+# Legitimate header\n"
        "*** Update File: src/engine.py\n"
        "@@\n"
        "-x = 1\n"
        "+x = 2\n"
        "*** End Patch\n"
    )
    for bad_idx, (bad_tool, bad_args) in enumerate(
        [
            ("write_file", {"path": "src/engine.py", "content": "hacked = True\n"}),
            ("patch", {"path": f"{SYNTHETIC_WT_POSIX}/tests/test_engine.py", "patch": "--- a/tests/test_engine.py\n+++ b/tests/test_engine.py\n@@\n-x\n+y\n"}),
            ("patch", {"mode": "patch", "patch": smuggled_multi_patch}),
            ("write_file", {"path": other_report, "content": "wrong report\n"}),
            ("write_file", {"path": "docs/unrelated.md", "content": "unrelated\n"}),
            ("write_file", {"path": "repro.py", "content": "scratch = 1\n"}),
        ]
    ):
        denial = system.before_tool_call(
            session_id=actor_sid,
            turn_id=tid,
            tool_name=bad_tool,
            args=bad_args,
            tool_call_id=f"bad-{bad_idx}",
            turn_provenance=tp,
        )
        assert denial is not None and denial["action"] == "block", (
            f"Unauthorized mutation {bad_args} was not denied by report-only review guard"
        )

    # Before writing the authorized report, completion_gate still requires the promised report!
    premature_gate = system.completion_gate(
        session_id=actor_sid,
        turn_id=tid,
        coding=True,
        changed_paths=[],
        turn_provenance=tp,
    )
    assert premature_gate is not None and premature_gate["action"] == "continue"

    # 3. Writing the single authorized review report (via write_file or V4A patch) is ALLOWED
    #    and CREDITED as a task-relevant mutation + satisfied output.
    pre_write = system.before_tool_call(
        session_id=actor_sid,
        turn_id=tid,
        tool_name=write_tool,
        args=write_args,
        tool_call_id="write-report",
        turn_provenance=tp,
    )
    assert pre_write is None, f"Authorized report write unexpectedly blocked: {pre_write}"
    system.observe_tool_call(
        session_id=actor_sid,
        turn_id=tid,
        tool_name=write_tool,
        args=write_args,
        tool_call_id="write-report",
        status="ok",
        result="ok",
        turn_provenance=tp,
    )

    st_after_write = system.status(turn_id=tid)
    assert st_after_write["relevant_mutation_attempts"] == 1
    assert st_after_write["verified_test_passes"] == 4

    # 4. Report readback AND post-report source inspection remain allowed so the review can
    #    verify its output and finish any remaining file checks.
    for post_id, read_target in (
        ("readback-report", report_readback_path),
        ("final-source-check", f"{SYNTHETIC_WT_POSIX}/src/final_check.py"),
    ):
        assert (
            system.before_tool_call(
                session_id=actor_sid,
                turn_id=tid,
                tool_name="read_file",
                args={"path": read_target},
                tool_call_id=post_id,
                turn_provenance=tp,
            )
            is None
        )
        system.observe_tool_call(
            session_id=actor_sid,
            turn_id=tid,
            tool_name="read_file",
            args={"path": read_target},
            tool_call_id=post_id,
            status="ok",
            result="verified\n",
            turn_provenance=tp,
        )

    # 5. Completion gate succeeds with worktree-relative or full Windows changed_paths,
    #    and accounting receipt records outputs_satisfied=True, verification_satisfied=True.
    gate_verdict = system.completion_gate(
        session_id=actor_sid,
        turn_id=tid,
        coding=True,
        changed_paths=[report_readback_path],
        turn_provenance=tp,
    )
    assert gate_verdict is None, f"Completion gate falsely rejected verified report: {gate_verdict}"

    receipts = system.accounting_receipts(session_id=actor_sid, assignment_id=assign_id)
    assert receipts[-1]["stage"] == "completion_gate"
    assert receipts[-1]["outcome"] == "verified"
    assert receipts[-1]["output_verification"]["outputs_satisfied"] is True
    assert receipts[-1]["output_verification"]["verification_satisfied"] is True


def test_real_linked_git_worktree_enforces_primary_rejection_and_credits_relative_report(
    system: NervousSystem,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    primary = tmp_path / "primary_repo"
    (primary / "src").mkdir(parents=True)
    _git(primary, "init", "-q", "-b", "main")
    (primary / "src" / "service.py").write_text("def run(): return 1\n", encoding="utf-8")
    _git(primary, "add", "src/service.py")
    _git(primary, "commit", "-q", "-m", "init")

    linked = tmp_path / ".worktrees" / "wt-fp-cs-002"
    _git(primary, "worktree", "add", "-q", "-b", "feat/fp-cs-002", str(linked), "main")

    report_win = str(linked / "openspec" / "changes" / "fp-cs-002" / "reviews" / "findings-standards-v4.md")
    goal = (
        f"Read-only review in `{linked}`. Inspect `src/service.py`, do not modify application "
        f"files, and write only `{report_win}`."
    )
    intent = _FakeTaskIntent(
        actor_session_id="sa-real-wt",
        parent_session_id="parent-wt",
        assignment_id="assign-real-wt",
        goal_text=goal,
    )
    _install_fake_task_intent_host(monkeypatch, {("sa-real-wt", "parent-wt"): intent})
    tp = _subagent_provenance(
        session_id="sa-real-wt",
        turn_id="turn-real-wt",
        goal_text=goal,
        authorized_roots=[str(linked)],
    )
    system.start_turn(
        user_message=goal,
        session_id="sa-real-wt",
        parent_session_id="parent-wt",
        turn_id="turn-real-wt",
        task_intent=intent,
        turn_provenance=tp,
    )

    # Primary checkout write is denied even if someone targets the same relative report path there.
    primary_report = str(primary / "openspec" / "changes" / "fp-cs-002" / "reviews" / "findings-standards-v4.md")
    denial = system.before_tool_call(
        session_id="sa-real-wt",
        turn_id="turn-real-wt",
        tool_name="write_file",
        args={"path": primary_report, "content": "wrong root\n"},
        tool_call_id="bad-primary",
        turn_provenance=tp,
    )
    assert denial is not None and denial["action"] == "block"

    # Relative report write inside linked worktree succeeds even though process cwd is daemon_cwd.
    assert (
        system.before_tool_call(
            session_id="sa-real-wt",
            turn_id="turn-real-wt",
            tool_name="write_file",
            args={"path": STANDARDS_REL, "content": "# Clean Review\n"},
            tool_call_id="ok-linked",
            turn_provenance=tp,
        )
        is None
    )
    system.observe_tool_call(
        session_id="sa-real-wt",
        turn_id="turn-real-wt",
        tool_name="write_file",
        args={"path": STANDARDS_REL, "content": "# Clean Review\n"},
        tool_call_id="ok-linked",
        status="ok",
        result="ok",
        turn_provenance=tp,
    )
    assert (
        system.completion_gate(
            session_id="sa-real-wt",
            turn_id="turn-real-wt",
            coding=True,
            changed_paths=[STANDARDS_REL],
            turn_provenance=tp,
        )
        is None
    )


def test_static_code_reviewer_mentioning_test_files_needs_no_pytest_while_explicit_qa_run_does(
    system: NervousSystem,
    monkeypatch: pytest.MonkeyPatch,
):
    reviewer_goal = (
        f"Read-only code review in `{SYNTHETIC_WT_POSIX}`. Inspect `src/engine.py` and "
        "`tests/test_engine.py` for standards compliance; do not modify source or tests. "
        f"Write your review report to `{STANDARDS_POSIX}`."
    )
    qa_goal = (
        f"Read-only QA review in `{SYNTHETIC_WT_POSIX}`. Do not modify application source or tests. "
        f"Run pytest on `tests/test_engine.py` and write your review report to `{SPEC_POSIX}`."
    )
    rev_intent = _FakeTaskIntent(
        actor_session_id="sa-static-rev",
        parent_session_id="parent-1",
        assignment_id="assign-static-rev",
        goal_text=reviewer_goal,
    )
    qa_intent = _FakeTaskIntent(
        actor_session_id="sa-exec-qa",
        parent_session_id="parent-1",
        assignment_id="assign-exec-qa",
        goal_text=qa_goal,
    )
    _install_fake_task_intent_host(
        monkeypatch,
        {
            ("sa-static-rev", "parent-1"): rev_intent,
            ("sa-exec-qa", "parent-1"): qa_intent,
        },
    )

    # 1. Static reviewer performs 18 reads + 1 report write + 1 readback (0 pytest runs) -> passes!
    tp_rev = _subagent_provenance(
        session_id="sa-static-rev",
        turn_id="turn-static-rev",
        goal_text=reviewer_goal,
        authorized_roots=[SYNTHETIC_WT_POSIX],
    )
    system.start_turn(
        user_message=reviewer_goal,
        session_id="sa-static-rev",
        parent_session_id="parent-1",
        turn_id="turn-static-rev",
        task_intent=rev_intent,
        turn_provenance=tp_rev,
    )
    for idx in range(18):
        system.observe_tool_call(
            session_id="sa-static-rev",
            turn_id="turn-static-rev",
            tool_name="read_file",
            args={"path": f"src/file_{idx}.py"},
            tool_call_id=f"sr-{idx}",
            status="ok",
            result="x = 1\n",
            turn_provenance=tp_rev,
        )
    system.observe_tool_call(
        session_id="sa-static-rev",
        turn_id="turn-static-rev",
        tool_name="write_file",
        args={"path": STANDARDS_REL, "content": "# Static Standards Review\n"},
        tool_call_id="sr-write",
        status="ok",
        result="ok",
        turn_provenance=tp_rev,
    )
    assert (
        system.completion_gate(
            session_id="sa-static-rev",
            turn_id="turn-static-rev",
            coding=True,
            changed_paths=[STANDARDS_REL],
            turn_provenance=tp_rev,
        )
        is None
    )

    # 2. Explicit QA prompt ("Run pytest ...") requires verified_test_passes > 0 before completion.
    tp_qa = _subagent_provenance(
        session_id="sa-exec-qa",
        turn_id="turn-exec-qa",
        goal_text=qa_goal,
        authorized_roots=[SYNTHETIC_WT_POSIX],
    )
    system.start_turn(
        user_message=qa_goal,
        session_id="sa-exec-qa",
        parent_session_id="parent-1",
        turn_id="turn-exec-qa",
        task_intent=qa_intent,
        turn_provenance=tp_qa,
    )
    system.observe_tool_call(
        session_id="sa-exec-qa",
        turn_id="turn-exec-qa",
        tool_name="write_file",
        args={"path": SPEC_REL, "content": "# QA Report\n"},
        tool_call_id="qa-write",
        status="ok",
        result="ok",
        turn_provenance=tp_qa,
    )
    missing_test = system.completion_gate(
        session_id="sa-exec-qa",
        turn_id="turn-exec-qa",
        coding=True,
        changed_paths=[SPEC_REL],
        turn_provenance=tp_qa,
    )
    assert missing_test is not None and missing_test["action"] == "continue"
    assert "verification/test has not passed" in missing_test["message"]

    system.observe_tool_call(
        session_id="sa-exec-qa",
        turn_id="turn-exec-qa",
        tool_name="terminal",
        args={"command": "pytest -q tests/test_engine.py"},
        tool_call_id="qa-test",
        status="ok",
        result='{"exit_code": 0, "output": "2 passed in 0.01s", "error": null}',
        turn_provenance=tp_qa,
    )
    assert (
        system.completion_gate(
            session_id="sa-exec-qa",
            turn_id="turn-exec-qa",
            coding=True,
            changed_paths=[SPEC_REL],
            turn_provenance=tp_qa,
        )
        is None
    )

