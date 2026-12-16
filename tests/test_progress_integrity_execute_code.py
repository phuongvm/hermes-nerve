"""Red-loop suite for dual-stage ``execute_code`` classification (Slice 2 / Module B).

Stage 1 (``classify_pre_call``) inspects the script statically via ``ast.parse``
and may *admit* an ``execute_code`` call through the progress guard. It never
awards progress credit. Stage 2 (``classify_post_call``) awards credit only from
execution evidence: a ``_hermes_execution_receipt`` or a pre/post SHA-256 digest
delta on a target file plus the test runner exit status.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from hermes_nerve import progress_integrity as pi
from hermes_nerve.progress_integrity import (
    MAX_UNVERIFIED_DYNAMIC_PASSES,
    SYSTEM_DELIVERY_RE,
    TERMINAL_RELEASE_PREFIXES,
    ToolSemantics,
    classify_post_call,
    classify_pre_call,
    file_digests,
    tool_kind,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def target(tmp_path: Path) -> Path:
    path = tmp_path / "target.py"
    path.write_text("x = 1\n", encoding="utf-8")
    return path


def _pre(target: Path) -> dict[str, str]:
    return file_digests((str(target),))


def test_tool_semantics_is_frozen_value_object_with_spec_fields():
    sem = ToolSemantics(is_mutation=True, is_test=True, mutated_paths=("a.py",), test_passed=True, exit_code=0)
    assert sem.primary_kind == "mutation"
    assert ToolSemantics(is_test=True).primary_kind == "test"
    assert ToolSemantics(is_read=True).primary_kind == "read"
    assert ToolSemantics(is_search=True).primary_kind == "search"
    assert ToolSemantics(is_release_action=True).primary_kind == "mutation"
    assert ToolSemantics().primary_kind == ""
    with pytest.raises((AttributeError, TypeError)):
        sem.is_mutation = False  # type: ignore[misc]


def test_stage1_pre_call_ast_admits_without_premature_credit(target: Path):
    code = f"write_file({str(target)!r}, 'y = 2\\n')"
    pre = classify_pre_call("execute_code", {"code": code})
    assert pre.is_mutation is True
    assert pre.dynamic_mutation_intent is False
    assert str(target).replace("\\", "/") in pre.mutated_paths
    # Stage 1 is advisory only: there is no execution evidence, so no credit flags.
    assert pre.test_passed is False
    assert pre.exit_code is None

    # Each static write form is recognised.
    for snippet in (
        "patch('a.py', 'old', 'new')",
        "open('a.py', 'w').write('x')",
        "with open('a.py', mode='w') as fh: fh.write('x')",
        "Path('a.py').write_text('x')",
        "from pathlib import Path\np = Path('a.py')\np.write_bytes(b'x')",
    ):
        assert classify_pre_call("execute_code", {"code": snippet}).is_mutation is True, snippet

    # A pure read script is not a mutation and not dynamic.
    read_only = classify_pre_call("execute_code", {"code": "print(open('a.py').read())"})
    assert read_only.is_mutation is False
    assert read_only.dynamic_mutation_intent is False
    assert read_only.is_read is True

    # Unparseable code is never admitted as a mutation.
    assert classify_pre_call("execute_code", {"code": "def (:"}).is_mutation is False


def test_dead_branch_and_caught_exception_get_zero_credit(target: Path):
    before = _sha(target)
    pre_digests = _pre(target)

    dead = f"if False:\n    write_file({str(target)!r}, 'y = 2\\n')\n"
    # Stage 1 may still admit (it is advisory) ...
    assert classify_pre_call("execute_code", {"code": dead}).is_mutation is True
    # ... but Stage 2 sees no digest delta, so zero credit.
    post = classify_post_call(
        "execute_code", {"code": dead}, result={"exit_code": 0, "output": ""},
        pre_digests=pre_digests, requested=(str(target),),
    )
    assert post.is_mutation is False
    assert post.mutated_paths == ()
    assert post.is_test is False
    assert _sha(target) == before

    raised = (
        "raise RuntimeError('boom')\n"
        f"write_file({str(target)!r}, 'y = 2\\n')\n"
    )
    post = classify_post_call(
        "execute_code", {"code": raised},
        result={"exit_code": 1, "output": "Traceback (most recent call last): RuntimeError: boom"},
        pre_digests=pre_digests, requested=(str(target),),
    )
    assert post.is_mutation is False
    assert post.test_passed is False
    assert post.exit_code == 1


def test_failed_or_unreached_pytest_gets_zero_test_credit(target: Path):
    pre_digests = _pre(target)
    code = (
        "import subprocess\n"
        "subprocess.run(['python', '-m', 'pytest', '-q', 'tests/'])\n"
    )
    pre = classify_pre_call("execute_code", {"code": code})
    assert pre.is_test is True

    failed = classify_post_call(
        "execute_code", {"code": code},
        result={"exit_code": 1, "output": "1 failed, 2 passed"},
        pre_digests=pre_digests, requested=(str(target),),
    )
    assert failed.is_test is True
    assert failed.test_passed is False
    assert failed.exit_code == 1

    # Exception before the runner is reached: exit != 0 and no summary line.
    unreached = classify_post_call(
        "execute_code", {"code": "raise SystemExit(2)\n" + code},
        result={"exit_code": 2, "output": ""},
        pre_digests=pre_digests, requested=(str(target),),
    )
    assert unreached.test_passed is False

    # A zero exit that ran no tests proves nothing either.
    empty = classify_post_call(
        "execute_code", {"code": code},
        result={"exit_code": 0, "output": "no tests ran in 0.01s"},
        pre_digests=pre_digests, requested=(str(target),),
    )
    assert empty.test_passed is False


def test_multi_effect_script_credits_both_mutation_and_test(target: Path):
    pre_digests = _pre(target)
    code = (
        f"write_file({str(target)!r}, 'y = 2\\n')\n"
        "import subprocess\n"
        "subprocess.run(['python', '-m', 'pytest', '-q'])\n"
    )
    # Simulate kernel execution: the target really changes on disk.
    target.write_text("y = 2\n", encoding="utf-8")
    post = classify_post_call(
        "execute_code", {"code": code},
        result={"exit_code": 0, "output": "3 passed in 0.12s"},
        pre_digests=pre_digests, requested=(str(target),),
    )
    assert post.is_mutation is True
    assert post.is_test is True
    assert post.test_passed is True
    assert post.exit_code == 0
    assert post.mutated_paths == (str(target).replace("\\", "/"),)
    assert post.primary_kind == "mutation"


def test_stage2_prefers_execution_receipt_when_present(target: Path):
    pre_digests = _pre(target)
    code = "run_something()"  # opaque to Stage 1
    assert classify_pre_call("execute_code", {"code": code}).is_mutation is False
    receipt = {
        "_hermes_execution_receipt": {
            "tool_calls": [
                {"tool": "write_file", "path": str(target), "ok": True},
                {"tool": "terminal", "command": "python -m pytest -q", "exit_code": 0,
                 "output": "2 passed in 0.03s"},
            ]
        },
        "exit_code": 0,
        "output": "",
    }
    # Receipt says the file was written but the disk digest did not change:
    # digest evidence wins for mutation credit (receipt is corroborating only).
    post = classify_post_call(
        "execute_code", {"code": code}, result=json.dumps(receipt),
        pre_digests=pre_digests, requested=(str(target),),
    )
    assert post.is_mutation is False
    assert post.is_test is True and post.test_passed is True

    target.write_text("changed\n", encoding="utf-8")
    post = classify_post_call(
        "execute_code", {"code": code}, result=receipt,
        pre_digests=pre_digests, requested=(str(target),),
    )
    assert post.is_mutation is True
    assert post.mutated_paths == (str(target).replace("\\", "/"),)


def test_dynamic_getattr_write_without_target_hash_delta_blocks_after_two_passes(target: Path):
    assert MAX_UNVERIFIED_DYNAMIC_PASSES == 2
    code = (
        "from pathlib import Path\n"
        "p = Path(target_name)\n"
        "getattr(p, 'write_text')('x')\n"
    )
    pre = classify_pre_call("execute_code", {"code": code})
    assert pre.dynamic_mutation_intent is True
    assert pre.is_mutation is False  # dynamic intent is not a proven static write

    # Admission policy: two unverified dynamic passes are tolerated, the third is not.
    assert pi.dynamic_admission_allowed(0) is True
    assert pi.dynamic_admission_allowed(1) is True
    assert pi.dynamic_admission_allowed(2) is False

    # Stage 2 with no digest delta: zero mutation credit, dynamic intent carried.
    pre_digests = _pre(target)
    post = classify_post_call(
        "execute_code", {"code": code}, result={"exit_code": 0, "output": ""},
        pre_digests=pre_digests, requested=(str(target),),
    )
    assert post.is_mutation is False
    assert post.dynamic_mutation_intent is True


def test_terminal_release_prefixes():
    assert TERMINAL_RELEASE_PREFIXES == (
        "git status", "git add", "git commit", "git push", "git tag", "openspec archive",
    )
    for cmd in (
        "git status --porcelain=v2",
        "git add -A",
        "git commit -m 'feat: x'",
        "git push origin HEAD:main",
        "git tag v1.0.0",
        "openspec archive my-change --skip-specs",
        "cd /repo && git commit -m x",
    ):
        sem = classify_pre_call("terminal", {"command": cmd})
        assert sem.is_release_action is True, cmd
        assert sem.primary_kind == "mutation", cmd
        assert tool_kind("terminal", {"command": cmd}) == "mutation", cmd
    not_release = classify_pre_call("terminal", {"command": "git log --oneline -3"})
    assert not_release.is_release_action is False
    assert tool_kind("terminal", {"command": "git log --oneline -3"}) == ""


def test_system_delivery_re():
    assert SYSTEM_DELIVERY_RE.search("[Continuing toward your standing goal] do the thing")
    assert SYSTEM_DELIVERY_RE.search("[Continuing toward this kanban task] card-123")
    assert SYSTEM_DELIVERY_RE.search("[System] heartbeat")
    assert not SYSTEM_DELIVERY_RE.search("Continuing toward your standing goal without a bracket")
    assert not SYSTEM_DELIVERY_RE.search("[Continuing toward your standing goals] plural is not the marker")
    assert pi.change_required("[Continuing toward your standing goal] fix app/calc.py") is False
    assert pi.requested_paths("[Continuing toward this kanban task] fix app/calc.py") == ()


def test_tool_kind_execute_code_never_returns_empty_for_write_or_test():
    assert tool_kind("execute_code", {"code": "write_file('a.py', 'x')"}) == "mutation"
    assert tool_kind("execute_code", {"code": "import subprocess; subprocess.run(['pytest'])"}) == "test"
    assert tool_kind("execute_code", {"code": "write_file('a.py', 'x'); run('pytest')"}) == "mutation"
    assert tool_kind("execute_code", {"code": "print(read_file('a.py'))"}) == "read"
    # Direct subprocess invocations are recognised, not just helper names.
    # (String literal parsed by AST only; os.system is never executed.)
    assert tool_kind("execute_code", {"code": "import os; os.system('python -m pytest -q')"}) == "test"


def test_nervous_system_dual_stage_and_dynamic_budget_end_to_end(target: Path, monkeypatch: pytest.MonkeyPatch):
    from hermes_nerve import nervous
    from tests.test_nervous import ScriptedEngine

    events = target.parent / "events"
    events.mkdir()
    monkeypatch.setenv("HERMES_NERVE_NERVOUS_EVENTS", str(events / "nervous.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_OUTCOMES", str(events / "outcomes.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_SESSION_PROGRESS_LEDGER", str(events / "ledger.json"))
    monkeypatch.chdir(target.parent)

    ScriptedEngine.reset()
    system = nervous.NervousSystem(engine_factory=ScriptedEngine)
    system.configure(enabled=True, admission_enabled=False, mode="correct_next")
    system.start_turn(user_message="Fix target.py and run tests", session_id="e2e", turn_id="t1")

    # Trip local-progress-stall with 12 read-only calls.
    for idx in range(12):
        system.observe_tool_call(
            tool_name="read_file", args={"path": "target.py"}, status="ok",
            result="x = 1", error_message="", tool_call_id=f"r{idx}", session_id="e2e", turn_id="t1",
        )
    assert system.status(turn_id="t1")["progress_challenge_issued"] is True

    # Two dynamic write attempts that fail to change target.py on disk are admitted;
    # the third is blocked by the progress guard.
    dyn = {"code": "from pathlib import Path\ngetattr(Path(name), 'write_text')('x')\n"}
    for idx in range(2):
        cid = f"dyn-{idx}"
        assert system.before_tool_call(
            tool_name="execute_code", args=dyn, session_id="e2e", turn_id="t1", tool_call_id=cid,
        ) is None
        assert system.status(turn_id="t1")["relevant_mutation_attempts"] == 0
        system.observe_tool_call(
            tool_name="execute_code", args=dyn, status="ok",
            result={"exit_code": 0, "output": ""}, error_message="",
            tool_call_id=cid, session_id="e2e", turn_id="t1",
        )
    assert system.status(turn_id="t1")["unverified_dynamic_attempts"] == 2
    assert system.status(turn_id="t1")["relevant_mutation_attempts"] == 0
    blocked = system.before_tool_call(
        tool_name="execute_code", args=dyn, session_id="e2e", turn_id="t1", tool_call_id="dyn-2",
    )
    assert blocked is not None and blocked["action"] == "block"

    # A static write + pytest script is admitted by Stage 1 with zero premature credit,
    # and Stage 2 credits both mutation and test in one call when the file really changes.
    both = {"code": "write_file('target.py', 'x = 2\\n')\nimport subprocess\nsubprocess.run(['pytest', '-q'])\n"}
    assert system.before_tool_call(
        tool_name="execute_code", args=both, session_id="e2e", turn_id="t1", tool_call_id="both",
    ) is None
    assert system.status(turn_id="t1")["relevant_mutation_attempts"] == 0
    assert system.status(turn_id="t1")["verified_test_passes"] == 0

    target.write_text("x = 2\n", encoding="utf-8")
    system.observe_tool_call(
        tool_name="execute_code", args=both, status="ok",
        result={"exit_code": 0, "output": "1 passed in 0.01s"}, error_message="",
        tool_call_id="both", session_id="e2e", turn_id="t1",
    )
    state = system.status(turn_id="t1")
    assert state["relevant_mutation_attempts"] == 1
    assert state["verified_test_passes"] == 1
    assert system.completion_gate(
        turn_id="t1", session_id="e2e", coding=True, changed_paths=["target.py"], final_response="Done",
    ) is None


def test_dynamic_ast_execute_code_test_runners_recognized_in_stage1_and_guarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from hermes_nerve import nervous

    # Historical #782170 pattern: ThreadPoolExecutor.map(lambda x: terminal(env + x[1] + ')'), jobs)
    code_782170 = (
        "from hermes_tools import terminal\n"
        "from concurrent.futures import ThreadPoolExecutor\n"
        "w = 'O:/workspaces/.worktrees/wt-nerve-peer-'\n"
        "env = '(export HERMES_HOME=$(mktemp -d \"O:/tmp/nerve.XXXX\") && test -d \"$HERMES_HOME\" && unset PYTHONPATH && '\n"
        "py = 'O:/workspaces/oss/hermes-agent/.venv/Scripts/python.exe -B -E '\n"
        "cmd = 'export HERMES_TASK_INTENT_HOST=O:/workspaces/oss/hermes-agent && ' + py + '-m pytest -p no:cacheprovider -q tests/test_nervous.py'\n"
        "gate = '\"C:/Program Files/PowerShell/7/pwsh.exe\" -NoProfile -File O:/workspaces/scripts/daily-sync-watchdog.ps1 -GateOnly -Target ' + w + 'progress'\n"
        "jobs = [('baseline', cmd), ('progress', cmd), ('progress', gate)]\n"
        "res = list(ThreadPoolExecutor(3).map(lambda x: terminal(env + x[1] + ')', workdir=w + x[0], timeout=195), jobs))\n"
        "print(terminal('printf \"%s\\\\n\" \"$HERMES_HOME\" && git diff --check && git --no-optional-locks status -sb', workdir=w + 'progress'))\n"
    )
    pre_782170 = classify_pre_call("execute_code", {"code": code_782170})
    assert pre_782170.is_test is True
    assert pre_782170.is_mutation is False
    assert pre_782170.dynamic_mutation_intent is False
    assert tool_kind("execute_code", {"code": code_782170}) == "test"

    valid_variants = (
        # Tuple-unpacked for-loop over variable container
        "from hermes_tools import terminal\n"
        "cmd = 'pytest -q tests/test_a.py'\n"
        "jobs = [('a', cmd), ('b', 'git diff --check')]\n"
        "for _, c in jobs:\n"
        "    terminal(c)\n",
        # List comprehension with tuple unpacking
        "from hermes_tools import terminal\n"
        "cmd = 'python -m pytest -q'\n"
        "jobs = [('a', cmd)]\n"
        "out = [terminal(c) for _, c in jobs]\n",
        # Constant integer subscript into container
        "from hermes_tools import terminal\n"
        "jobs = [('a', 'pytest -q'), ('b', 'echo hi')]\n"
        "terminal(jobs[0][1])\n",
        # f-string command composition (resolved and unresolved placeholder)
        "from hermes_tools import terminal\n"
        "py = 'python'\n"
        "terminal(f'{py} -m pytest -q {unknown_target()}')\n",
        # Subprocess argv list stored in variable and str.join
        "import subprocess\n"
        "argv = ['python', '-m', 'pytest', '-q']\n"
        "subprocess.run(argv)\n",
        "from hermes_tools import terminal\n"
        "terminal(' '.join(['pytest', '-q']))\n",
        # Outer subshell parens around single test command
        "from hermes_tools import terminal\n"
        "terminal('(pytest -q)')\n",
        # Benign str.replace(old, new) does not masquerade as Path.replace(target)
        "from hermes_tools import terminal\n"
        "raw = 'pytest --placeholder'\n"
        "c = raw.replace('--placeholder', '-q')\n"
        "terminal(c)\n",
        # Direct Python AST test runner entrypoints
        "import pytest\npytest.main(['-q', 'tests/'])\n",
        "import unittest\nunittest.main()\n",
    )
    for snippet in valid_variants:
        sem = classify_pre_call("execute_code", {"code": snippet})
        assert sem.is_test is True, snippet
        assert sem.is_mutation is False, snippet
        assert tool_kind("execute_code", {"code": snippet}) == "test", snippet

    # Stage 2 5-positional call compatibility with status="completed"
    post_ok = classify_post_call(
        "execute_code",
        {"code": "from hermes_tools import terminal\nterminal('pytest -q')\n"},
        "completed",
        '{"output": "5 passed in 0.01s", "exit_code": 0}',
        "",
    )
    assert post_ok.is_test is True
    assert post_ok.test_passed is True

    # Guard v3 GUARDED integration: admits 2 baseline tests (including #782170), blocks fake & 3rd test
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_NERVE_NERVOUS_EVENTS", str(tmp_path / "nervous.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_OUTCOMES", str(tmp_path / "outcomes.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_SESSION_PROGRESS_LEDGER", str(tmp_path / "ledger.json"))
    with nervous.NervousSystem(engine_factory=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline"))) as ns:
        ns.configure(
            enabled=True, admission_enabled=False, mode="correct_next",
            call_threshold=1.0, local_learning=False, policy_memory_enabled=False,
        )
        ns.start_turn(
            user_message="Refactor the parser subsystem across modules and run pytest.",
            session_id="s-guarded", turn_id="t-guarded",
        )
        for i in range(16):
            assert ns.before_tool_call(
                session_id="s-guarded", turn_id="t-guarded", tool_call_id=f"r-{i}",
                tool_name="read_file", args={"path": f"src/m_{i}.py"},
            ) is None
            ns.observe_tool_call(
                session_id="s-guarded", turn_id="t-guarded", tool_call_id=f"r-{i}",
                tool_name="read_file", args={"path": f"src/m_{i}.py"}, status="ok", result="ok",
            )
        assert ns.status(turn_id="t-guarded")["guard_phase"] == "GUARDED"

        # 1st baseline test: dynamic execute_code (#782170) -> ADMITTED
        assert ns.before_tool_call(
            session_id="s-guarded", turn_id="t-guarded", tool_call_id="b1",
            tool_name="execute_code", args={"code": code_782170},
        ) is None
        ns.observe_tool_call(
            session_id="s-guarded", turn_id="t-guarded", tool_call_id="b1",
            tool_name="execute_code", args={"code": code_782170},
            status="ok", result='{"output": "10 passed", "exit_code": 0}',
        )
        assert ns.status(turn_id="t-guarded")["guard_phase"] == "GUARDED"

        # Fake execute_code under GUARDED -> BLOCKED
        fake_verdict = ns.before_tool_call(
            session_id="s-guarded", turn_id="t-guarded", tool_call_id="bfake",
            tool_name="execute_code", args={"code": 'print("5 passed in 0.01s")'},
        )
        assert isinstance(fake_verdict, dict) and fake_verdict.get("action") == "block"

        # 2nd baseline test -> ADMITTED
        assert ns.before_tool_call(
            session_id="s-guarded", turn_id="t-guarded", tool_call_id="b2",
            tool_name="terminal", args={"command": "pytest -q tests/test_other.py"},
        ) is None
        ns.observe_tool_call(
            session_id="s-guarded", turn_id="t-guarded", tool_call_id="b2",
            tool_name="terminal", args={"command": "pytest -q tests/test_other.py"},
            status="ok", result='{"output": "1 failed", "exit_code": 1}',
        )

        # 3rd baseline test without mutation -> BLOCKED
        third_verdict = ns.before_tool_call(
            session_id="s-guarded", turn_id="t-guarded", tool_call_id="b3",
            tool_name="execute_code",
            args={"code": "from hermes_tools import terminal\nc = 'pytest -q tests/test_third.py'\nterminal(c)\n"},
        )
        assert isinstance(third_verdict, dict) and third_verdict.get("action") == "block"


def test_execute_code_negative_controls_reject_fake_tests_and_hidden_writes():
    pure_fakes = (
        'print("5 passed in 0.02s")',
        '# pytest\ndef run_fake():\n    print("5 passed in 0.01s")\nrun_fake()',
        'def main():\n    print("5 passed in 0.01s")\nmain()',
    )
    for code in pure_fakes:
        pre = classify_pre_call("execute_code", {"code": code})
        assert pre.is_test is False, code
        assert tool_kind("execute_code", {"code": code}) != "test", code
        post = classify_post_call(
            "execute_code", {"code": code}, "completed",
            '{"output": "5 passed in 0.01s", "exit_code": 0}', "",
        )
        assert post.is_test is False, code
        assert post.test_passed is False, code

    stdlib_mut_and_test = (
        'import shutil\nshutil.copy("a.py", "b.py")\nfrom hermes_tools import terminal\nterminal("pytest -q")',
        'from os import remove\nremove("a.py")\nfrom hermes_tools import terminal\nterminal("pytest -q")',
    )
    for code in stdlib_mut_and_test:
        pre = classify_pre_call("execute_code", {"code": code})
        assert pre.is_mutation is True, code
        assert pre.is_test is False, code
        assert pre.primary_kind == "mutation", code
        assert tool_kind("execute_code", {"code": code}) == "mutation", code

    write_disguised = (
        # Non-literal open mode
        'm = "w"\nopen("src/app.py", m).write("x")\nfrom hermes_tools import terminal\nterminal("pytest -q")',
        'm = "a"\nopen("src/app.py", mode=m)\nfrom hermes_tools import terminal\nterminal("pytest -q")',
        # Dynamic stdlib filesystem mutation path
        'import os\nos.makedirs(target_dir)\nfrom hermes_tools import terminal\nterminal("pytest -q")',
        # Shell-embedded writes, subshell deletions, release actions, masked exit codes, conditional smuggling
        'from hermes_tools import terminal\nterminal("echo x > src/app.py && pytest -q")',
        'from hermes_tools import terminal\nterminal("pytest -q && echo x > src/app.py")',
        'from hermes_tools import terminal\nterminal("(rm -rf foo && pytest -q)")',
        'from hermes_tools import terminal\nterminal("(touch src/app.py && pytest -q)")',
        'from hermes_tools import terminal\nterminal("git commit -m wip && pytest -q")',
        'from hermes_tools import terminal\nterminal("pytest -q || true")',
        'from hermes_tools import terminal\nif flag:\n    c = "echo x > src/app.py"\nelse:\n    c = "pytest -q"\nterminal(c)',
    )
    for code in write_disguised:
        pre = classify_pre_call("execute_code", {"code": code})
        assert pre.is_test is False, code
        assert tool_kind("execute_code", {"code": code}) != "test", code

    # Dynamic open mode specifically sets dynamic_mutation_intent=True
    dyn_open = classify_pre_call("execute_code", {"code": 'm = "w"\nopen("src/app.py", m)\n'})
    assert dyn_open.dynamic_mutation_intent is True
    assert dyn_open.is_read is False

    # Literal read open mode stays pure read
    lit_read = classify_pre_call("execute_code", {"code": 'open("src/app.py", "r").read()\n'})
    assert lit_read.is_read is True
    assert lit_read.is_mutation is False
    assert lit_read.dynamic_mutation_intent is False


def test_bounded_ast_resolver_resists_cycles_and_combinatorial_blowup():
    cyclic = "from hermes_tools import terminal\na = b\nb = a\nterminal(a)\n"
    sem_cyc = classify_pre_call("execute_code", {"code": cyclic})
    assert sem_cyc.is_test is False

    lines = ["from hermes_tools import terminal", "x0 = 'pytest -q '"]
    for i in range(1, 22):
        lines.append(f"x{i} = x{i - 1} + x{i - 1}")
    lines.append("terminal(x21)")
    sem_exp = classify_pre_call("execute_code", {"code": "\n".join(lines)})
    assert isinstance(sem_exp, ToolSemantics)


def test_execute_code_static_hardens_dynamic_write_evasions_and_list_concat():
    # 1. Static mutation + test runner is never is_test=True in Stage 1.
    static_mut_plus_test = (
        "import pytest\nopen('src/a.py', 'w').write('x=1')\npytest.main(['-q'])",
        "import subprocess, pathlib\npathlib.Path('src/a.py').write_text('x')\nsubprocess.run(['pytest', '-q'])",
        "import subprocess\nwrite_file('src/a.py', 'x')\nsubprocess.run(['pytest', '-q'])",
        "import io, pytest\nio.open('src/a.py', 'w').write('x')\npytest.main([])",
    )
    for code in static_mut_plus_test:
        pre = classify_pre_call("execute_code", {"code": code})
        assert pre.is_mutation is True, code
        assert pre.is_test is False, code
        assert tool_kind("execute_code", {"code": code}) == "mutation", code

    # 2(a)-(d). Dynamic write evasions combined with pytest.main / subprocess test runners.
    dynamic_evasions = (
        # (a) getattr with non-literal attribute or resolved write/exec/runner attribute
        "import subprocess, pathlib\ngetattr(pathlib.Path('a'), 'write_' + 'text')('x')\nsubprocess.run(['pytest'])",
        "import pytest, pathlib\nattr = 'write_text'\ngetattr(pathlib.Path('a'), attr)('x')\npytest.main(['-q'])",
        "import builtins, pytest\ngetattr(builtins, 'open')('src/a.py', 'w').write('x')\npytest.main(['-q'])",
        # (b) exec, eval, compile, __import__, importlib / import_module
        "import pytest\nexec(\"open('src/a.py', 'w').write('x')\")\npytest.main(['-q'])",
        "import pytest\neval(compile(\"__import__('os').remove('a')\", 'x', 'eval'))\npytest.main([])",
        "import pytest\n__import__('os').remove('src/a.py')\npytest.main(['-q'])",
        "import importlib, pytest\nimportlib.import_module('os').remove('a')\npytest.main([])",
        "from importlib import import_module\nimport pytest\nimport_module('shutil').rmtree('a')\npytest.main([])",
        # (c) open or _STATIC_WRITE_HELPERS referenced as a bare ast.Name value
        "import pytest\nf = open\nf('src/a.py', 'w').write('x')\npytest.main(['-q'])",
        "import subprocess\nwf = write_file\nwf('src/a.py', 'x')\nsubprocess.run(['pytest', '-q'])",
        "import pytest\n[patch][0]('src/a.py', 'old', 'new')\npytest.main(['-q'])",
        # (d) inline interpreter code invocations in resolved shell/subprocess commands
        "import subprocess\nsubprocess.run(['python', '-c', \"open('src/a.py','w').write('x')\"])\nsubprocess.run(['pytest'])",
        "import subprocess\nsubprocess.run('python3 -c \"import os; os.remove(\\'a\\')\" && pytest -q', shell=True)",
        "import subprocess\nsubprocess.run(['py', '-3', '-c', \"open('a.py','w').write('x')\"])\nsubprocess.run(['pytest'])",
        "import subprocess\nsubprocess.run(['pwsh', '-NoProfile', '-Command', 'Set-Content a.py x'])\nsubprocess.run(['pytest'])",
        "import subprocess\nsubprocess.run(['pwsh', '-c', 'Remove-Item a.py'])\nsubprocess.run(['pytest'])",
        "import subprocess\nsubprocess.run(['node', '-e', \"require('fs').writeFileSync('a.py','x')\"])\nsubprocess.run(['pytest'])",
        "import subprocess\nsubprocess.run(['ruby', '-e', \"File.write('a.py','x')\"])\nsubprocess.run(['pytest'])",
        "import subprocess\nsubprocess.run(['perl', '-e', \"unlink 'a.py'\"])\nsubprocess.run(['pytest'])",
    )
    for code in dynamic_evasions:
        pre = classify_pre_call("execute_code", {"code": code})
        assert pre.dynamic_mutation_intent is True, code
        assert pre.is_test is False, code
        assert tool_kind("execute_code", {"code": code}) != "test", code

    # Variable-held fs module and piped tee writer are also rejected as tests.
    extra_hidden_writes = (
        "import os, pytest\nm = os\nm.remove('a')\npytest.main([])",
        "import subprocess\nsubprocess.run('python -m pytest | tee src/a.py', shell=True)",
    )
    for code in extra_hidden_writes:
        pre = classify_pre_call("execute_code", {"code": code})
        assert pre.is_test is False, code
        assert tool_kind("execute_code", {"code": code}) != "test", code

    # List + list concatenation resolves cleanly and stays bounded; benign constructs do not false-positive.
    benign_tests = (
        "import subprocess\nbase = ['python', '-m', 'pytest']\nargs = base + ['-q', 'tests/test_x.py']\nr = subprocess.run(args)\n",
        "import subprocess\nargs = ['python', '-m', 'pytest']\nargs += ['-q', 'tests/test_x.py']\nsubprocess.run(args)\n",
        "import re, subprocess\npat = re.compile(r'\\d+ passed')\nr = subprocess.run(['python', '-m', 'pytest', '-c', 'pyproject.toml', '-q'])\nprint(getattr(r, 'returncode', 1))\n",
    )
    for code in benign_tests:
        pre = classify_pre_call("execute_code", {"code": code})
        assert pre.is_test is True, code
        assert pre.is_mutation is False, code
        assert pre.dynamic_mutation_intent is False, code
        assert tool_kind("execute_code", {"code": code}) == "test", code

    # List + list concatenation composing python -c is still caught as dynamic inline interpreter code.
    composed_inline = (
        "import subprocess\nbase = ['python']\nsubprocess.run(base + ['-c', \"open('a.py','w').write('x')\"])\nsubprocess.run(['pytest'])\n"
    )
    pre_inline = classify_pre_call("execute_code", {"code": composed_inline})
    assert pre_inline.dynamic_mutation_intent is True
    assert pre_inline.is_test is False

    # Boundedness under repeated list doubling.
    list_lines = ["import subprocess", "a0 = ['pytest', '-q']"]
    for i in range(1, 20):
        list_lines.append(f"a{i} = a{i - 1} + a{i - 1}")
    list_lines.append("subprocess.run(a19)")
    assert isinstance(classify_pre_call("execute_code", {"code": "\n".join(list_lines)}), ToolSemantics)
