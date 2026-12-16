"""Red-loop suite for ``SessionProgressLedger`` transport-drop inheritance (Slice 2 / Module B).

A turn that already proved a task-relevant mutation and a passing test must not
lose that evidence when the upstream stream drops (``TRANSPORT_ABORTED``) or the
watchdog cuts the turn (``WATCHDOG_ABORTED``). The retry turn inherits the
counters only when goal, target paths, repository tree and every mutated file
digest still match; any drift, new prompt, failing test or TTL expiry resets
the counters to zero and purges the record.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from hermes_nerve import nervous
from hermes_nerve.session_progress_ledger import (
    LEDGER_TTL_SECONDS,
    LedgerKey,
    SessionProgressLedger,
    SessionProgressRecord,
)
from tests.test_nervous import ScriptedEngine

GOAL = "Fix app/calc.py and run the tests"
PASSING = '{"output":"2 passed in 0.01s","exit_code":0,"error":null}'
FAILING = '{"output":"1 failed, 1 passed in 0.01s","exit_code":1,"error":null}'


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    events = tmp_path / "events"
    events.mkdir()
    monkeypatch.setenv("HERMES_NERVE_NERVOUS_EVENTS", str(events / "nervous.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_OUTCOMES", str(events / "outcomes.jsonl"))
    monkeypatch.setenv("HERMES_NERVE_SESSION_PROGRESS_LEDGER", str(events / "session-progress-ledger.json"))
    root = tmp_path / "repo"
    (root / "app").mkdir(parents=True)
    (root / "app" / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    monkeypatch.chdir(root)
    return root


def _system(clock=None) -> nervous.NervousSystem:
    ScriptedEngine.reset()
    kwargs = {"engine_factory": ScriptedEngine}
    if clock is not None:
        kwargs["clock"] = clock
    system = nervous.NervousSystem(**kwargs)
    system.configure(enabled=True, admission_enabled=False, mode="correct_next")
    return system


def _verified_work(system: nervous.NervousSystem, repo: Path, sid: str, tid: str) -> None:
    system.start_turn(user_message=GOAL, session_id=sid, turn_id=tid)
    (repo / "app" / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    system.observe_tool_call(
        tool_name="write_file", args={"path": "app/calc.py", "content": "def add(a, b): return a + b"},
        status="ok", result="written", error_message="", tool_call_id=f"{tid}-w",
        session_id=sid, turn_id=tid,
    )
    system.observe_tool_call(
        tool_name="terminal", args={"command": "python -m pytest -q"},
        status="ok", result=PASSING, error_message="", tool_call_id=f"{tid}-t",
        session_id=sid, turn_id=tid,
    )
    state = system.status(turn_id=tid)
    assert state["relevant_mutation_attempts"] == 1
    assert state["verified_test_passes"] == 1


def _counters(system: nervous.NervousSystem, tid: str) -> tuple[int, int, bool]:
    state = system.status(turn_id=tid)
    return state["relevant_mutation_attempts"], state["verified_test_passes"], bool(state["inherited_from_ledger"])


def test_ledger_key_and_record_are_value_objects_with_schema_v1():
    key = LedgerKey(session_id="s", goal_hash="g", target_paths_digest="t", repo_tree_sha="r")
    with pytest.raises((AttributeError, TypeError)):
        key.session_id = "x"  # type: ignore[misc]
    record = SessionProgressRecord(
        key=key, relevant_mutation_attempts=1, verified_test_passes=2,
        mutated_path_hashes={"app/calc.py": "abc"}, last_turn_outcome="TRANSPORT_ABORTED",
        verified_at_epoch=1000.0, expires_at_epoch=1000.0 + LEDGER_TTL_SECONDS,
    )
    assert record.schema_version == 1
    assert LEDGER_TTL_SECONDS == 7200.0
    assert SessionProgressRecord.from_dict(record.as_dict()) == record
    assert record.expired(now=999.0) is False
    assert record.expired(now=1000.0 + LEDGER_TTL_SECONDS) is True


def test_transport_aborted_turn_inherits_verified_passes_on_matching_tree(repo: Path):
    system = _system()
    _verified_work(system, repo, "s1", "t1")
    system.abort_turn(session_id="s1", turn_id="t1", outcome="TRANSPORT_ABORTED")
    assert system.status(session_id="s1")["last_turn_outcome"] == "TRANSPORT_ABORTED"

    # Retry turn: identical prompt, identical tree -> counters inherited, gate passes.
    system.start_turn(user_message=GOAL, session_id="s1", turn_id="t2")
    assert _counters(system, "t2") == (1, 1, True)
    assert system.completion_gate(
        turn_id="t2", session_id="s1", coding=True, changed_paths=["app/calc.py"], final_response="Done",
    ) is None

    # Watchdog abort followed by a standing-goal continuation also inherits.
    system.abort_turn(session_id="s1", turn_id="t2", outcome="WATCHDOG_ABORTED")
    system.start_turn(
        user_message="[Continuing toward your standing goal] " + GOAL, session_id="s1", turn_id="t3",
    )
    assert _counters(system, "t3") == (1, 1, True)

    # A normally COMPLETED turn followed by a brand-new prompt does not inherit.
    system.finish_turn(session_id="s1", turn_id="t3", assistant_response="done")
    assert system.status(session_id="s1")["last_turn_outcome"] == "COMPLETED"
    system.start_turn(user_message=GOAL, session_id="s1", turn_id="t4")
    assert _counters(system, "t4") == (0, 0, False)


def test_same_session_new_user_prompt_invalidates_ledger(repo: Path):
    system = _system()
    _verified_work(system, repo, "s2", "t1")
    system.abort_turn(session_id="s2", turn_id="t1", outcome="TRANSPORT_ABORTED")

    # Different target paths -> invalidated.
    system.start_turn(user_message="Fix app/other.py and run the tests", session_id="s2", turn_id="t2")
    assert _counters(system, "t2") == (0, 0, False)
    assert SessionProgressLedger().lookup("s2") is None
    blocked = system.completion_gate(
        turn_id="t2", session_id="s2", coding=True, changed_paths=["app/other.py"], final_response="Done",
    )
    assert blocked is not None and blocked["action"] == "continue"

    # Same target paths but a different objective -> invalidated as well.
    _verified_work(system, repo, "s2", "t3")
    system.abort_turn(session_id="s2", turn_id="t3", outcome="TRANSPORT_ABORTED")
    system.start_turn(user_message="Refactor app/calc.py for readability", session_id="s2", turn_id="t4")
    assert _counters(system, "t4") == (0, 0, False)
    assert SessionProgressLedger().lookup("s2") is None


def test_file_modification_after_test_pass_invalidates_ledger(repo: Path):
    system = _system()
    _verified_work(system, repo, "s3", "t1")
    system.abort_turn(session_id="s3", turn_id="t1", outcome="TRANSPORT_ABORTED")
    assert SessionProgressLedger().lookup("s3") is not None

    (repo / "app" / "calc.py").write_text("def add(a, b):\n    return a + b + 1\n", encoding="utf-8")
    system.start_turn(user_message=GOAL, session_id="s3", turn_id="t2")
    assert _counters(system, "t2") == (0, 0, False)
    assert SessionProgressLedger().lookup("s3") is None


def test_unrelated_tracked_file_drift_invalidates_ledger_s01(repo: Path):
    import subprocess

    other = repo / "app" / "other.py"
    other.write_text("def helper():\n    return 1\n", encoding="utf-8")

    # 1. Non-git workspace counterexample (findings-slice2-v1.md S-01):
    system = _system()
    _verified_work(system, repo, "s-nongit", "t1")
    system.abort_turn(session_id="s-nongit", turn_id="t1", outcome="TRANSPORT_ABORTED")
    assert SessionProgressLedger().lookup("s-nongit") is not None
    other.write_text("def helper():\n    return 2\n", encoding="utf-8")
    system.start_turn(user_message=GOAL, session_id="s-nongit", turn_id="t2")
    assert _counters(system, "t2") == (0, 0, False)
    assert SessionProgressLedger().lookup("s-nongit") is None

    # 2. Governed Git repository with tracked app/calc.py and app/other.py:
    (repo / "app" / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    other.write_text("def helper():\n    return 1\n", encoding="utf-8")
    for cmd in (
        ["git", "init"],
        ["git", "config", "user.email", "test@example.com"],
        ["git", "config", "user.name", "Test"],
        ["git", "add", "app/calc.py", "app/other.py"],
        ["git", "commit", "-m", "initial"],
    ):
        subprocess.run(cmd, cwd=repo, check=True, capture_output=True, text=True)

    _verified_work(system, repo, "s-git", "t3")
    system.abort_turn(session_id="s-git", turn_id="t3", outcome="TRANSPORT_ABORTED")
    assert SessionProgressLedger().lookup("s-git") is not None

    # Modify unrelated tracked file app/other.py -> must invalidate ledger and reset counters.
    other.write_text("def helper():\n    return 99\n", encoding="utf-8")
    system.start_turn(user_message=GOAL, session_id="s-git", turn_id="t4")
    state = system.status(turn_id="t4")
    assert state["relevant_mutation_attempts"] == 0
    assert state["verified_test_passes"] == 0
    assert _counters(system, "t4") == (0, 0, False)
    assert SessionProgressLedger().lookup("s-git") is None



def test_failed_test_run_resets_verified_passes_and_purges_ledger(repo: Path):
    system = _system()
    _verified_work(system, repo, "s5", "t1")
    system.observe_tool_call(
        tool_name="terminal", args={"command": "python -m pytest -q"},
        status="ok", result=FAILING, error_message="", tool_call_id="t1-fail",
        session_id="s5", turn_id="t1",
    )
    assert system.status(turn_id="t1")["verified_test_passes"] == 0
    system.abort_turn(session_id="s5", turn_id="t1", outcome="TRANSPORT_ABORTED")
    system.start_turn(user_message=GOAL, session_id="s5", turn_id="t2")
    # The mutation is still real, but verification must be re-established.
    assert _counters(system, "t2")[1] == 0


def test_ledger_ttl_expiry_and_restart_persistence(repo: Path):
    base = time.time()
    system = _system(clock=lambda: base)
    _verified_work(system, repo, "s4", "t1")
    system.abort_turn(session_id="s4", turn_id="t1", outcome="TRANSPORT_ABORTED")

    ledger_path = Path(__import__("os").environ["HERMES_NERVE_SESSION_PROGRESS_LEDGER"])
    assert ledger_path.exists()
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    record = raw["records"]["s4"]
    assert record["schema_version"] == 1
    assert record["last_turn_outcome"] == "TRANSPORT_ABORTED"
    assert record["expires_at_epoch"] - record["verified_at_epoch"] == LEDGER_TTL_SECONDS
    assert record["key"]["session_id"] == "s4"
    assert set(record["mutated_path_hashes"]) == {"app/calc.py"}

    # Process restart: a fresh NervousSystem reads the persisted record.
    restarted = _system(clock=lambda: base + 10.0)
    restarted.start_turn(user_message=GOAL, session_id="s4", turn_id="t2")
    assert _counters(restarted, "t2") == (1, 1, True)
    restarted.abort_turn(session_id="s4", turn_id="t2", outcome="TRANSPORT_ABORTED")

    # TTL expiry: exactly 7200s after verification the record is dead.
    expired = _system(clock=lambda: base + 10.0 + LEDGER_TTL_SECONDS)
    expired.start_turn(user_message=GOAL, session_id="s4", turn_id="t3")
    assert _counters(expired, "t3") == (0, 0, False)
    assert SessionProgressLedger(clock=lambda: base + 10.0 + LEDGER_TTL_SECONDS).lookup("s4") is None
