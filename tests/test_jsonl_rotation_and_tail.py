"""TDD and contract tests for Task 3.4 (RB-2): Nerve 4 MiB x 2 JSONL rotation defaults,
Windows WinError 32 jittered retry + copy-truncate fallback, EOF-seeking tail_jsonl(),
and hot-path reader migrations preserving NERVE-INV-6.
"""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path

import pytest

from hermes_nerve import experience, jsonl, ledger, nervous, outcomes, policy_memory


def test_default_rotation_caps_are_4mib_and_2_backups(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HERMES_NERVE_JSONL_MAX_BYTES", raising=False)
    monkeypatch.delenv("HERMES_NERVE_JSONL_MAX_BACKUPS", raising=False)

    assert jsonl.DEFAULT_MAX_BYTES == 4 * 1024 * 1024
    assert jsonl.DEFAULT_MAX_BACKUPS == 2
    assert jsonl._rotation_limits() == (4 * 1024 * 1024, 2)


def test_rotation_retries_transient_winerror32_and_succeeds_when_lock_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HERMES_NERVE_JSONL_MAX_BYTES", "256")
    monkeypatch.setenv("HERMES_NERVE_JSONL_MAX_BACKUPS", "2")

    target = tmp_path / "events.jsonl"
    jsonl.append_jsonl(target, {"seq": 1, "blob": "a" * 300})
    assert target.stat().st_size >= 256

    real_replace = os.replace
    attempts = []
    sleeps = []

    def flaky_replace(src, dst):
        attempts.append((Path(src).name, Path(dst).name))
        if len(attempts) < 3:
            err = PermissionError(errno.EACCES, "The process cannot access the file", str(src))
            err.winerror = 32  # type: ignore[attr-defined]
            raise err
        return real_replace(src, dst)

    monkeypatch.setattr(jsonl.os, "replace", flaky_replace)
    monkeypatch.setattr(jsonl.time, "sleep", lambda s: sleeps.append(s))

    jsonl.append_jsonl(target, {"seq": 2, "blob": "b" * 20})

    assert len(attempts) == 3
    assert len(sleeps) == 2
    assert all(0.009 <= s <= 0.035 for s in sleeps), sleeps
    assert [r["seq"] for r in jsonl.read_jsonl(tmp_path / "events.jsonl.1")] == [1]
    assert [r["seq"] for r in jsonl.read_jsonl(target)] == [2]


def test_rotation_copy_truncate_fallback_under_persistent_winerror32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HERMES_NERVE_JSONL_MAX_BYTES", "300")
    monkeypatch.setenv("HERMES_NERVE_JSONL_MAX_BACKUPS", "2")
    monkeypatch.setattr(jsonl.time, "sleep", lambda _s: None)

    target = tmp_path / "nervous-events.jsonl"
    jsonl.append_jsonl(target, {"seq": 10, "payload": "x" * 320})
    size_before = target.stat().st_size
    assert size_before >= 300

    replace_calls = []

    def always_locked_replace(src, dst):
        replace_calls.append((Path(src).name, Path(dst).name))
        err = PermissionError(errno.EACCES, "Sharing violation", str(src))
        err.winerror = 32  # type: ignore[attr-defined]
        raise err

    monkeypatch.setattr(jsonl.os, "replace", always_locked_replace)

    # First locked rotation copies active -> .1, truncates active to 0, then appends seq=11
    jsonl.append_jsonl(target, {"seq": 11, "payload": "y" * 320})
    b1 = tmp_path / "nervous-events.jsonl.1"
    b2 = tmp_path / "nervous-events.jsonl.2"
    b3 = tmp_path / "nervous-events.jsonl.3"

    assert len(replace_calls) >= 3
    assert b1.is_file()
    assert [r["seq"] for r in jsonl.read_jsonl(b1)] == [10]
    assert [r["seq"] for r in jsonl.read_jsonl(target)] == [11]
    assert target.stat().st_size < size_before + 64

    # Second locked rotation shifts .1 -> .2, copies active -> .1, truncates active, appends seq=12
    jsonl.append_jsonl_many(target, [{"seq": 12, "payload": "z" * 20}], must_exist=True)
    assert b2.is_file()
    assert not b3.exists()
    assert [r["seq"] for r in jsonl.read_jsonl(b2)] == [10]
    assert [r["seq"] for r in jsonl.read_jsonl(b1)] == [11]
    assert [r["seq"] for r in jsonl.read_jsonl(target)] == [12]


def test_tail_jsonl_seeks_from_eof_without_reading_full_file_and_preserves_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = tmp_path / "large.jsonl"
    # Build >= 3.5 MiB file with 20,000 records (~195 bytes/line, incl. multi-byte UTF-8)
    pad = "đữ-liệu-" + ("x" * 155)
    with open(target, "wb") as fh:
        for i in range(20_000):
            line = json.dumps({"idx": i, "msg": pad}, ensure_ascii=False) + "\n"
            fh.write(line.encode("utf-8"))
        # Inject one malformed trailing fragment before the final 5 valid lines to prove resilience
    with open(target, "ab") as fh:
        fh.write(b'{"broken_json": \n')
        for i in range(20_000, 20_005):
            fh.write((json.dumps({"idx": i, "msg": pad}, ensure_ascii=False) + "\n").encode("utf-8"))

    file_size = target.stat().st_size
    assert file_size >= int(3.5 * 1024 * 1024)

    # Forbid Path.read_text completely during tail_jsonl
    def _ban_read_text(self, *args, **kwargs):
        raise AssertionError(f"Path.read_text must not be called by tail_jsonl ({self})")

    monkeypatch.setattr(Path, "read_text", _ban_read_text)

    bytes_read_total = 0
    real_open = open

    class _CountingBinaryReader:
        def __init__(self, raw):
            self._raw = raw

        def read(self, size=-1):
            nonlocal bytes_read_total
            data = self._raw.read(size)
            bytes_read_total += len(data)
            return data

        def seek(self, offset, whence=os.SEEK_SET):
            return self._raw.seek(offset, whence)

        def tell(self):
            return self._raw.tell()

        def close(self):
            return self._raw.close()

        def __enter__(self):
            self._raw.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._raw.__exit__(exc_type, exc, tb)

    def spy_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if Path(file) == target and "b" in mode and "r" in mode:
            return _CountingBinaryReader(handle)
        return handle

    monkeypatch.setattr("builtins.open", spy_open, raising=False)
    monkeypatch.setattr(jsonl, "_open_binary", spy_open, raising=False)

    tail = jsonl.tail_jsonl(target, limit=50)
    assert len(tail) == 50
    assert [r["idx"] for r in tail] == list(range(19_955, 20_005))
    assert tail[-1]["msg"].startswith("đữ-liệu-")
    # 50 rows (~9.5 KiB) fits inside a single 64 KiB EOF chunk (<< 3.5 MiB full file)
    assert bytes_read_total <= 128 * 1024, f"tail_jsonl scanned {bytes_read_total} bytes (expected <= 128 KiB)"

    assert jsonl.tail_jsonl(target, limit=0) == []
    assert jsonl.tail_jsonl(tmp_path / "nonexistent.jsonl", limit=10) == []


def test_hot_path_readers_use_tail_jsonl_without_full_file_read_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    # 1. PolicyMemory._refresh uses tail_jsonl
    pm_path = tmp_path / "policy-memory.jsonl"
    monkeypatch.setenv("HERMES_NERVE_POLICY_MEMORY", str(pm_path))
    pm = policy_memory.PolicyMemory(path=pm_path, ttl_seconds=3600)
    pm.remember(tool_name="terminal", reason="avoid root scan", evidence_fingerprint="fp-1", now=1000.0)

    # 2. ledger.rehydrate uses tail_jsonl for recent evidence
    led_path = tmp_path / "context-ledger.jsonl"
    monkeypatch.setenv("HERMES_NERVE_CONTEXT_LEDGER", str(led_path))
    ledger.record_evidence(
        evidence_id="ev-tail-1",
        content="captured tool output",
        kind="tool_result",
        recoverable=True,
    )

    # 3. OutcomeStore / NervousSystem warm cache + HistoricalOutcomeModel use tail_jsonl
    out_path = tmp_path / "outcomes.jsonl"
    monkeypatch.setenv("HERMES_NERVE_OUTCOMES", str(out_path))
    store = outcomes.OutcomeStore(path=out_path)
    for idx in range(5):
        store.append({"record_type": "decision", "event_id": f"e{idx}", "decision_type": "tool"})
        store.append(
            {
                "record_type": "outcome",
                "event_id": f"e{idx}",
                "useful_disagreement": idx % 2 == 0,
            }
        )

    # 4. ExperienceStore.capsules uses tail_jsonl for recent capsules
    exp_path = tmp_path / "experience.jsonl"
    monkeypatch.setenv("HERMES_NERVE_EXPERIENCE", str(exp_path))
    exp_store = experience.ExperienceStore(exp_path)
    exp_store.create_capsule(
        {"task_id": "t-1", "checkpoint_id": "cp-1", "reason": "step done"},
        next_move="verify",
    )

    # Now forbid read_jsonl to prove hot readers route through tail_jsonl
    def _ban_read_jsonl(path):
        raise AssertionError(f"Hot reader unexpectedly called full read_jsonl({path})")

    monkeypatch.setattr(policy_memory, "read_jsonl", _ban_read_jsonl, raising=False)
    monkeypatch.setattr(nervous, "read_jsonl", _ban_read_jsonl, raising=False)
    monkeypatch.setattr(ledger, "read_jsonl", _ban_read_jsonl, raising=False)
    monkeypatch.setattr(outcomes, "read_jsonl", _ban_read_jsonl, raising=False)
    monkeypatch.setattr(experience, "read_jsonl", _ban_read_jsonl, raising=False)

    pm2 = policy_memory.PolicyMemory(path=pm_path, ttl_seconds=3600)
    entry = pm2.blocked("terminal", now=1010.0)
    assert entry is not None and entry.reason == "avoid root scan"

    rehydrated = ledger.rehydrate("ev-tail-1")
    assert rehydrated["content"] == "captured tool output"

    model = outcomes.HistoricalOutcomeModel(store, min_samples=3)
    prob, count = model.predict({"decision_type": "tool"})
    assert count == 5 and prob is not None

    caps = exp_store.capsules(task_id="t-1", limit=3)
    assert len(caps) == 1 and caps[0]["next_move"] == "verify"

    with nervous.NervousSystem() as sys_inst:
        sys_inst._prime_outcome_cache_sync()
        assert sys_inst._outcome_cache is not None and len(sys_inst._outcome_cache) == 10
