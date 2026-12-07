"""Regression tests for advisory shutdown sentinel leak and bounded JSONL rotation."""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_nerve import advisory, jsonl


def test_advisory_shutdown_when_idle_does_not_leak_sentinels_into_queue():
    """Calling advisory.shutdown() when no worker is running (e.g. gate_mode=off)
    must not enqueue _SHUTDOWN sentinels or inflate queue_depth."""
    advisory.reset_for_tests()
    # Stop the worker cleanly so we start from an idle (no-worker) state.
    advisory.shutdown(timeout=2.0)
    assert advisory.health()["worker_alive"] is False
    assert advisory.health()["queue_depth"] == 0

    for _ in range(10):
        advisory.shutdown(timeout=1.0)

    h = advisory.health()
    assert h["worker_alive"] is False
    assert h["queue_depth"] == 0, f"idle shutdown leaked sentinels: {h}"


def test_advisory_submit_after_idle_shutdowns_is_processed_not_poisoned():
    """Idle shutdowns must not leave stale _SHUTDOWN sentinels that kill the next worker."""
    advisory.reset_for_tests()
    advisory.shutdown(timeout=2.0)
    for _ in range(5):
        advisory.shutdown(timeout=1.0)

    recorded: list[dict] = []

    class _Res:
        value = "ALLOW"
        latency_ms = 5.0
        model = "test-model"

    ok = advisory.submit(
        "terminal",
        {"command": "echo hi"},
        lambda: _Res(),
        recorded.append,
        {"tool_call_id": "after-idle-sd-1", "session_id": "s-idle"},
    )
    assert ok is True

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not recorded:
        time.sleep(0.05)

    try:
        assert len(recorded) == 1, f"worker poisoned by stale _SHUTDOWN; health={advisory.health()}"
        assert recorded[0]["outcome"] == "evaluated-advisory-async"
        assert advisory.health()["processed"] >= 1
    finally:
        advisory.shutdown(timeout=2.0)


def test_jsonl_append_rotates_and_bounds_backups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HERMES_NERVE_JSONL_MAX_BYTES", "200")
    monkeypatch.setenv("HERMES_NERVE_JSONL_MAX_BACKUPS", "2")
    target = tmp_path / "nervous-events.jsonl"

    for i in range(15):
        jsonl.append_jsonl(target, {"idx": i, "payload": "x" * 60})

    assert target.exists()
    b1 = tmp_path / "nervous-events.jsonl.1"
    b2 = tmp_path / "nervous-events.jsonl.2"
    b3 = tmp_path / "nervous-events.jsonl.3"
    assert b1.exists(), "expected rotated backup .1"
    assert b2.exists(), "expected rotated backup .2"
    assert not b3.exists(), "backups beyond MAX_BACKUPS=2 must be pruned"
    # Active file plus each backup must contain valid JSONL rows with latest record in active file.
    active_rows = jsonl.read_jsonl(target)
    assert active_rows and active_rows[-1]["idx"] == 14
    assert all(isinstance(r, dict) for r in jsonl.read_jsonl(b1))


def test_jsonl_append_many_rotates_and_respects_must_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HERMES_NERVE_JSONL_MAX_BYTES", "150")
    monkeypatch.setenv("HERMES_NERVE_JSONL_MAX_BACKUPS", "2")

    missing = tmp_path / "missing.jsonl"
    jsonl.append_jsonl_many(missing, [{"idx": 0}], must_exist=True)
    assert not missing.exists()

    target = tmp_path / "receipts.jsonl"
    jsonl.append_jsonl(target, {"idx": 0, "payload": "a" * 180})
    assert target.stat().st_size >= 150

    jsonl.append_jsonl_many(target, [{"idx": 1, "payload": "b" * 20}], must_exist=True)
    b1 = tmp_path / "receipts.jsonl.1"
    assert b1.exists(), "append_jsonl_many should rotate oversized existing file"
    assert [r["idx"] for r in jsonl.read_jsonl(b1)] == [0]
    assert [r["idx"] for r in jsonl.read_jsonl(target)] == [1]


def test_jsonl_rotation_disabled_when_max_bytes_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HERMES_NERVE_JSONL_MAX_BYTES", "0")
    target = tmp_path / "unbounded.jsonl"
    for i in range(6):
        jsonl.append_jsonl(target, {"idx": i, "payload": "z" * 100})
    assert not (tmp_path / "unbounded.jsonl.1").exists()
    assert len(jsonl.read_jsonl(target)) == 6
