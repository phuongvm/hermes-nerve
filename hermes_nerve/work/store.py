from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ..paths import hermes_home
from .models import DoDContract, EvidenceRecord, RunIdentity, TrajectoryAssessment, WorkEvent


SCHEMA_VERSION = 2

SUPERVISION_DATA_TABLES: tuple[str, ...] = (
    "contracts",
    "active_contracts",
    "run_bindings",
    "work_events",
    "evidence",
    "criterion_verdicts",
    "budget_usage",
    "budget_checkpoints",
    "trajectory_assessments",
    "checkpoints",
    "run_controls",
    "run_context",
    "api_usage",
    "supervisor_usage",
    "run_directives",
    "supervision_diagnostics",
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS contracts (
    task_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    contract_hash TEXT NOT NULL UNIQUE,
    goal TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    reserve_tokens INTEGER NOT NULL,
    checkpoint_json TEXT NOT NULL,
    locked_at TEXT NOT NULL,
    actor TEXT NOT NULL,
    supersedes_hash TEXT,
    receipt_id TEXT NOT NULL DEFAULT '',
    PRIMARY KEY(task_id, version)
);
CREATE INDEX IF NOT EXISTS idx_contracts_task_hash ON contracts(task_id, contract_hash);
CREATE TABLE IF NOT EXISTS active_contracts (
    task_id TEXT PRIMARY KEY,
    contract_hash TEXT NOT NULL REFERENCES contracts(contract_hash)
);
CREATE TABLE IF NOT EXISTS run_bindings (
    task_id TEXT PRIMARY KEY,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    claim_identity TEXT NOT NULL,
    worker_id TEXT,
    bound_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_run_bindings_run ON run_bindings(task_id, run_id);
CREATE TABLE IF NOT EXISTS work_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    task_id TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    claim_identity TEXT NOT NULL,
    worker_id TEXT,
    event_type TEXT NOT NULL,
    criterion_id TEXT,
    source TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    stale INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_task_run ON work_events(task_id, run_id, seq);
CREATE TABLE IF NOT EXISTS evidence (
    evidence_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    criterion_id TEXT,
    source TEXT NOT NULL,
    kind TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    preview TEXT NOT NULL,
    pointer TEXT NOT NULL DEFAULT '',
    tool_name TEXT NOT NULL DEFAULT '',
    is_error INTEGER NOT NULL DEFAULT 0,
    stale INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evidence_task_run ON evidence(task_id, run_id, criterion_id, created_at);
CREATE TABLE IF NOT EXISTS criterion_verdicts (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    criterion_id TEXT NOT NULL,
    state TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    receipt_id TEXT NOT NULL DEFAULT '',
    evidence_ids_json TEXT NOT NULL,
    stale INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_verdict_task_run ON criterion_verdicts(task_id, run_id, criterion_id, seq);
CREATE TABLE IF NOT EXISTS budget_usage (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    consumed_tokens INTEGER NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_budget_task_run ON budget_usage(task_id, run_id, seq);
CREATE TABLE IF NOT EXISTS budget_checkpoints (
    task_id TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    fraction REAL NOT NULL,
    crossed_at TEXT NOT NULL,
    PRIMARY KEY(task_id, run_id, contract_hash, fraction)
);
CREATE TABLE IF NOT EXISTS trajectory_assessments (
    decision_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    outcome_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trajectory_task_run ON trajectory_assessments(task_id, run_id, created_at);
CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    complete INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_checkpoints_task_run ON checkpoints(task_id, run_id, created_at);
CREATE TABLE IF NOT EXISTS run_controls (
    task_id TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    control TEXT NOT NULL,
    decision_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY(task_id, run_id, contract_hash)
);
CREATE TABLE IF NOT EXISTS run_context (
    task_id TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    workspace_path TEXT NOT NULL DEFAULT '',
    base_revision TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL DEFAULT '',
    bound_at TEXT NOT NULL,
    PRIMARY KEY(task_id, run_id, contract_hash)
);
CREATE TABLE IF NOT EXISTS api_usage (
    api_request_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    accounted_tokens INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_api_usage_task_run ON api_usage(task_id, run_id, created_at);
CREATE TABLE IF NOT EXISTS supervisor_usage (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    purpose TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_supervisor_usage_task_run ON supervisor_usage(task_id, run_id, seq);
CREATE TABLE IF NOT EXISTS run_directives (
    task_id TEXT NOT NULL,
    run_id INTEGER NOT NULL,
    contract_hash TEXT NOT NULL,
    decision_id TEXT NOT NULL,
    directive TEXT NOT NULL,
    confidence REAL NOT NULL,
    consumed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY(task_id, run_id, contract_hash, decision_id)
);
CREATE INDEX IF NOT EXISTS idx_directives_pending ON run_directives(task_id, run_id, contract_hash, consumed, created_at);
CREATE TABLE IF NOT EXISTS supervision_diagnostics (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL DEFAULT '',
    run_id INTEGER,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def shared_supervision_root(home: Path | str | None = None) -> Path:
    """Resolve the shared root ``<root_HERMES_HOME>/nerve/work-supervision.sqlite3`` path.

    When *home* is omitted, ``HERMES_NERVE_SUPERVISION_DB`` takes precedence verbatim so
    isolated tests can override the database path without mutating ``HERMES_HOME``.
    """
    if home is None:
        explicit = str(os.getenv("HERMES_NERVE_SUPERVISION_DB") or "").strip()
        if explicit:
            return Path(explicit).expanduser()
        env_home = str(os.getenv("HERMES_HOME") or "").strip()
        active = Path(env_home).expanduser() if env_home else hermes_home()
    else:
        active = Path(home).expanduser()
    root = active.parent.parent if active.parent.name.lower() == "profiles" else active
    return root / "nerve" / "work-supervision.sqlite3"


def _db_footprint_bytes(db_path: Path) -> int:
    total = 0
    for cand in (db_path, db_path.with_name(db_path.name + "-wal"), db_path.with_name(db_path.name + "-shm")):
        try:
            if cand.is_file():
                total += cand.stat().st_size
        except OSError:
            pass
    return total


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    wal_path = db_path.with_name(db_path.name + "-wal")
    try:
        has_active_wal = wal_path.is_file() and wal_path.stat().st_size > 0
    except OSError:
        has_active_wal = False
    suffix = "?mode=ro" if has_active_wal else "?mode=ro&immutable=1"
    uri = db_path.resolve().as_uri() + suffix
    con = sqlite3.connect(uri, uri=True, timeout=30.0)
    con.row_factory = sqlite3.Row
    return con


def _table_exists(con: sqlite3.Connection, table: str) -> bool:
    return (
        con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        is not None
    )


def _collect_db_key_sets(con: sqlite3.Connection) -> dict[str, Any]:
    contract_hashes: set[str] = set()
    active_tasks: set[str] = set()
    binding_tasks: set[str] = set()
    event_ids: set[str] = set()
    counts: dict[str, int] = {}
    for tbl in SUPERVISION_DATA_TABLES:
        if _table_exists(con, tbl):
            counts[tbl] = int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        else:
            counts[tbl] = 0
    if _table_exists(con, "contracts"):
        contract_hashes = {str(r[0]) for r in con.execute("SELECT contract_hash FROM contracts").fetchall()}
    if _table_exists(con, "active_contracts"):
        active_tasks = {str(r[0]) for r in con.execute("SELECT task_id FROM active_contracts").fetchall()}
    if _table_exists(con, "run_bindings"):
        binding_tasks = {str(r[0]) for r in con.execute("SELECT task_id FROM run_bindings").fetchall()}
    if _table_exists(con, "work_events"):
        event_ids = {str(r[0]) for r in con.execute("SELECT event_id FROM work_events").fetchall()}
    missing_spam = (
        int(
            con.execute(
                "SELECT COUNT(*) FROM supervision_diagnostics WHERE kind = 'autobind_task_missing'"
            ).fetchone()[0]
        )
        if _table_exists(con, "supervision_diagnostics")
        else 0
    )
    return {
        "contract_hashes": contract_hashes,
        "active_tasks": active_tasks,
        "binding_tasks": binding_tasks,
        "event_ids": event_ids,
        "counts": counts,
        "missing_spam": missing_spam,
    }


def _merge_supervision_connection(src_con: sqlite3.Connection, dst_con: sqlite3.Connection) -> dict[str, int]:
    """Merge all 16 supervision tables from *src_con* into *dst_con* using deterministic collision rules."""
    stats = {
        "renumbered_contracts": 0,
        "skipped_missing_spam": 0,
    }

    # 1. contracts: dedup by contract_hash; renumber colliding (task_id, version)
    if _table_exists(src_con, "contracts"):
        rows = src_con.execute(
            "SELECT task_id, version, contract_hash, goal, payload_json, reserve_tokens, "
            "checkpoint_json, locked_at, actor, supersedes_hash, receipt_id "
            "FROM contracts ORDER BY task_id, version, locked_at, contract_hash"
        ).fetchall()
        for r in rows:
            chash = str(r["contract_hash"])
            if dst_con.execute("SELECT 1 FROM contracts WHERE contract_hash=?", (chash,)).fetchone():
                continue
            tid = str(r["task_id"])
            ver = int(r["version"])
            if dst_con.execute("SELECT 1 FROM contracts WHERE task_id=? AND version=?", (tid, ver)).fetchone():
                ver = int(
                    dst_con.execute(
                        "SELECT COALESCE(MAX(version), 0) + 1 FROM contracts WHERE task_id=?", (tid,)
                    ).fetchone()[0]
                )
                stats["renumbered_contracts"] += 1
            dst_con.execute(
                """INSERT INTO contracts(
                    task_id,version,contract_hash,goal,payload_json,reserve_tokens,checkpoint_json,
                    locked_at,actor,supersedes_hash,receipt_id
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    tid,
                    ver,
                    chash,
                    str(r["goal"]),
                    str(r["payload_json"]),
                    int(r["reserve_tokens"]),
                    str(r["checkpoint_json"]),
                    str(r["locked_at"]),
                    str(r["actor"]),
                    r["supersedes_hash"],
                    str(r["receipt_id"] or ""),
                ),
            )

    # 2. active_contracts: keep newest contracts.locked_at (tie-break: existing root)
    if _table_exists(src_con, "active_contracts"):
        rows = src_con.execute("SELECT task_id, contract_hash FROM active_contracts ORDER BY task_id").fetchall()
        for r in rows:
            tid = str(r["task_id"])
            inc_hash = str(r["contract_hash"])
            inc_c = dst_con.execute("SELECT locked_at FROM contracts WHERE contract_hash=?", (inc_hash,)).fetchone()
            if not inc_c:
                continue
            inc_locked = str(inc_c["locked_at"] or "")
            existing = dst_con.execute(
                "SELECT a.contract_hash, c.locked_at FROM active_contracts a "
                "JOIN contracts c ON c.contract_hash = a.contract_hash WHERE a.task_id=?",
                (tid,),
            ).fetchone()
            if existing is None:
                dst_con.execute("INSERT INTO active_contracts(task_id, contract_hash) VALUES(?, ?)", (tid, inc_hash))
            elif inc_locked > str(existing["locked_at"] or ""):
                dst_con.execute("UPDATE active_contracts SET contract_hash=? WHERE task_id=?", (inc_hash, tid))

    # 3. run_bindings: keep highest run_id (tie-break: newest bound_at, then existing root)
    if _table_exists(src_con, "run_bindings"):
        rows = src_con.execute(
            "SELECT task_id, run_id, contract_hash, claim_identity, worker_id, bound_at "
            "FROM run_bindings ORDER BY task_id"
        ).fetchall()
        for r in rows:
            tid = str(r["task_id"])
            inc_run = int(r["run_id"])
            inc_bound = str(r["bound_at"] or "")
            existing = dst_con.execute(
                "SELECT run_id, bound_at FROM run_bindings WHERE task_id=?", (tid,)
            ).fetchone()
            if existing is None:
                dst_con.execute(
                    "INSERT INTO run_bindings(task_id,run_id,contract_hash,claim_identity,worker_id,bound_at) "
                    "VALUES(?,?,?,?,?,?)",
                    (tid, inc_run, str(r["contract_hash"]), str(r["claim_identity"]), r["worker_id"], inc_bound),
                )
            elif (inc_run, inc_bound) > (int(existing["run_id"]), str(existing["bound_at"] or "")):
                dst_con.execute(
                    "UPDATE run_bindings SET run_id=?, contract_hash=?, claim_identity=?, worker_id=?, bound_at=? "
                    "WHERE task_id=?",
                    (inc_run, str(r["contract_hash"]), str(r["claim_identity"]), r["worker_id"], inc_bound, tid),
                )

    # 4. work_events (Advisory A1: omit source seq, dedupe strictly on UNIQUE event_id!)
    if _table_exists(src_con, "work_events"):
        rows = src_con.execute(
            "SELECT event_id, task_id, run_id, contract_hash, claim_identity, worker_id, "
            "event_type, criterion_id, source, payload_json, stale, created_at "
            "FROM work_events ORDER BY seq ASC"
        ).fetchall()
        for r in rows:
            dst_con.execute(
                """INSERT OR IGNORE INTO work_events(
                    event_id,task_id,run_id,contract_hash,claim_identity,worker_id,event_type,
                    criterion_id,source,payload_json,stale,created_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    str(r["event_id"]),
                    str(r["task_id"]),
                    int(r["run_id"]),
                    str(r["contract_hash"]),
                    str(r["claim_identity"]),
                    r["worker_id"],
                    str(r["event_type"]),
                    r["criterion_id"],
                    str(r["source"]),
                    str(r["payload_json"]),
                    int(r["stale"]),
                    str(r["created_at"]),
                ),
            )

    # 5. evidence: INSERT OR IGNORE by evidence_id
    if _table_exists(src_con, "evidence"):
        rows = src_con.execute(
            "SELECT evidence_id, task_id, run_id, contract_hash, criterion_id, source, kind, "
            "sha256, preview, pointer, tool_name, is_error, stale, created_at "
            "FROM evidence ORDER BY created_at, evidence_id"
        ).fetchall()
        for r in rows:
            dst_con.execute(
                """INSERT OR IGNORE INTO evidence(
                    evidence_id,task_id,run_id,contract_hash,criterion_id,source,kind,sha256,preview,
                    pointer,tool_name,is_error,stale,created_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    str(r["evidence_id"]),
                    str(r["task_id"]),
                    int(r["run_id"]),
                    str(r["contract_hash"]),
                    r["criterion_id"],
                    str(r["source"]),
                    str(r["kind"]),
                    str(r["sha256"]),
                    str(r["preview"]),
                    str(r["pointer"] or ""),
                    str(r["tool_name"] or ""),
                    int(r["is_error"]),
                    int(r["stale"]),
                    str(r["created_at"]),
                ),
            )

    # 6. criterion_verdicts: omit seq, deduplicate on natural tuple
    if _table_exists(src_con, "criterion_verdicts"):
        rows = src_con.execute(
            "SELECT task_id, run_id, contract_hash, criterion_id, state, reason, receipt_id, "
            "evidence_ids_json, stale, created_at FROM criterion_verdicts ORDER BY seq ASC"
        ).fetchall()
        for r in rows:
            params = (
                str(r["task_id"]),
                int(r["run_id"]),
                str(r["contract_hash"]),
                str(r["criterion_id"]),
                str(r["state"]),
                str(r["reason"] or ""),
                str(r["receipt_id"] or ""),
                str(r["evidence_ids_json"]),
                int(r["stale"]),
                str(r["created_at"]),
            )
            dst_con.execute(
                """INSERT INTO criterion_verdicts(
                    task_id,run_id,contract_hash,criterion_id,state,reason,receipt_id,evidence_ids_json,stale,created_at
                ) SELECT ?,?,?,?,?,?,?,?,?,?
                WHERE NOT EXISTS (
                    SELECT 1 FROM criterion_verdicts
                    WHERE task_id=? AND run_id=? AND contract_hash=? AND criterion_id=?
                      AND state=? AND reason=? AND receipt_id=? AND evidence_ids_json=?
                      AND stale=? AND created_at=?
                )""",
                params + params,
            )

    # 7. budget_usage: omit seq, deduplicate on natural tuple
    if _table_exists(src_con, "budget_usage"):
        rows = src_con.execute(
            "SELECT task_id, run_id, contract_hash, consumed_tokens, source, created_at "
            "FROM budget_usage ORDER BY seq ASC"
        ).fetchall()
        for r in rows:
            params = (
                str(r["task_id"]),
                int(r["run_id"]),
                str(r["contract_hash"]),
                int(r["consumed_tokens"]),
                str(r["source"]),
                str(r["created_at"]),
            )
            dst_con.execute(
                """INSERT INTO budget_usage(task_id,run_id,contract_hash,consumed_tokens,source,created_at)
                SELECT ?,?,?,?,?,?
                WHERE NOT EXISTS (
                    SELECT 1 FROM budget_usage
                    WHERE task_id=? AND run_id=? AND contract_hash=? AND consumed_tokens=?
                      AND source=? AND created_at=?
                )""",
                params + params,
            )

    # 8. budget_checkpoints: INSERT OR IGNORE
    if _table_exists(src_con, "budget_checkpoints"):
        rows = src_con.execute(
            "SELECT task_id, run_id, contract_hash, fraction, crossed_at FROM budget_checkpoints"
        ).fetchall()
        for r in rows:
            dst_con.execute(
                "INSERT OR IGNORE INTO budget_checkpoints(task_id,run_id,contract_hash,fraction,crossed_at) "
                "VALUES(?,?,?,?,?)",
                (str(r["task_id"]), int(r["run_id"]), str(r["contract_hash"]), float(r["fraction"]), str(r["crossed_at"])),
            )

    # 9. trajectory_assessments: INSERT OR IGNORE (preserve outcome_json if newly available)
    if _table_exists(src_con, "trajectory_assessments"):
        rows = src_con.execute(
            "SELECT decision_id, task_id, run_id, contract_hash, payload_json, outcome_json, created_at "
            "FROM trajectory_assessments ORDER BY created_at, decision_id"
        ).fetchall()
        for r in rows:
            did = str(r["decision_id"])
            dst_con.execute(
                "INSERT OR IGNORE INTO trajectory_assessments("
                "decision_id,task_id,run_id,contract_hash,payload_json,outcome_json,created_at"
                ") VALUES(?,?,?,?,?,?,?)",
                (
                    did,
                    str(r["task_id"]),
                    int(r["run_id"]),
                    str(r["contract_hash"]),
                    str(r["payload_json"]),
                    r["outcome_json"],
                    str(r["created_at"]),
                ),
            )
            if r["outcome_json"] is not None:
                dst_con.execute(
                    "UPDATE trajectory_assessments SET outcome_json=? WHERE decision_id=? AND outcome_json IS NULL",
                    (r["outcome_json"], did),
                )

    # 10. checkpoints: INSERT OR IGNORE
    if _table_exists(src_con, "checkpoints"):
        rows = src_con.execute(
            "SELECT checkpoint_id, task_id, run_id, contract_hash, payload_json, complete, created_at "
            "FROM checkpoints ORDER BY created_at, checkpoint_id"
        ).fetchall()
        for r in rows:
            dst_con.execute(
                "INSERT OR IGNORE INTO checkpoints("
                "checkpoint_id,task_id,run_id,contract_hash,payload_json,complete,created_at"
                ") VALUES(?,?,?,?,?,?,?)",
                (
                    str(r["checkpoint_id"]),
                    str(r["task_id"]),
                    int(r["run_id"]),
                    str(r["contract_hash"]),
                    str(r["payload_json"]),
                    int(r["complete"]),
                    str(r["created_at"]),
                ),
            )

    # 11. run_controls: insert if absent, else keep strictly newer created_at
    if _table_exists(src_con, "run_controls"):
        rows = src_con.execute(
            "SELECT task_id, run_id, contract_hash, control, decision_id, payload_json, acknowledged, created_at "
            "FROM run_controls"
        ).fetchall()
        for r in rows:
            key = (str(r["task_id"]), int(r["run_id"]), str(r["contract_hash"]))
            inc_created = str(r["created_at"] or "")
            existing = dst_con.execute(
                "SELECT created_at FROM run_controls WHERE task_id=? AND run_id=? AND contract_hash=?",
                key,
            ).fetchone()
            if existing is None:
                dst_con.execute(
                    "INSERT INTO run_controls("
                    "task_id,run_id,contract_hash,control,decision_id,payload_json,acknowledged,created_at"
                    ") VALUES(?,?,?,?,?,?,?,?)",
                    (*key, str(r["control"]), str(r["decision_id"]), str(r["payload_json"]), int(r["acknowledged"]), inc_created),
                )
            elif inc_created > str(existing["created_at"] or ""):
                dst_con.execute(
                    "UPDATE run_controls SET control=?, decision_id=?, payload_json=?, acknowledged=?, created_at=? "
                    "WHERE task_id=? AND run_id=? AND contract_hash=?",
                    (str(r["control"]), str(r["decision_id"]), str(r["payload_json"]), int(r["acknowledged"]), inc_created, *key),
                )

    # 12. run_context: insert if absent, else keep strictly newer bound_at
    if _table_exists(src_con, "run_context"):
        rows = src_con.execute(
            "SELECT task_id, run_id, contract_hash, workspace_path, base_revision, session_id, bound_at "
            "FROM run_context"
        ).fetchall()
        for r in rows:
            key = (str(r["task_id"]), int(r["run_id"]), str(r["contract_hash"]))
            inc_bound = str(r["bound_at"] or "")
            existing = dst_con.execute(
                "SELECT bound_at, base_revision, session_id FROM run_context "
                "WHERE task_id=? AND run_id=? AND contract_hash=?",
                key,
            ).fetchone()
            if existing is None:
                dst_con.execute(
                    "INSERT INTO run_context("
                    "task_id,run_id,contract_hash,workspace_path,base_revision,session_id,bound_at"
                    ") VALUES(?,?,?,?,?,?,?)",
                    (*key, str(r["workspace_path"] or ""), str(r["base_revision"] or ""), str(r["session_id"] or ""), inc_bound),
                )
            elif inc_bound > str(existing["bound_at"] or ""):
                base_rev = str(r["base_revision"] or "") or str(existing["base_revision"] or "")
                sess_id = str(r["session_id"] or "") or str(existing["session_id"] or "")
                dst_con.execute(
                    "UPDATE run_context SET workspace_path=?, base_revision=?, session_id=?, bound_at=? "
                    "WHERE task_id=? AND run_id=? AND contract_hash=?",
                    (str(r["workspace_path"] or ""), base_rev, sess_id, inc_bound, *key),
                )

    # 13. api_usage: INSERT OR IGNORE
    if _table_exists(src_con, "api_usage"):
        rows = src_con.execute(
            "SELECT api_request_id, task_id, run_id, contract_hash, input_tokens, output_tokens, "
            "reasoning_tokens, cache_read_tokens, accounted_tokens, created_at "
            "FROM api_usage ORDER BY created_at, api_request_id"
        ).fetchall()
        for r in rows:
            dst_con.execute(
                "INSERT OR IGNORE INTO api_usage("
                "api_request_id,task_id,run_id,contract_hash,input_tokens,output_tokens,"
                "reasoning_tokens,cache_read_tokens,accounted_tokens,created_at"
                ") VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    str(r["api_request_id"]),
                    str(r["task_id"]),
                    int(r["run_id"]),
                    str(r["contract_hash"]),
                    int(r["input_tokens"]),
                    int(r["output_tokens"]),
                    int(r["reasoning_tokens"]),
                    int(r["cache_read_tokens"]),
                    int(r["accounted_tokens"]),
                    str(r["created_at"]),
                ),
            )

    # 14. supervisor_usage: omit seq, deduplicate on natural tuple
    if _table_exists(src_con, "supervisor_usage"):
        rows = src_con.execute(
            "SELECT task_id, run_id, contract_hash, purpose, input_tokens, output_tokens, "
            "reasoning_tokens, total_tokens, created_at FROM supervisor_usage ORDER BY seq ASC"
        ).fetchall()
        for r in rows:
            params = (
                str(r["task_id"]),
                int(r["run_id"]),
                str(r["contract_hash"]),
                str(r["purpose"]),
                int(r["input_tokens"]),
                int(r["output_tokens"]),
                int(r["reasoning_tokens"]),
                int(r["total_tokens"]),
                str(r["created_at"]),
            )
            dst_con.execute(
                """INSERT INTO supervisor_usage(
                    task_id,run_id,contract_hash,purpose,input_tokens,output_tokens,reasoning_tokens,total_tokens,created_at
                ) SELECT ?,?,?,?,?,?,?,?,?
                WHERE NOT EXISTS (
                    SELECT 1 FROM supervisor_usage
                    WHERE task_id=? AND run_id=? AND contract_hash=? AND purpose=?
                      AND input_tokens=? AND output_tokens=? AND reasoning_tokens=?
                      AND total_tokens=? AND created_at=?
                )""",
                params + params,
            )

    # 15. run_directives: INSERT OR IGNORE
    if _table_exists(src_con, "run_directives"):
        rows = src_con.execute(
            "SELECT task_id, run_id, contract_hash, decision_id, directive, confidence, consumed, created_at "
            "FROM run_directives ORDER BY created_at, decision_id"
        ).fetchall()
        for r in rows:
            dst_con.execute(
                "INSERT OR IGNORE INTO run_directives("
                "task_id,run_id,contract_hash,decision_id,directive,confidence,consumed,created_at"
                ") VALUES(?,?,?,?,?,?,?,?)",
                (
                    str(r["task_id"]),
                    int(r["run_id"]),
                    str(r["contract_hash"]),
                    str(r["decision_id"]),
                    str(r["directive"]),
                    float(r["confidence"]),
                    int(r["consumed"]),
                    str(r["created_at"]),
                ),
            )

    # 16. supervision_diagnostics: prune autobind_task_missing spam, omit seq, deduplicate on natural tuple
    if _table_exists(src_con, "supervision_diagnostics"):
        rows = src_con.execute(
            "SELECT task_id, run_id, kind, payload_json, created_at "
            "FROM supervision_diagnostics ORDER BY seq ASC"
        ).fetchall()
        for r in rows:
            kind = str(r["kind"])
            if kind == "autobind_task_missing":
                stats["skipped_missing_spam"] += 1
                continue
            tid = str(r["task_id"] or "")
            rid = int(r["run_id"]) if r["run_id"] is not None else None
            pjson = str(r["payload_json"])
            cat = str(r["created_at"])
            dst_con.execute(
                """INSERT INTO supervision_diagnostics(task_id,run_id,kind,payload_json,created_at)
                SELECT ?,?,?,?,?
                WHERE NOT EXISTS (
                    SELECT 1 FROM supervision_diagnostics
                    WHERE task_id=? AND run_id IS ? AND kind=? AND payload_json=? AND created_at=?
                )""",
                (tid, rid, kind, pjson, cat, tid, rid, kind, pjson, cat),
            )

    return stats


def _verify_merged_integrity_and_unions(
    con: sqlite3.Connection,
    *,
    expected_hashes: set[str],
    expected_active_tasks: set[str],
    expected_binding_tasks: set[str],
    expected_event_ids: set[str],
    baseline_root_counts: dict[str, int],
) -> tuple[str, dict[str, int]]:
    ic = con.execute("PRAGMA integrity_check").fetchone()
    if not ic or str(ic[0]).lower() != "ok":
        raise RuntimeError(f"Post-migration integrity_check failed: {ic}")
    post = _collect_db_key_sets(con)
    if post["contract_hashes"] != expected_hashes:
        raise RuntimeError(
            f"Contract hash union mismatch: expected={len(expected_hashes)}, got={len(post['contract_hashes'])}"
        )
    if post["active_tasks"] != expected_active_tasks:
        raise RuntimeError(
            f"Active contract task_id union mismatch: expected={expected_active_tasks}, got={post['active_tasks']}"
        )
    if post["binding_tasks"] != expected_binding_tasks:
        raise RuntimeError(
            f"Run binding task_id union mismatch: expected={expected_binding_tasks}, got={post['binding_tasks']}"
        )
    if post["event_ids"] != expected_event_ids:
        raise RuntimeError(
            f"Work event_id union mismatch: expected={len(expected_event_ids)}, got={len(post['event_ids'])}"
        )
    for tbl in SUPERVISION_DATA_TABLES:
        if tbl == "supervision_diagnostics":
            continue
        if post["counts"][tbl] < baseline_root_counts.get(tbl, 0):
            raise RuntimeError(
                f"Table {tbl!r} lost rows during migration: before={baseline_root_counts.get(tbl, 0)}, after={post['counts'][tbl]}"
            )
    if post["missing_spam"] != 0:
        raise RuntimeError(f"Expected 0 autobind_task_missing rows after migration, got {post['missing_spam']}")
    return "ok", post["counts"]


def migrate_profile_supervision_dbs(
    root_home: Path | str,
    *,
    dry_run: bool = False,
    backup_dir: Path | str | None = None,
    simulate_failure: bool = False,
) -> dict[str, Any]:
    """Consolidate ``profiles/*/nerve/work-supervision.sqlite3`` into ``<root>/nerve/work-supervision.sqlite3``.

    ``dry_run=True`` is strictly zero-write (Advisory A2): every on-disk SQLite file is
    opened with ``?mode=ro`` and the 16-table merge preview executes inside ``:memory:``,
    producing zero directories, backups, WAL sidecars, or ``.migrated.bak`` files.
    """
    root = Path(root_home).expanduser().resolve()
    root_db = root / "nerve" / "work-supervision.sqlite3"
    profiles_dir = root / "profiles"
    profile_dbs = (
        sorted(p for p in profiles_dir.glob("*/nerve/work-supervision.sqlite3") if p.is_file())
        if profiles_dir.is_dir()
        else []
    )

    combined_bytes = (_db_footprint_bytes(root_db) if root_db.is_file() else 0) + sum(
        _db_footprint_bytes(p) for p in profile_dbs
    )
    disk_probe_dir = root_db.parent if root_db.parent.exists() else (root if root.exists() else root.parent)
    free_bytes = shutil.disk_usage(str(disk_probe_dir)).free
    required_free = max(combined_bytes * 3, 1024 * 1024)
    if free_bytes < required_free:
        raise RuntimeError(
            f"Preflight disk space check failed: free={free_bytes}B < required={required_free}B (3x combined DB size)"
        )

    expected_hashes: set[str] = set()
    expected_active_tasks: set[str] = set()
    expected_binding_tasks: set[str] = set()
    expected_event_ids: set[str] = set()
    baseline_root_counts: dict[str, int] = {tbl: 0 for tbl in SUPERVISION_DATA_TABLES}
    root_missing_before = 0

    if dry_run:
        mem_con = sqlite3.connect(":memory:")
        mem_con.row_factory = sqlite3.Row
        try:
            mem_con.execute("PRAGMA foreign_keys=ON")
            mem_con.executescript(_SCHEMA_SQL)
            mem_con.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            renumbered_total = 0
            pruned_spam_total = 0
            if root_db.is_file():
                ro_root = _open_readonly_sqlite(root_db)
                try:
                    qc = ro_root.execute("PRAGMA quick_check").fetchone()
                    if not qc or str(qc[0]).lower() != "ok":
                        raise RuntimeError(f"Preflight quick_check failed on {root_db}: {qc}")
                    info = _collect_db_key_sets(ro_root)
                    expected_hashes |= info["contract_hashes"]
                    expected_active_tasks |= info["active_tasks"]
                    expected_binding_tasks |= info["binding_tasks"]
                    expected_event_ids |= info["event_ids"]
                    baseline_root_counts = dict(info["counts"])
                    root_missing_before = info["missing_spam"]
                    st = _merge_supervision_connection(ro_root, mem_con)
                    renumbered_total += st["renumbered_contracts"]
                    pruned_spam_total += st["skipped_missing_spam"]
                finally:
                    ro_root.close()

            for p_db in profile_dbs:
                ro_src = _open_readonly_sqlite(p_db)
                try:
                    qc = ro_src.execute("PRAGMA quick_check").fetchone()
                    if not qc or str(qc[0]).lower() != "ok":
                        raise RuntimeError(f"Preflight quick_check failed on {p_db}: {qc}")
                    info = _collect_db_key_sets(ro_src)
                    expected_hashes |= info["contract_hashes"]
                    expected_active_tasks |= info["active_tasks"]
                    expected_binding_tasks |= info["binding_tasks"]
                    expected_event_ids |= info["event_ids"]
                    st = _merge_supervision_connection(ro_src, mem_con)
                    renumbered_total += st["renumbered_contracts"]
                    pruned_spam_total += st["skipped_missing_spam"]
                finally:
                    ro_src.close()

            integrity, merged_counts = _verify_merged_integrity_and_unions(
                mem_con,
                expected_hashes=expected_hashes,
                expected_active_tasks=expected_active_tasks,
                expected_binding_tasks=expected_binding_tasks,
                expected_event_ids=expected_event_ids,
                baseline_root_counts=baseline_root_counts,
            )
            return {
                "ok": True,
                "dry_run": True,
                "root_db": str(root_db),
                "backup_path": None,
                "source_dbs": [str(p) for p in profile_dbs],
                "combined_bytes": combined_bytes,
                "renumbered_contracts": renumbered_total,
                "pruned_autobind_task_missing": pruned_spam_total,
                "root_autobind_task_missing_before": root_missing_before,
                "table_counts": merged_counts,
                "integrity_check": integrity,
            }
        finally:
            mem_con.close()

    # Live migration (dry_run=False): preflight checks + online backup + locked merge + rollback on error
    root_existed_before = root_db.is_file()
    SupervisionStore(root_db)  # Ensures root_db exists with WAL, schema v2, and busy_timeout=30000

    bdir = Path(backup_dir).expanduser().resolve() if backup_dir else root_db.parent
    bdir.mkdir(parents=True, exist_ok=True)
    backup_path = bdir / f"{root_db.stem}.pre-migrate-{int(time.time() * 1000)}.sqlite3"

    src_root_con = sqlite3.connect(str(root_db), timeout=30.0)
    src_root_con.row_factory = sqlite3.Row
    try:
        src_root_con.execute("PRAGMA busy_timeout = 30000")
        qc = src_root_con.execute("PRAGMA quick_check").fetchone()
        if not qc or str(qc[0]).lower() != "ok":
            raise RuntimeError(f"Preflight quick_check failed on {root_db}: {qc}")
        root_info = _collect_db_key_sets(src_root_con)
        expected_hashes |= root_info["contract_hashes"]
        expected_active_tasks |= root_info["active_tasks"]
        expected_binding_tasks |= root_info["binding_tasks"]
        expected_event_ids |= root_info["event_ids"]
        baseline_root_counts = dict(root_info["counts"])
        root_missing_before = root_info["missing_spam"]

        bck_con = sqlite3.connect(str(backup_path), timeout=30.0)
        try:
            src_root_con.backup(bck_con)
        finally:
            bck_con.close()
    finally:
        src_root_con.close()

    renumbered_total = 0
    pruned_spam_total = root_missing_before
    try:
        work_con = sqlite3.connect(str(root_db), timeout=30.0, isolation_level=None)
        work_con.row_factory = sqlite3.Row
        try:
            work_con.execute("PRAGMA journal_mode = WAL")
            work_con.execute("PRAGMA foreign_keys = ON")
            work_con.execute("PRAGMA busy_timeout = 30000")
            work_con.execute("BEGIN IMMEDIATE")
            try:
                work_con.execute("DELETE FROM supervision_diagnostics WHERE kind = 'autobind_task_missing'")
                for p_db in profile_dbs:
                    ro_src = _open_readonly_sqlite(p_db)
                    try:
                        qc = ro_src.execute("PRAGMA quick_check").fetchone()
                        if not qc or str(qc[0]).lower() != "ok":
                            raise RuntimeError(f"Preflight quick_check failed on {p_db}: {qc}")
                        info = _collect_db_key_sets(ro_src)
                        expected_hashes |= info["contract_hashes"]
                        expected_active_tasks |= info["active_tasks"]
                        expected_binding_tasks |= info["binding_tasks"]
                        expected_event_ids |= info["event_ids"]
                        st = _merge_supervision_connection(ro_src, work_con)
                        renumbered_total += st["renumbered_contracts"]
                        pruned_spam_total += st["skipped_missing_spam"]
                    finally:
                        ro_src.close()
                if simulate_failure:
                    raise RuntimeError("Simulated failure during multi-profile supervision DB migration")
                work_con.execute("COMMIT")
            except Exception:
                try:
                    work_con.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

            integrity, merged_counts = _verify_merged_integrity_and_unions(
                work_con,
                expected_hashes=expected_hashes,
                expected_active_tasks=expected_active_tasks,
                expected_binding_tasks=expected_binding_tasks,
                expected_event_ids=expected_event_ids,
                baseline_root_counts=baseline_root_counts,
            )
        finally:
            work_con.close()
    except Exception:
        if root_existed_before and backup_path.is_file():
            bck_con = sqlite3.connect(str(backup_path), timeout=30.0)
            dst_con = sqlite3.connect(str(root_db), timeout=30.0)
            try:
                dst_con.execute("PRAGMA busy_timeout = 30000")
                bck_con.backup(dst_con)
            finally:
                dst_con.close()
                bck_con.close()
        elif not root_existed_before:
            for victim in (
                root_db,
                root_db.with_name(root_db.name + "-wal"),
                root_db.with_name(root_db.name + "-shm"),
            ):
                try:
                    victim.unlink(missing_ok=True)
                except OSError:
                    pass
        raise

    return {
        "ok": True,
        "dry_run": False,
        "root_db": str(root_db),
        "backup_path": str(backup_path),
        "source_dbs": [str(p) for p in profile_dbs],
        "combined_bytes": combined_bytes,
        "renumbered_contracts": renumbered_total,
        "pruned_autobind_task_missing": pruned_spam_total,
        "table_counts": merged_counts,
        "integrity_check": integrity,
    }


class SupervisionStore:
    """Controller-side supervisory persistence.

    This store intentionally contains no canonical task status, dependency graph,
    scheduler queue, retry counter, or completion flag. Hermes Kanban remains the
    sole lifecycle authority.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.path), timeout=30.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA busy_timeout=30000")
        return con

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            con = self._connect()
            try:
                con.execute("BEGIN IMMEDIATE")
                yield con
                con.commit()
            except Exception:
                con.rollback()
                raise
            finally:
                con.close()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        con = self._connect()
        try:
            yield con
        finally:
            con.close()

    def _init_db(self) -> None:
        with self.transaction() as con:
            con.executescript(_SCHEMA_SQL)
            con.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    def raw_table_names(self) -> set[str]:
        with self.read() as con:
            return {str(r[0]) for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def next_contract_version(self, task_id: str) -> int:
        with self.read() as con:
            row = con.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM contracts WHERE task_id=?", (task_id,)).fetchone()
            return int(row[0])

    def save_contract(self, contract: DoDContract, payload: dict[str, Any]) -> None:
        with self.transaction() as con:
            existing = con.execute("SELECT payload_json FROM contracts WHERE contract_hash=?", (contract.contract_hash,)).fetchone()
            encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            if existing:
                if str(existing[0]) != encoded:
                    raise ValueError("locked contract hash already exists with different payload")
                return
            con.execute(
                """INSERT INTO contracts(
                    task_id,version,contract_hash,goal,payload_json,reserve_tokens,checkpoint_json,
                    locked_at,actor,supersedes_hash,receipt_id
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    contract.task_id, contract.version, contract.contract_hash, contract.goal, encoded,
                    contract.reserve_tokens, json.dumps(list(contract.checkpoint_fractions)), contract.locked_at,
                    contract.actor, contract.supersedes_hash, contract.receipt_id,
                ),
            )
            con.execute(
                "INSERT INTO active_contracts(task_id,contract_hash) VALUES(?,?) "
                "ON CONFLICT(task_id) DO UPDATE SET contract_hash=excluded.contract_hash",
                (contract.task_id, contract.contract_hash),
            )

    def contract_row(self, contract_hash: str) -> dict[str, Any] | None:
        with self.read() as con:
            row = con.execute("SELECT * FROM contracts WHERE contract_hash=?", (contract_hash,)).fetchone()
            return dict(row) if row else None

    def active_contract_row(self, task_id: str) -> dict[str, Any] | None:
        with self.read() as con:
            row = con.execute(
                "SELECT c.* FROM active_contracts a JOIN contracts c ON c.contract_hash=a.contract_hash WHERE a.task_id=?",
                (task_id,),
            ).fetchone()
            return dict(row) if row else None

    def bind_run(self, identity: RunIdentity, *, bound_at: str) -> None:
        active = self.active_contract_row(identity.task_id)
        if not active:
            raise ValueError(f"task {identity.task_id!r} has no active supervision contract")
        if str(active["contract_hash"]) != identity.contract_hash:
            raise ValueError("run contract hash does not match active locked contract")
        with self.transaction() as con:
            con.execute(
                """INSERT INTO run_bindings(task_id,run_id,contract_hash,claim_identity,worker_id,bound_at)
                VALUES(?,?,?,?,?,?)
                ON CONFLICT(task_id) DO UPDATE SET
                    run_id=excluded.run_id, contract_hash=excluded.contract_hash,
                    claim_identity=excluded.claim_identity, worker_id=excluded.worker_id, bound_at=excluded.bound_at""",
                (identity.task_id, identity.run_id, identity.contract_hash, identity.claim_identity, identity.worker_id, bound_at),
            )

    def current_identity(self, task_id: str) -> RunIdentity | None:
        with self.read() as con:
            row = con.execute("SELECT * FROM run_bindings WHERE task_id=?", (task_id,)).fetchone()
            if not row:
                return None
            return RunIdentity(
                task_id=str(row["task_id"]), run_id=int(row["run_id"]), contract_hash=str(row["contract_hash"]),
                claim_identity=str(row["claim_identity"]), worker_id=row["worker_id"],
            )

    def is_current(self, identity: RunIdentity) -> bool:
        current = self.current_identity(identity.task_id)
        return current == identity

    def append_event(self, identity: RunIdentity, event: WorkEvent) -> bool:
        stale = not self.is_current(identity)
        with self.transaction() as con:
            con.execute(
                """INSERT OR IGNORE INTO work_events(
                    event_id,task_id,run_id,contract_hash,claim_identity,worker_id,event_type,
                    criterion_id,source,payload_json,stale,created_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    event.event_id, identity.task_id, identity.run_id, identity.contract_hash,
                    identity.claim_identity, identity.worker_id, event.event_type, event.criterion_id,
                    event.source, json.dumps(event.payload, sort_keys=True, ensure_ascii=False, default=str),
                    1 if stale else 0, event.created_at,
                ),
            )
        return stale

    def events(self, task_id: str, *, run_id: int | None = None, include_stale: bool = True) -> list[dict[str, Any]]:
        sql = "SELECT * FROM work_events WHERE task_id=?"
        params: list[Any] = [task_id]
        if run_id is not None:
            sql += " AND run_id=?"
            params.append(run_id)
        if not include_stale:
            sql += " AND stale=0"
        sql += " ORDER BY seq"
        with self.read() as con:
            rows = [dict(r) for r in con.execute(sql, params)]
        for row in rows:
            try:
                row["payload"] = json.loads(str(row.pop("payload_json")))
            except Exception:
                row["payload"] = {}
        return rows

    def append_evidence(self, identity: RunIdentity, record: EvidenceRecord) -> bool:
        stale = not self.is_current(identity)
        with self.transaction() as con:
            con.execute(
                """INSERT OR IGNORE INTO evidence(
                    evidence_id,task_id,run_id,contract_hash,criterion_id,source,kind,sha256,preview,
                    pointer,tool_name,is_error,stale,created_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    record.evidence_id, identity.task_id, identity.run_id, identity.contract_hash,
                    record.criterion_id, record.source, record.kind, record.sha256, record.preview,
                    record.pointer, record.tool_name, 1 if record.is_error else 0, 1 if stale else 0,
                    record.created_at,
                ),
            )
        return stale

    def evidence(self, identity: RunIdentity, *, criterion_id: str | None = None, include_stale: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM evidence WHERE task_id=? AND run_id=? AND contract_hash=?"
        params: list[Any] = [identity.task_id, identity.run_id, identity.contract_hash]
        if criterion_id is not None:
            sql += " AND criterion_id=?"
            params.append(criterion_id)
        if not include_stale:
            sql += " AND stale=0"
        sql += " ORDER BY created_at,evidence_id"
        with self.read() as con:
            return [dict(r) for r in con.execute(sql, params)]

    def save_verdict(
        self, identity: RunIdentity, *, criterion_id: str, state: str, reason: str,
        receipt_id: str, evidence_ids: list[str], created_at: str,
    ) -> bool:
        stale = not self.is_current(identity)
        with self.transaction() as con:
            con.execute(
                """INSERT INTO criterion_verdicts(
                    task_id,run_id,contract_hash,criterion_id,state,reason,receipt_id,evidence_ids_json,stale,created_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (
                    identity.task_id, identity.run_id, identity.contract_hash, criterion_id, state, reason,
                    receipt_id, json.dumps(evidence_ids), 1 if stale else 0, created_at,
                ),
            )
        return stale

    def latest_verdicts(self, identity: RunIdentity) -> dict[str, dict[str, Any]]:
        with self.read() as con:
            rows = con.execute(
                """SELECT v.* FROM criterion_verdicts v
                JOIN (
                    SELECT criterion_id, MAX(seq) AS max_seq FROM criterion_verdicts
                    WHERE task_id=? AND run_id=? AND contract_hash=? AND stale=0
                    GROUP BY criterion_id
                ) x ON x.max_seq=v.seq""",
                (identity.task_id, identity.run_id, identity.contract_hash),
            ).fetchall()
        return {str(r["criterion_id"]): dict(r) for r in rows}

    def latest_contract_verdicts(self, task_id: str, contract_hash: str) -> dict[str, dict[str, Any]]:
        """Latest authoritative criterion verdicts across successor runs of one locked DoD.

        A verified fact survives REPLAN/retry while the contract hash is unchanged.
        A later run can supersede it with a newer verdict. Stale-run verdict writes are
        already prevented by CardSupervisor and ignored here defensively.
        """
        with self.read() as con:
            rows = con.execute(
                """SELECT v.* FROM criterion_verdicts v
                JOIN (
                    SELECT criterion_id, MAX(seq) AS max_seq FROM criterion_verdicts
                    WHERE task_id=? AND contract_hash=? AND stale=0
                    GROUP BY criterion_id
                ) x ON x.max_seq=v.seq""",
                (task_id, contract_hash),
            ).fetchall()
        return {str(r["criterion_id"]): dict(r) for r in rows}

    def record_usage(self, identity: RunIdentity, *, consumed_tokens: int, source: str, created_at: str) -> bool:
        stale = not self.is_current(identity)
        if stale:
            return True
        with self.transaction() as con:
            con.execute(
                "INSERT INTO budget_usage(task_id,run_id,contract_hash,consumed_tokens,source,created_at) VALUES(?,?,?,?,?,?)",
                (identity.task_id, identity.run_id, identity.contract_hash, max(0, int(consumed_tokens)), source, created_at),
            )
        return False

    def latest_usage(self, identity: RunIdentity) -> tuple[int, str]:
        with self.read() as con:
            row = con.execute(
                """SELECT consumed_tokens,source FROM budget_usage
                WHERE task_id=? AND run_id=? AND contract_hash=? ORDER BY seq DESC LIMIT 1""",
                (identity.task_id, identity.run_id, identity.contract_hash),
            ).fetchone()
            return (int(row[0]), str(row[1])) if row else (0, "none")

    def crossed_checkpoints(self, identity: RunIdentity) -> set[float]:
        with self.read() as con:
            return {
                float(r[0]) for r in con.execute(
                    "SELECT fraction FROM budget_checkpoints WHERE task_id=? AND run_id=? AND contract_hash=?",
                    (identity.task_id, identity.run_id, identity.contract_hash),
                )
            }

    def mark_checkpoint_crossed(self, identity: RunIdentity, fraction: float, *, crossed_at: str) -> bool:
        with self.transaction() as con:
            cur = con.execute(
                """INSERT OR IGNORE INTO budget_checkpoints(task_id,run_id,contract_hash,fraction,crossed_at)
                VALUES(?,?,?,?,?)""",
                (identity.task_id, identity.run_id, identity.contract_hash, float(fraction), crossed_at),
            )
            return cur.rowcount > 0

    def save_trajectory(self, identity: RunIdentity, assessment: TrajectoryAssessment) -> None:
        with self.transaction() as con:
            con.execute(
                """INSERT OR REPLACE INTO trajectory_assessments(
                    decision_id,task_id,run_id,contract_hash,payload_json,outcome_json,created_at
                ) VALUES(?,?,?,?,?,COALESCE((SELECT outcome_json FROM trajectory_assessments WHERE decision_id=?),NULL),?)""",
                (
                    assessment.decision_id, identity.task_id, identity.run_id, identity.contract_hash,
                    json.dumps(assessment.as_dict(), sort_keys=True, ensure_ascii=False, default=str),
                    assessment.decision_id, assessment.created_at,
                ),
            )

    def label_trajectory(self, decision_id: str, outcome: dict[str, Any]) -> None:
        with self.transaction() as con:
            con.execute(
                "UPDATE trajectory_assessments SET outcome_json=? WHERE decision_id=?",
                (json.dumps(outcome, sort_keys=True, ensure_ascii=False, default=str), decision_id),
            )

    def trajectory_rows(self, *, task_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM trajectory_assessments"
        params: tuple[Any, ...] = ()
        if task_id is not None:
            sql += " WHERE task_id=?"
            params = (task_id,)
        sql += " ORDER BY created_at,decision_id"
        with self.read() as con:
            rows = [dict(r) for r in con.execute(sql, params)]
        for row in rows:
            row["payload"] = json.loads(row.pop("payload_json"))
            row["outcome"] = json.loads(row["outcome_json"]) if row.get("outcome_json") else None
        return rows

    def save_checkpoint(self, payload: dict[str, Any]) -> None:
        identity = payload["identity"]
        with self.transaction() as con:
            con.execute(
                """INSERT OR REPLACE INTO checkpoints(
                    checkpoint_id,task_id,run_id,contract_hash,payload_json,complete,created_at
                ) VALUES(?,?,?,?,?,?,?)""",
                (
                    payload["checkpoint_id"], identity["task_id"], int(identity["run_id"]), identity["contract_hash"],
                    json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str),
                    1 if payload.get("checkpoint_complete") else 0, payload.get("created_at") or "",
                ),
            )

    def latest_checkpoint(self, task_id: str) -> dict[str, Any] | None:
        with self.read() as con:
            row = con.execute("SELECT payload_json FROM checkpoints WHERE task_id=? ORDER BY created_at DESC LIMIT 1", (task_id,)).fetchone()
            return json.loads(str(row[0])) if row else None

    def set_control(self, identity: RunIdentity, *, control: str, decision_id: str, payload: dict[str, Any], created_at: str) -> None:
        if not self.is_current(identity):
            raise ValueError("cannot set control for stale run")
        with self.transaction() as con:
            con.execute(
                """INSERT INTO run_controls(task_id,run_id,contract_hash,control,decision_id,payload_json,acknowledged,created_at)
                VALUES(?,?,?,?,?,?,0,?)
                ON CONFLICT(task_id,run_id,contract_hash) DO UPDATE SET
                    control=excluded.control,decision_id=excluded.decision_id,payload_json=excluded.payload_json,
                    acknowledged=0,created_at=excluded.created_at""",
                (
                    identity.task_id, identity.run_id, identity.contract_hash, control, decision_id,
                    json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str), created_at,
                ),
            )

    def control(self, identity: RunIdentity) -> dict[str, Any] | None:
        with self.read() as con:
            row = con.execute(
                "SELECT * FROM run_controls WHERE task_id=? AND run_id=? AND contract_hash=? AND acknowledged=0",
                (identity.task_id, identity.run_id, identity.contract_hash),
            ).fetchone()
            if not row:
                return None
            data = dict(row)
            data["payload"] = json.loads(data.pop("payload_json"))
            return data

    def acknowledge_control(self, identity: RunIdentity) -> None:
        with self.transaction() as con:
            con.execute(
                "UPDATE run_controls SET acknowledged=1 WHERE task_id=? AND run_id=? AND contract_hash=?",
                (identity.task_id, identity.run_id, identity.contract_hash),
            )

    def save_run_context(
        self,
        identity: RunIdentity,
        *,
        workspace_path: str = "",
        base_revision: str = "",
        session_id: str = "",
        bound_at: str,
    ) -> None:
        if not self.is_current(identity):
            raise ValueError("cannot save run context for stale run")
        with self.transaction() as con:
            con.execute(
                """INSERT INTO run_context(task_id,run_id,contract_hash,workspace_path,base_revision,session_id,bound_at)
                VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(task_id,run_id,contract_hash) DO UPDATE SET
                    workspace_path=excluded.workspace_path,
                    base_revision=CASE WHEN excluded.base_revision<>'' THEN excluded.base_revision ELSE run_context.base_revision END,
                    session_id=CASE WHEN excluded.session_id<>'' THEN excluded.session_id ELSE run_context.session_id END,
                    bound_at=excluded.bound_at""",
                (
                    identity.task_id, identity.run_id, identity.contract_hash,
                    str(workspace_path or ""), str(base_revision or ""), str(session_id or ""), str(bound_at),
                ),
            )

    def run_context(self, identity: RunIdentity) -> dict[str, Any]:
        with self.read() as con:
            row = con.execute(
                "SELECT * FROM run_context WHERE task_id=? AND run_id=? AND contract_hash=?",
                (identity.task_id, identity.run_id, identity.contract_hash),
            ).fetchone()
            return dict(row) if row else {}

    def record_api_usage(
        self,
        identity: RunIdentity,
        *,
        api_request_id: str,
        input_tokens: int,
        output_tokens: int,
        reasoning_tokens: int,
        cache_read_tokens: int,
        accounted_tokens: int,
        created_at: str,
    ) -> tuple[bool, int]:
        if not self.is_current(identity):
            return False, self.api_usage_total(identity)
        request_id = str(api_request_id or "").strip()
        if not request_id:
            return False, self.api_usage_total(identity)
        with self.transaction() as con:
            cur = con.execute(
                """INSERT OR IGNORE INTO api_usage(
                    api_request_id,task_id,run_id,contract_hash,input_tokens,output_tokens,
                    reasoning_tokens,cache_read_tokens,accounted_tokens,created_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (
                    request_id, identity.task_id, identity.run_id, identity.contract_hash,
                    max(0, int(input_tokens)), max(0, int(output_tokens)),
                    max(0, int(reasoning_tokens)), max(0, int(cache_read_tokens)),
                    max(0, int(accounted_tokens)), str(created_at),
                ),
            )
            row = con.execute(
                "SELECT COALESCE(SUM(accounted_tokens),0) FROM api_usage WHERE task_id=? AND run_id=? AND contract_hash=?",
                (identity.task_id, identity.run_id, identity.contract_hash),
            ).fetchone()
            return cur.rowcount > 0, int(row[0] if row else 0)

    def api_usage_total(self, identity: RunIdentity) -> int:
        with self.read() as con:
            row = con.execute(
                "SELECT COALESCE(SUM(accounted_tokens),0) FROM api_usage WHERE task_id=? AND run_id=? AND contract_hash=?",
                (identity.task_id, identity.run_id, identity.contract_hash),
            ).fetchone()
            return int(row[0] if row else 0)

    def api_usage_rows(self, identity: RunIdentity) -> list[dict[str, Any]]:
        with self.read() as con:
            return [dict(r) for r in con.execute(
                "SELECT * FROM api_usage WHERE task_id=? AND run_id=? AND contract_hash=? ORDER BY created_at,api_request_id",
                (identity.task_id, identity.run_id, identity.contract_hash),
            )]

    def record_supervisor_usage(
        self,
        identity: RunIdentity,
        *,
        purpose: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        reasoning_tokens: int = 0,
        total_tokens: int = 0,
        created_at: str,
    ) -> None:
        if not self.is_current(identity):
            return
        derived = max(
            max(0, int(total_tokens)),
            max(0, int(input_tokens)) + max(0, int(output_tokens)) + max(0, int(reasoning_tokens)),
        )
        with self.transaction() as con:
            con.execute(
                """INSERT INTO supervisor_usage(
                    task_id,run_id,contract_hash,purpose,input_tokens,output_tokens,reasoning_tokens,total_tokens,created_at
                ) VALUES(?,?,?,?,?,?,?,?,?)""",
                (
                    identity.task_id, identity.run_id, identity.contract_hash, str(purpose or "jev"),
                    max(0, int(input_tokens)), max(0, int(output_tokens)), max(0, int(reasoning_tokens)), derived,
                    str(created_at),
                ),
            )

    def supervisor_usage_total(self, identity: RunIdentity) -> int:
        with self.read() as con:
            row = con.execute(
                "SELECT COALESCE(SUM(total_tokens),0) FROM supervisor_usage WHERE task_id=? AND run_id=? AND contract_hash=?",
                (identity.task_id, identity.run_id, identity.contract_hash),
            ).fetchone()
            return int(row[0] if row else 0)

    def stage_directive(
        self,
        identity: RunIdentity,
        *,
        decision_id: str,
        directive: str,
        confidence: float,
        created_at: str,
    ) -> None:
        if not self.is_current(identity):
            return
        text = str(directive or "").strip()
        if not text:
            return
        with self.transaction() as con:
            con.execute(
                """INSERT OR REPLACE INTO run_directives(
                    task_id,run_id,contract_hash,decision_id,directive,confidence,consumed,created_at
                ) VALUES(?,?,?,?,?,?,0,?)""",
                (
                    identity.task_id, identity.run_id, identity.contract_hash,
                    str(decision_id), text, float(confidence), str(created_at),
                ),
            )

    def consume_directive(self, identity: RunIdentity) -> dict[str, Any] | None:
        if not self.is_current(identity):
            return None
        with self.transaction() as con:
            row = con.execute(
                """SELECT rowid,* FROM run_directives
                WHERE task_id=? AND run_id=? AND contract_hash=? AND consumed=0
                ORDER BY created_at,decision_id LIMIT 1""",
                (identity.task_id, identity.run_id, identity.contract_hash),
            ).fetchone()
            if not row:
                return None
            con.execute("UPDATE run_directives SET consumed=1 WHERE rowid=?", (int(row["rowid"]),))
            return dict(row)

    def latest_diagnostic(self, *, task_id: str, run_id: int | None = None, kind: str = "") -> dict[str, Any] | None:
        sql = "SELECT rowid,* FROM supervision_diagnostics WHERE task_id=?"
        params: list[Any] = [str(task_id or "")]
        if run_id is not None:
            sql += " AND run_id=?"
            params.append(int(run_id))
        if kind:
            sql += " AND kind=?"
            params.append(str(kind))
        sql += " ORDER BY rowid DESC LIMIT 1"
        with self.read() as con:
            row = con.execute(sql, tuple(params)).fetchone()
            if not row:
                return None
            data = dict(row)
            try:
                data["payload"] = json.loads(str(data.get("payload_json") or "{}"))
            except Exception:
                data["payload"] = {}
            return data

    def add_diagnostic(self, *, task_id: str = "", run_id: int | None = None, kind: str, payload: dict[str, Any], created_at: str) -> None:
        with self.transaction() as con:
            con.execute(
                "INSERT INTO supervision_diagnostics(task_id,run_id,kind,payload_json,created_at) VALUES(?,?,?,?,?)",
                (str(task_id or ""), int(run_id) if run_id is not None else None, str(kind), json.dumps(payload, sort_keys=True, default=str), str(created_at)),
            )
