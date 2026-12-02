"""TDD suite for Wave 2 Task 2.2: shared root supervision DB, 16-table collision-safe migration (incl. Advisories A1 & A2), board-aware CanonicalKanbanAdapter, nerve amend CLI, and Crew-safe _nerve_review_handoff."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hermes_nerve import cli
from hermes_nerve.work import autobind, hooks, runtime
from hermes_nerve.work.kanban_adapter import CanonicalKanbanAdapter
from hermes_nerve.work.models import (
    EvidenceRecord,
    RunIdentity,
    TrajectoryAssessment,
    WorkEvent,
)
from hermes_nerve.work.store import SupervisionStore
from hermes_nerve.work.supervisor import (
    CardSupervisor,
    default_store_path,
    migrate_profile_supervision_dbs,
    shared_supervision_root,
)


class _AcceptPreflight:
    value = "ACCEPT"
    confidence = 1.0
    receipt_id = "test-accept"


class _MaybeForecastEngine:
    def assess(self, *, state, questions, contract):
        return {
            "id": "forecast-maybe",
            "answers": {
                "finish_with_extension": {
                    "type": "choice",
                    "choice": "MAYBE",
                    "probabilities": {"YES": 0.1, "NO": 0.2, "MAYBE": 0.7},
                    "confidence": 0.7,
                }
            },
            "usage": {"input_tokens": 10, "output_tokens": 0},
        }


def _tree_snapshot(root: Path) -> dict[str, str]:
    snap: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_dir():
            snap[f"dir:{rel}"] = "dir"
        else:
            snap[f"file:{rel}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return snap


def _seed_profile_db(
    db_path: Path,
    *,
    profile_tag: str,
    task_id: str,
    goal_text: str,
    locked_at: str,
    run_id: int,
    bound_at: str,
    control_created_at: str,
    event_ids: tuple[str, ...],
    include_missing_spam: int = 0,
) -> dict[str, str]:
    sup = CardSupervisor(store_path=db_path)
    out = sup.bind_contract(
        task_id=task_id,
        goal=goal_text,
        criteria=[
            {
                "id": "DOD-01",
                "description": f"Deliver {profile_tag} artifact",
                "required": True,
                "estimated_tokens": 150_000,
            }
        ],
        reserve_tokens=20_000,
        actor="orchestrator",
        preflight_result=_AcceptPreflight(),
    )
    chash = out["contract"]["contract_hash"]
    # Force explicit locked_at timestamp for deterministic collision testing
    with sup.store.transaction() as con:
        con.execute("UPDATE contracts SET locked_at=? WHERE contract_hash=?", (locked_at, chash))

    ident = RunIdentity(task_id, run_id, chash, f"claim-{profile_tag}-{run_id}", profile_tag)
    sup.store.bind_run(ident, bound_at=bound_at)
    sup.store.save_run_context(
        ident,
        workspace_path=f"/ws/{profile_tag}",
        base_revision=f"rev-{profile_tag}",
        session_id=f"sess-{profile_tag}",
        bound_at=bound_at,
    )

    # Populate work_events (each DB gets seq=1, seq=2... testing Advisory A1!)
    for eid in event_ids:
        sup.store.append_event(
            ident,
            WorkEvent(
                event_id=eid,
                event_type="CRITERION_STARTED",
                criterion_id="DOD-01",
                payload={"profile": profile_tag, "eid": eid},
                source="worker",
                created_at=bound_at,
            ),
        )

    # evidence
    ev_id = f"ev-{profile_tag}-{task_id}-{run_id}"
    sup.store.append_evidence(
        ident,
        EvidenceRecord(
            evidence_id=ev_id,
            task_id=task_id,
            run_id=run_id,
            contract_hash=chash,
            source="controller_observed",
            kind="tool_result",
            criterion_id="DOD-01",
            sha256=f"sha-{profile_tag}",
            preview=f"preview-{profile_tag}",
            pointer="",
            tool_name="pytest",
            is_error=False,
            created_at=bound_at,
        ),
    )

    # criterion_verdicts
    sup.store.save_verdict(
        ident,
        criterion_id="DOD-01",
        state="VERIFIED_PASS",
        reason=f"passed on {profile_tag}",
        receipt_id=f"rcpt-{profile_tag}",
        evidence_ids=[ev_id],
        created_at=bound_at,
    )

    # budget_usage & budget_checkpoints
    sup.store.record_usage(ident, consumed_tokens=40_000, source="provider_usage", created_at=bound_at)
    sup.store.mark_checkpoint_crossed(ident, 0.40, crossed_at=bound_at)

    # trajectory_assessments
    sup.store.save_trajectory(
        ident,
        TrajectoryAssessment(
            decision_id=f"traj-{profile_tag}-{task_id}-{run_id}",
            control="WATCH",
            confidence=0.85,
            finish_within_budget_probability=0.80,
            estimated_tokens_remaining=50_000,
            risks=(),
            reason="ok",
            receipt_id=f"rcpt-{profile_tag}",
            mode="advisory",
            enforcement_eligible=False,
            trigger="test",
            directive="keep going",
            estimated_tokens_avoided=1000,
            created_at=bound_at,
        ),
    )

    # checkpoints
    sup.store.save_checkpoint(
        {
            "checkpoint_id": f"chk-{profile_tag}-{task_id}-{run_id}",
            "identity": ident.as_dict(),
            "checkpoint_complete": False,
            "summary": f"checkpoint {profile_tag}",
            "created_at": bound_at,
        }
    )

    # run_controls
    sup.store.set_control(
        ident,
        control="WATCH",
        decision_id=f"ctrl-{profile_tag}",
        payload={"from": profile_tag},
        created_at=control_created_at,
    )

    # api_usage
    sup.store.record_api_usage(
        ident,
        api_request_id=f"req-{profile_tag}-{task_id}-{run_id}",
        input_tokens=30_000,
        output_tokens=10_000,
        reasoning_tokens=0,
        cache_read_tokens=0,
        accounted_tokens=40_000,
        created_at=bound_at,
    )

    # supervisor_usage
    sup.store.record_supervisor_usage(
        ident,
        purpose="criterion_verify",
        input_tokens=500,
        output_tokens=100,
        reasoning_tokens=0,
        total_tokens=600,
        created_at=bound_at,
    )

    # run_directives
    sup.store.stage_directive(
        ident,
        decision_id=f"dir-{profile_tag}-{run_id}",
        directive=f"directive-{profile_tag}",
        confidence=0.9,
        created_at=bound_at,
    )

    # supervision_diagnostics
    sup.store.add_diagnostic(
        task_id=task_id,
        run_id=run_id,
        kind="nerve_observer",
        payload={"level": "WATCH", "profile": profile_tag},
        created_at=bound_at,
    )
    for idx in range(include_missing_spam):
        sup.store.add_diagnostic(
            task_id=f"chat_spam_{idx}",
            kind="autobind_task_missing",
            payload={},
            created_at=bound_at,
        )
    return {"contract_hash": chash, "evidence_id": ev_id}


class NerveSharedStoreAmendAndHandoffTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime.set_supervisor_for_tests(None, enabled_value=False)
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in {
                "HERMES_HOME",
                "HERMES_NERVE_SUPERVISION_DB",
                "HERMES_KANBAN_TASK_ID",
                "HERMES_KANBAN_TASK",
                "HERMES_KANBAN_RUN_ID",
                "HERMES_NERVE_DOD_HASH",
                "HERMES_KANBAN_CLAIM_IDENTITY",
                "HERMES_KANBAN_CLAIM_LOCK",
                "HERMES_KANBAN_CLAIM_TOKEN",
                "HERMES_PROFILE",
                "HERMES_KANBAN_WORKSPACE",
            }
        }
        p = patch.dict(os.environ, clean_env, clear=True)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(lambda: runtime.set_supervisor_for_tests(None, enabled_value=False))

    def test_shared_supervision_root_resolves_across_profiles_and_honors_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "hermes_root"
            coder_home = root / "profiles" / "coder"
            reviewer_home = root / "profiles" / "reviewer"
            coder_home.mkdir(parents=True)
            reviewer_home.mkdir(parents=True)

            expected = root / "nerve" / "work-supervision.sqlite3"
            self.assertEqual(shared_supervision_root(coder_home), expected)
            self.assertEqual(shared_supervision_root(reviewer_home), expected)
            self.assertEqual(shared_supervision_root(root), expected)

            with patch.dict(os.environ, {"HERMES_HOME": str(coder_home)}, clear=False):
                self.assertEqual(default_store_path(), expected)
                store = SupervisionStore(default_store_path())
                with store.read() as con:
                    jmode = str(con.execute("PRAGMA journal_mode").fetchone()[0]).lower()
                    btimeout = int(con.execute("PRAGMA busy_timeout").fetchone()[0])
                self.assertEqual(jmode, "wal")
                self.assertEqual(btimeout, 30000)

            with patch.dict(os.environ, {"HERMES_HOME": str(reviewer_home)}, clear=False):
                self.assertEqual(default_store_path(), expected)

            override_db = Path(td) / "isolated" / "override.sqlite3"
            with patch.dict(
                os.environ,
                {"HERMES_HOME": str(coder_home), "HERMES_NERVE_SUPERVISION_DB": str(override_db)},
                clear=False,
            ):
                self.assertEqual(default_store_path(), override_db)
                self.assertEqual(shared_supervision_root(), override_db)

    def test_migrate_profile_supervision_dbs_handles_pk_collisions_and_preserves_all_16_tables(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "hermes"
            root_db = root / "nerve" / "work-supervision.sqlite3"
            coder_db = root / "profiles" / "coder" / "nerve" / "work-supervision.sqlite3"
            reviewer_db = root / "profiles" / "reviewer" / "nerve" / "work-supervision.sqlite3"

            # Seed root with task t_root0001 + spam, and coder/reviewer with COLLIDING task t_collide1 (both version=1!)
            s_root = _seed_profile_db(
                root_db,
                profile_tag="default",
                task_id="t_root0001",
                goal_text="Root contract",
                locked_at="2026-12-01T10:00:00+00:00",
                run_id=1,
                bound_at="2026-12-01T10:01:00+00:00",
                control_created_at="2026-12-01T10:02:00+00:00",
                event_ids=("ev-root-1", "ev-shared-dup"),
                include_missing_spam=4,
            )
            s_coder = _seed_profile_db(
                coder_db,
                profile_tag="coder",
                task_id="t_collide1",
                goal_text="Coder v1 contract",
                locked_at="2026-12-01T11:00:00+00:00",
                run_id=2,
                bound_at="2026-12-01T11:05:00+00:00",
                control_created_at="2026-12-01T11:06:00+00:00",
                event_ids=("ev-coder-1", "ev-coder-2", "ev-shared-dup"),
                include_missing_spam=6,
            )
            s_rev = _seed_profile_db(
                reviewer_db,
                profile_tag="reviewer",
                task_id="t_collide1",
                goal_text="Reviewer rescoped contract",
                locked_at="2026-12-01T12:00:00+00:00",
                run_id=5,
                bound_at="2026-12-01T12:05:00+00:00",
                control_created_at="2026-12-01T12:06:00+00:00",
                event_ids=("ev-rev-1", "ev-rev-2"),
                include_missing_spam=3,
            )
            # Also add a same-(task_id, run_id, contract_hash) run_controls/run_context collision between root & coder
            with SupervisionStore(root_db).transaction() as con:
                con.execute(
                    "INSERT INTO run_controls(task_id,run_id,contract_hash,control,decision_id,payload_json,acknowledged,created_at) "
                    "VALUES(?,?,?,?,?,?,0,?)",
                    ("t_collide1", 2, s_coder["contract_hash"], "CONTINUE", "old-ctrl", '{"from":"stale"}', "2026-12-01T09:00:00+00:00"),
                )

            # 1. Low disk preflight fails closed
            with patch("shutil.disk_usage", return_value=SimpleNamespace(free=512)):
                with self.assertRaises(RuntimeError):
                    migrate_profile_supervision_dbs(root)

            # 2. Simulated failure mid-migration rolls back root_db atomically
            with self.assertRaises(RuntimeError):
                migrate_profile_supervision_dbs(root, simulate_failure=True)

            con_rb = sqlite3.connect(str(root_db))
            try:
                rb_hashes = {
                    r[0] for r in con_rb.execute("SELECT contract_hash FROM contracts").fetchall()
                }
                self.assertEqual(rb_hashes, {s_root["contract_hash"]})
            finally:
                con_rb.close()

            # 3. Clean 16-table migration succeeds
            res = migrate_profile_supervision_dbs(root)
            self.assertTrue(res["ok"])
            self.assertFalse(res["dry_run"])
            self.assertEqual(res["integrity_check"], "ok")

            con = sqlite3.connect(str(root_db))
            con.row_factory = sqlite3.Row
            try:
                # All 3 distinct contract_hashes preserved; colliding t_collide1 versions renumbered to (1, 2)
                c_rows = con.execute(
                    "SELECT task_id, version, contract_hash FROM contracts ORDER BY task_id, version"
                ).fetchall()
                self.assertEqual(
                    {r["contract_hash"] for r in c_rows},
                    {s_root["contract_hash"], s_coder["contract_hash"], s_rev["contract_hash"]},
                )
                collide_versions = [int(r["version"]) for r in c_rows if r["task_id"] == "t_collide1"]
                self.assertEqual(collide_versions, [1, 2])

                # active_contracts picks newest locked_at (reviewer's 12:00 > coder's 11:00)
                active_collide = con.execute(
                    "SELECT contract_hash FROM active_contracts WHERE task_id='t_collide1'"
                ).fetchone()[0]
                self.assertEqual(active_collide, s_rev["contract_hash"])

                # run_bindings picks highest run_id (reviewer's run_id=5 > coder's run_id=2)
                rb_collide = con.execute(
                    "SELECT run_id, worker_id FROM run_bindings WHERE task_id='t_collide1'"
                ).fetchone()
                self.assertEqual((int(rb_collide["run_id"]), rb_collide["worker_id"]), (5, "reviewer"))

                # Advisory A1: work_events omitted seq and deduplicated by event_id -> all 6 distinct event_ids preserved!
                ev_rows = con.execute("SELECT seq, event_id FROM work_events ORDER BY seq").fetchall()
                self.assertEqual(len(ev_rows), 6)
                self.assertEqual(
                    {r["event_id"] for r in ev_rows},
                    {"ev-root-1", "ev-shared-dup", "ev-coder-1", "ev-coder-2", "ev-rev-1", "ev-rev-2"},
                )

                # run_controls collision kept newer 11:06 coder row over 09:00 stale row
                ctrl_row = con.execute(
                    "SELECT control, decision_id FROM run_controls WHERE task_id='t_collide1' AND run_id=2"
                ).fetchone()
                self.assertEqual((ctrl_row["control"], ctrl_row["decision_id"]), ("WATCH", "ctrl-coder"))

                # All 16 supervision tables have expected rows and 0 autobind_task_missing spam
                for tbl in (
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
                ):
                    cnt = int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                    self.assertGreaterEqual(cnt, 2, f"Expected >=2 rows in {tbl}, got {cnt}")

                spam_left = int(
                    con.execute(
                        "SELECT COUNT(*) FROM supervision_diagnostics WHERE kind='autobind_task_missing'"
                    ).fetchone()[0]
                )
                self.assertEqual(spam_left, 0)
            finally:
                con.close()

            # 4. Re-running migration is idempotent (zero duplicate rows added)
            res_second = migrate_profile_supervision_dbs(root)
            self.assertTrue(res_second["ok"])
            con2 = sqlite3.connect(str(root_db))
            try:
                self.assertEqual(con2.execute("SELECT COUNT(*) FROM work_events").fetchone()[0], 6)
                self.assertEqual(con2.execute("SELECT COUNT(*) FROM criterion_verdicts").fetchone()[0], 3)
                self.assertEqual(con2.execute("SELECT COUNT(*) FROM contracts").fetchone()[0], 3)
            finally:
                con2.close()

    def test_migrate_profile_supervision_dbs_dry_run_is_zero_write(self) -> None:
        """Advisory A2: dry_run=True must open on-disk DBs strictly read-only (mode=ro) and write 0 bytes."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "live_like_hermes"
            coder_db = root / "profiles" / "coder" / "nerve" / "work-supervision.sqlite3"
            reviewer_db = root / "profiles" / "reviewer" / "nerve" / "work-supervision.sqlite3"
            _seed_profile_db(
                coder_db,
                profile_tag="coder",
                task_id="t_dry0001",
                goal_text="Dry run coder",
                locked_at="2026-12-01T10:00:00+00:00",
                run_id=1,
                bound_at="2026-12-01T10:01:00+00:00",
                control_created_at="2026-12-01T10:02:00+00:00",
                event_ids=("ev-dry-1", "ev-dry-2"),
                include_missing_spam=5,
            )
            _seed_profile_db(
                reviewer_db,
                profile_tag="reviewer",
                task_id="t_dry0001",
                goal_text="Dry run reviewer",
                locked_at="2026-12-01T11:00:00+00:00",
                run_id=2,
                bound_at="2026-12-01T11:01:00+00:00",
                control_created_at="2026-12-01T11:02:00+00:00",
                event_ids=("ev-dry-3",),
                include_missing_spam=2,
            )
            # Checkpoint WALs on the seeded fixture DBs before taking the pre-dry-run filesystem snapshot
            for p in (coder_db, reviewer_db):
                c = sqlite3.connect(str(p))
                try:
                    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                finally:
                    c.close()

            before_snap = _tree_snapshot(root)
            real_connect = sqlite3.connect
            connect_calls: list[tuple[str, bool]] = []

            def _guarded_connect(database, *args, **kwargs):
                db_str = str(database)
                is_uri = bool(kwargs.get("uri", False))
                connect_calls.append((db_str, is_uri))
                if db_str != ":memory:":
                    if not (is_uri and "mode=ro" in db_str):
                        raise AssertionError(f"Non-read-only sqlite3.connect during dry_run: {db_str!r} uri={is_uri}")
                return real_connect(database, *args, **kwargs)

            with patch("sqlite3.connect", side_effect=_guarded_connect):
                res = migrate_profile_supervision_dbs(root, dry_run=True)

            after_snap = _tree_snapshot(root)
            self.assertTrue(res["ok"])
            self.assertTrue(res["dry_run"])
            self.assertIsNone(res.get("backup_path"))
            self.assertEqual(before_snap, after_snap)
            self.assertFalse((root / "nerve").exists())
            self.assertEqual(list(root.rglob("*.migrated.bak")), [])
            self.assertEqual(list(root.rglob("*.pre-migrate-*")), [])
            self.assertGreaterEqual(len([c for c in connect_calls if "mode=ro" in c[0]]), 2)

    def test_board_aware_canonical_kanban_adapter_and_nerve_amend_cli_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "work-supervision.sqlite3"
            roles_path = root / "roles.json"
            roles_path.write_text(json.dumps({"budget_floor_tokens": 120_000}), encoding="utf-8")
            (root / "config.yaml").write_text(f"crew:\n  roles_path: {roles_path}\n", encoding="utf-8")

            # Seed initial v1 contract for t_12345678
            sup = CardSupervisor(store_path=db_path)
            v1 = sup.bind_contract(
                task_id="t_12345678",
                goal="Initial card title",
                criteria=[
                    {"id": "DOD-01", "description": "Required artifact exists: `old.py`", "required": True, "estimated_tokens": 500_000}
                ],
                reserve_tokens=100_000,
                actor="orchestrator",
                preflight_result=_AcceptPreflight(),
            )
            v1_hash = v1["contract"]["contract_hash"]

            # Fake board-aware kb module recording board=... argument
            seen_boards: list[str | None] = []
            live_card = SimpleNamespace(
                id="t_12345678",
                title="Rescoped Crew card",
                body=(
                    "Role: worker\n"
                    "Verify: dual\n"
                    "Budget: 300000 tokens\n"
                    "Done when: (1) Ship rescoped module\n"
                    "Artifact: src/new_module.py, tests/test_new_module.py\n"
                    "proof command: `pytest -k \"new_module\"`\n"
                ),
            )

            class _FakeKbModule:
                @staticmethod
                @contextlib.contextmanager
                def connect_closing(db_path=None, *, board=None):
                    seen_boards.append(board)
                    yield "fake-conn"

                @staticmethod
                def get_task(conn, task_id):
                    return live_card if conn == "fake-conn" and task_id == "t_12345678" else None

            adapter = CanonicalKanbanAdapter(kb_module=_FakeKbModule, board="crew")
            fetched = adapter.get_task("t_12345678")
            self.assertIs(fetched, live_card)
            self.assertEqual(seen_boards, ["crew"])

            with patch.dict(os.environ, {"HERMES_HOME": str(root)}, clear=False), patch(
                "hermes_nerve.cli.CanonicalKanbanAdapter",
                side_effect=lambda board=None: CanonicalKanbanAdapter(kb_module=_FakeKbModule, board=board),
            ):
                buf1 = io.StringIO()
                with contextlib.redirect_stdout(buf1):
                    rc1 = cli.main(
                        [
                            "amend",
                            "--task",
                            "t_12345678",
                            "--board",
                            "crew",
                            "--from-card",
                            "--actor",
                            "orchestrator",
                            "--db",
                            str(db_path),
                            "--json",
                        ]
                    )
                self.assertEqual(rc1, 0)
                out1 = json.loads(buf1.getvalue())
                self.assertTrue(out1["ok"])
                self.assertTrue(out1["amended"])
                self.assertEqual(out1["contract"]["version"], 2)
                self.assertEqual(out1["contract"]["supersedes_hash"], v1_hash)
                self.assertEqual(out1["contract"]["allocated_tokens"], 300_000)

                # Re-running nerve amend when card is unchanged MUST exit 0 idempotently
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc2 = cli.main(
                        [
                            "amend",
                            "--task",
                            "t_12345678",
                            "--board",
                            "crew",
                            "--from-card",
                            "--actor",
                            "orchestrator",
                            "--db",
                            str(db_path),
                            "--json",
                        ]
                    )
                self.assertEqual(rc2, 0)
                out2 = json.loads(buf2.getvalue())
                self.assertEqual(out2["ok"], True)
                self.assertEqual(out2["amended"], False)
                self.assertEqual(out2["reason"], "unchanged")

                # Explicit --budget override without --from-card locks v3
                buf3 = io.StringIO()
                with contextlib.redirect_stdout(buf3):
                    rc3 = cli.main(
                        [
                            "amend",
                            "--task",
                            "t_12345678",
                            "--budget",
                            "450000",
                            "--actor",
                            "orchestrator",
                            "--db",
                            str(db_path),
                            "--json",
                        ]
                    )
                self.assertEqual(rc3, 0)
                out3 = json.loads(buf3.getvalue())
                self.assertTrue(out3["amended"])
                self.assertEqual(out3["contract"]["version"], 3)
                self.assertEqual(out3["contract"]["allocated_tokens"], 450_000)

    def test_nerve_review_handoff_crew_safe_transient_vs_non_crew_request_review(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "workspace"
            ws.mkdir()
            db_path = root / "work-supervision.sqlite3"
            runtime.configure(
                enabled=True,
                mode="advisory",
                store_path=str(db_path),
                reviewer="reviewer",
                provider_decisions_enabled=False,
                nerve_observer_enabled=True,
                nerve_forecast_fraction=0.80,
            )

            crew_task = SimpleNamespace(
                id="t_crew7777",
                title="Crew card budget exhaustion",
                body=(
                    "Role: worker\n"
                    "Verify: dual\n"
                    "Budget: 1000000 tokens\n"
                    "Done when: (1) Finish slice\n"
                    "Artifact: slice.py\n"
                    "proof command: `pytest -q`\n"
                ),
                current_run_id=3,
                claim_lock="claim-3",
            )
            non_crew_task = SimpleNamespace(
                id="t_plain888",
                title="Plain Kanban card",
                body="## Definition of Done\n- Finish plain feature\n- Run `pytest -q`\n",
                current_run_id=4,
                claim_lock="claim-4",
            )
            tasks_by_id = {"t_crew7777": crew_task, "t_plain888": non_crew_task}
            dispatched: list[tuple[str, dict]] = []

            def _reentrant_dispatch(name: str, args: dict):
                tid = str(args.get("task_id") or "")
                gate = hooks.pre_tool_call(name, args, task_id=tid, session_id="s-handoff")
                self.assertIsNone(gate, f"Controller dispatch {name} blocked by pre_tool_call: {gate}")
                dispatched.append((name, dict(args)))
                return json.dumps({"ok": True, "task_id": tid})

            runtime.set_tool_dispatcher(_reentrant_dispatch)
            try:
                # 1. Crew card with distinct reviewer='reviewer' MUST NOT call kanban_request_review or needs_input!
                crew_env = {
                    "HERMES_KANBAN_TASK": "t_crew7777",
                    "HERMES_KANBAN_TASK_ID": "t_crew7777",
                    "HERMES_KANBAN_RUN_ID": "3",
                    "HERMES_KANBAN_CLAIM_LOCK": "claim-3",
                    "HERMES_KANBAN_WORKSPACE": str(ws),
                    "HERMES_PROFILE": "coder",
                }
                with patch.dict(os.environ, crew_env, clear=False), patch.object(
                    autobind, "_load_canonical_task", side_effect=lambda q: tasks_by_id.get(q)
                ):
                    ident_crew = hooks.bootstrap_kanban_worker(task_id="t_crew7777", session_id="s-handoff")
                    assert ident_crew is not None
                    sup = runtime.supervisor()
                    sup.engine_factory = _MaybeForecastEngine
                    hooks.post_api_request(
                        task_id="t_crew7777",
                        session_id="s-handoff",
                        api_request_id="crew-85pct",
                        usage={"input_tokens": 850_000, "output_tokens": 0},
                    )

                self.assertEqual([n for n, _ in dispatched], ["kanban_comment", "kanban_block"])
                comment_call = dispatched[0][1]
                block_call = dispatched[1][1]
                self.assertEqual(comment_call["task_id"], "t_crew7777")
                self.assertIn("850000", comment_call["body"])
                self.assertEqual(block_call["task_id"], "t_crew7777")
                self.assertEqual(block_call["kind"], "transient")
                self.assertTrue(str(block_call["reason"]).startswith("nerve-budget:"))
                self.assertTrue(set(block_call.keys()).issubset({"task_id", "kind", "reason"}))
                ctrl = sup.control_for_run(ident_crew)
                self.assertEqual(ctrl["control"], "REPLAN")
                self.assertTrue((ctrl["payload"] or {}).get("orchestrator_review_required"))

                # 2. Non-Crew card with distinct reviewer='reviewer' retains kanban_request_review
                dispatched.clear()
                plain_env = {
                    "HERMES_KANBAN_TASK": "t_plain888",
                    "HERMES_KANBAN_TASK_ID": "t_plain888",
                    "HERMES_KANBAN_RUN_ID": "4",
                    "HERMES_KANBAN_CLAIM_LOCK": "claim-4",
                    "HERMES_KANBAN_WORKSPACE": str(ws),
                    "HERMES_PROFILE": "coder",
                }
                with patch.dict(os.environ, plain_env, clear=False), patch.object(
                    autobind, "_load_canonical_task", side_effect=lambda q: tasks_by_id.get(q)
                ):
                    ident_plain = hooks.bootstrap_kanban_worker(task_id="t_plain888", session_id="s-plain")
                    assert ident_plain is not None
                    hooks.post_api_request(
                        task_id="t_plain888",
                        session_id="s-plain",
                        api_request_id="plain-85pct",
                        usage={"input_tokens": 850_000, "output_tokens": 0},
                    )
                self.assertEqual([n for n, _ in dispatched], ["kanban_request_review"])
            finally:
                runtime.set_tool_dispatcher(None)


if __name__ == "__main__":
    unittest.main()
