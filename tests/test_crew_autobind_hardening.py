"""TDD suite for Wave 2 Task 2.1: Nerve Crew autobind parser hardening, two-way clamped Budget SSOT, diagnostic dedup, and deterministic artifact checks."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hermes_nerve.nervous import NervousSystem
from hermes_nerve.work import autobind, deterministic, hooks, runtime
from hermes_nerve.work.models import RunIdentity


class CrewAutobindHardeningTests(unittest.TestCase):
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

    def _configure_store(self, root: Path) -> Path:
        db_path = root / "work-supervision.sqlite3"
        runtime.configure(
            enabled=True,
            store_path=str(db_path),
            provider_decisions_enabled=False,
        )
        return db_path

    def test_strip_matched_outer_delimiters_preserves_windows_pwsh_and_trailing_quotes(self) -> None:
        strip_fn = autobind.strip_matched_outer_delimiters
        # Matched outer pairs peel cleanly (including nested ** + backticks)
        self.assertEqual(strip_fn("`pytest -q`"), "pytest -q")
        self.assertEqual(strip_fn('"pytest -q"'), "pytest -q")
        self.assertEqual(strip_fn("'pytest -q'"), "pytest -q")
        self.assertEqual(strip_fn("**`pytest -k \"foo or bar\"`**"), 'pytest -k "foo or bar"')

        # Trailing balanced quote in pytest -k must NOT be stripped
        self.assertEqual(strip_fn('pytest -k "foo or bar"'), 'pytest -k "foo or bar"')

        # Windows quoted executable at start must NOT lose its leading quote
        win_cmd_1 = '"C:/Program Files/PowerShell/7/pwsh.exe" -NoProfile -File scripts/gate.ps1'
        self.assertEqual(strip_fn(win_cmd_1), win_cmd_1)

        # Windows quoted executable at start + quoted arg at end: outer '"' pair is NOT matched!
        win_cmd_2 = '"C:/Program Files/PowerShell/7/pwsh.exe" -NoProfile -Command "exit 0"'
        self.assertEqual(strip_fn(win_cmd_2), win_cmd_2)
        self.assertEqual(strip_fn(f"`{win_cmd_2}`"), win_cmd_2)

        # Python dunder filenames keep leading/trailing underscores intact
        self.assertEqual(strip_fn("__init__.py"), "__init__.py")
        self.assertEqual(strip_fn("`__init__.py`"), "__init__.py")

    def test_split_done_when_clauses_preserves_backticked_semicolons(self) -> None:
        split_fn = autobind.split_done_when_clauses
        # Standalone backticked command with semicolon stays one clause
        self.assertEqual(split_fn("`cmd1; cmd2`"), ["`cmd1; cmd2`"])

        # Semicolons outside backticks split while semicolons inside backticks stay intact
        clauses = split_fn("Run `cmd1; cmd2` cleanly; verify `a; b` output")
        self.assertEqual(clauses, ["Run `cmd1; cmd2` cleanly", "verify `a; b` output"])

        # Numbered (1) (2) clauses take precedence over semicolons
        numbered = split_fn("(1) Execute `cmd1; cmd2`; (2) Confirm artifact exists")
        self.assertEqual(numbered, ["Execute `cmd1; cmd2`", "Confirm artifact exists"])

    def test_parse_crew_artifact_paths_and_extract_dod_lines_accuracy(self) -> None:
        parse_paths = autobind.parse_crew_artifact_paths

        concrete, advisory = parse_paths(
            "hermes_nerve/work/autobind.py (parser), tests/test_crew_autobind_hardening.py (updated, tested) | "
            "`docs/out_dir/`, \"C:/Program Files (x86)/App/tool.exe\", plus inline summary in comment"
        )
        self.assertEqual(
            concrete,
            [
                "hermes_nerve/work/autobind.py",
                "tests/test_crew_autobind_hardening.py",
                "docs/out_dir/",
                "C:/Program Files (x86)/App/tool.exe",
            ],
        )
        self.assertEqual(advisory, ["plus inline summary in comment"])

        # Non-path prose from roles.json / coordinator cards produces zero blocking path criteria
        for prose in (
            "the card and its verdict log",
            "files, test output, live page",
            "command output, file readback, page state",
            "pass/fail summary in comment",
        ):
            c_paths, adv = parse_paths(prose)
            self.assertEqual(c_paths, [], prose)
            self.assertTrue(len(adv) >= 1, prose)

        body = (
            "Role: worker\n"
            "Verify: dual\n"
            "Done when: `cmd1; cmd2` exits 0; all unit tests pass\n"
            "Artifact: src/module.ts (core), scripts/check.ps1 | non-blocking prose summary\n"
            "proof command: `\"C:/Program Files/PowerShell/7/pwsh.exe\" -NoProfile -Command \"pytest -k 'foo or bar'\"`\n"
        )
        lines = autobind.extract_dod_lines(body)
        self.assertEqual(
            lines,
            [
                "Crew Done-when satisfied: `cmd1; cmd2` exits 0",
                "Crew Done-when satisfied: all unit tests pass",
                "Required artifact exists: `src/module.ts`",
                "Required artifact exists: `scripts/check.ps1`",
                "Proof command passes (rc=0): `\"C:/Program Files/PowerShell/7/pwsh.exe\" -NoProfile -Command \"pytest -k 'foo or bar'\"`",
            ],
        )

    def test_explicit_budget_two_way_honored_and_clamped_from_roles_floor_with_non_blocking_dod(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "hermes_home"
            home.mkdir()
            ws = root / "workspace"
            ws.mkdir()

            # 1. Fallback floor = 120,000 when roles.json is absent
            with patch.dict(os.environ, {"HERMES_HOME": str(home)}, clear=False):
                self.assertEqual(autobind.resolve_budget_floor_tokens({}), 120_000)

            # 2. Custom roles.json via config.yaml crew.roles_path
            roles_file = root / "custom_roles.json"
            roles_file.write_text(json.dumps({"budget_floor_tokens": 150_000}), encoding="utf-8")
            (home / "config.yaml").write_text(
                f"crew:\n  roles_path: {roles_file}\n  board: crew\n",
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"HERMES_HOME": str(home)}, clear=False):
                self.assertEqual(autobind.resolve_budget_floor_tokens({}), 150_000)

                self._configure_store(root)
                sup = runtime.supervisor()

                cases = (
                    # Lower than heuristic (~720k), above floor (150k) -> honored verbatim (two-way!)
                    ("t_aa000001", "240000 tokens", 240_000),
                    # Below roles.json floor (150k) -> clamped up to 150k
                    ("t_aa000002", "50000 tokens", 150_000),
                    # Higher than heuristic (~720k), below ceiling (10M) -> honored verbatim
                    ("t_aa000003", "2500000 tokens", 2_500_000),
                    # Above ceiling (10M) -> clamped down to 10M
                    ("t_aa000004", "25m", 10_000_000),
                )
                for idx, (tid, raw_budget, expected_tokens) in enumerate(cases, start=1):
                    card_body = (
                        "Role: worker\n"
                        "Verify: proof\n"
                        f"Budget: {raw_budget}\n"
                        "Done when: (1) Clause one; (2) Clause two; (3) Clause three\n"
                        "Artifact: out.py\n"
                        "proof command: `pytest -q`\n"
                    )
                    task_obj = SimpleNamespace(
                        id=tid,
                        title=f"Budget case {tid}",
                        body=card_body,
                        current_run_id=idx,
                        claim_lock=f"claim-{idx}",
                    )
                    env = {
                        "HERMES_KANBAN_TASK_ID": tid,
                        "HERMES_KANBAN_RUN_ID": str(idx),
                        "HERMES_KANBAN_CLAIM_LOCK": f"claim-{idx}",
                        "HERMES_KANBAN_WORKSPACE": str(ws),
                        "HERMES_PROFILE": "coder",
                    }
                    with patch.dict(os.environ, env, clear=False), patch.object(
                        autobind, "_load_canonical_task", side_effect=lambda q, t=task_obj: t if q == t.id else None
                    ):
                        ident = autobind.ensure_kanban_binding(sup, task_id=tid, session_id=f"s-{idx}")
                        self.assertIsNotNone(ident)
                        contract = sup.active_contract(tid)
                        assert contract is not None
                        self.assertEqual(contract.allocated_tokens, expected_tokens, tid)
                        budget_crit = next(c for c in contract.criteria if c.id == "DOD-BUDGET")
                        self.assertFalse(budget_crit.required)

    def test_autobind_no_structured_dod_deduplicated_per_task_and_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "workspace"
            ws.mkdir()
            db_path = self._configure_store(root)

            task_obj = SimpleNamespace(
                id="t_dedup001",
                title="Unstructured prose task",
                body="Just investigate the logs and tell me what happened.",
                current_run_id=11,
                claim_lock="claim-11",
            )
            env = {
                "HERMES_KANBAN_TASK_ID": "t_dedup001",
                "HERMES_KANBAN_RUN_ID": "11",
                "HERMES_KANBAN_CLAIM_LOCK": "claim-11",
                "HERMES_KANBAN_WORKSPACE": str(ws),
                "HERMES_PROFILE": "coder",
            }
            with patch.dict(os.environ, env, clear=False), patch.object(
                autobind, "_load_canonical_task", return_value=task_obj
            ):
                for _ in range(4):
                    hooks.pre_llm_call(task_id="t_dedup001", session_id="s-dedup")
                    hooks.pre_tool_call("read_file", {"path": "a.txt"}, task_id="t_dedup001", session_id="s-dedup")
                    hooks.post_tool_call(
                        tool_name="read_file", args={"path": "a.txt"}, result="ok",
                        task_id="t_dedup001", session_id="s-dedup",
                    )

                # Advance to run 12 -> allowed one fresh diagnostic row for the new run
                task_obj.current_run_id = 12
                task_obj.claim_lock = "claim-12"
                with patch.dict(
                    os.environ,
                    {"HERMES_KANBAN_RUN_ID": "12", "HERMES_KANBAN_CLAIM_LOCK": "claim-12"},
                    clear=False,
                ):
                    hooks.pre_llm_call(task_id="t_dedup001", session_id="s-dedup-2")
                    hooks.pre_tool_call("read_file", {"path": "a.txt"}, task_id="t_dedup001", session_id="s-dedup-2")

            con = sqlite3.connect(str(db_path))
            try:
                rows = con.execute(
                    "SELECT run_id, COUNT(*) FROM supervision_diagnostics "
                    "WHERE task_id = 't_dedup001' AND kind = 'autobind_no_structured_dod' "
                    "GROUP BY run_id ORDER BY run_id"
                ).fetchall()
            finally:
                con.close()
            self.assertEqual(rows, [(11, 1), (12, 1)])

    def test_deterministic_extended_extensions_absolute_paths_and_directories(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "workspace"
            ws.mkdir()
            ext_dir = root / "external_out"
            ext_dir.mkdir()
            abs_exe = ext_dir / "tool.exe"
            abs_exe.write_bytes(b"MZ")
            (ws / "scripts").mkdir()
            (ws / "scripts" / "deploy.ps1").write_text("Write-Host ok\n", encoding="utf-8")
            (ws / "ui.tsx").write_text("export const x = 1;\n", encoding="utf-8")
            (ws / "bundle_dir").mkdir()

            self._configure_store(root)
            sup = runtime.supervisor()
            criteria = [
                {"id": "DOD-01", "description": "Required artifact exists: `scripts/deploy.ps1`", "required": True},
                {"id": "DOD-02", "description": "Required artifact exists: `ui.tsx`", "required": True},
                {"id": "DOD-03", "description": "Required artifact exists: `bundle_dir/`", "required": True},
                {"id": "DOD-04", "description": f"Required artifact exists: `{abs_exe.as_posix()}`", "required": True},
                {"id": "DOD-05", "description": "File `scripts/deploy.ps1` exists", "required": True},
            ]
            out = sup.bind_contract(
                task_id="t_det0001",
                goal="Verify extended deterministic artifacts",
                criteria=criteria,
                preflight_result=SimpleNamespace(value="ACCEPT", confidence=1.0, receipt_id="local"),
            )
            ident = RunIdentity("t_det0001", 1, out["contract"]["contract_hash"], "claim-1", "coder")
            sup.bind_run(ident)
            sup.store.save_run_context(ident, workspace_path=str(ws), base_revision="", session_id="s-det", bound_at="now")

            verdict = sup.verify_completion(ident)
            self.assertTrue(verdict.allow, verdict.reason)

            # Removing directory causes deterministic failure
            (ws / "bundle_dir").rmdir()
            verdict_missing = sup.verify_completion(ident)
            self.assertFalse(verdict_missing.allow)
            self.assertIn("DOD-03", verdict_missing.missing_criteria)

    def test_nervous_system_fixture_closes_cleanly_inside_tempdir_scope(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ptd = Path(td)
            env = {
                "HERMES_HOME": str(ptd),
                "HERMES_NERVE_NERVOUS_EVENTS": str(ptd / "nervous.jsonl"),
                "HERMES_NERVE_OUTCOMES": str(ptd / "outcomes.jsonl"),
                "HERMES_NERVE_POLICY_MEMORY": str(ptd / "policy.jsonl"),
                "HERMES_NERVE_EXPERIENCE": str(ptd / "experience.jsonl"),
            }
            with patch.dict(os.environ, env, clear=False):
                with NervousSystem(engine_factory=lambda: (_ for _ in ()).throw(RuntimeError("offline"))) as ns:
                    ns.configure(enabled=True, admission_enabled=False, mode="correct_next", call_threshold=1.0)
                    ns.start_turn(user_message="Check status.", session_id="s1", turn_id="t1")
                    ns.observe_tool_call(
                        turn_id="t1", session_id="s1", tool_name="read_file",
                        args={"path": "README.md"}, tool_call_id="c1", status="ok", result="ok",
                    )
                self.assertIsNone(ns._io_worker)
                self.assertEqual(len(ns._abandoned_io_workers), 0)
        self.assertFalse(ptd.exists())


if __name__ == "__main__":
    unittest.main()
