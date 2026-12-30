import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hermes_nerve import nervous
from hermes_nerve.progress_integrity import (
    change_required,
    classify_post_call,
    classify_pre_call,
    file_digests,
    mutation_paths,
    requested_paths,
    tool_kind,
)
from tests.test_nervous import ScriptedEngine


def _human_turn_provenance(
    *,
    session_id: str,
    turn_id: str,
    authorized_roots: list[str],
    explicit_pinned_paths: list[str] | None = None,
) -> dict:
    return {
        "schema_version": 1,
        "session_id": session_id,
        "previous_session_id": "",
        "turn_id": turn_id,
        "task_id": "",
        "principal_kind": "human",
        "is_bot_author": False,
        "bridge_intent": "NONE",
        "safety_mode": "standard",
        "execution_posture": "interactive_task",
        "correlation_id": "",
        "mission_id": "",
        "authoritative_goal_text": None,
        "authorized_roots": list(authorized_roots),
        "explicit_pinned_paths": list(explicit_pinned_paths or []),
        "release_receipt_verified": False,
        "authority_active": True,
    }


class HermesCliConfigMutationTests(unittest.TestCase):
    def _system(self) -> nervous.NervousSystem:
        ScriptedEngine.reset()
        system = nervous.NervousSystem(engine_factory=ScriptedEngine)
        system.configure(enabled=True, admission_enabled=False, mode="correct_next")
        return system

    def test_hermes_cli_mutating_vs_readonly_classification(self):
        with tempfile.TemporaryDirectory() as home_td:
            with patch.dict(os.environ, {"HERMES_HOME": home_td}, clear=False):
                mutating_cmds = [
                    "hermes config set image_gen.openai.base_url http://192.168.100.110:20128/v1",
                    "hermes config set image_gen.openai.key_env HERMES_CUSTOM_AI_ROUTER_API_KEY && hermes config get image_gen.openai.key_env",
                    "hermes -p coder config set model cb-agent-coder",
                    "hermes --profile=researcher config unset stt.language",
                    "hermes config migrate",
                    "hermes plugins enable ai-router-tools --no-allow-tool-override",
                    "hermes plugins disable snyk --force",
                    "hermes plugins auto-update off",
                    "hermes plugins install some-plugin --no-enable",
                    "hermes plugins remove old-plugin",
                    "hermes plugins pack install ./pack.yaml",
                    "hermes plugins manifest ./my-plugin",
                    "hermes plugins idle-tasks nerve --pause sync",
                    "hermes mcp add my-mcp https://example.com/mcp",
                    "hermes mcp enable my-mcp",
                    "hermes skills install openai/skills/demo --yes",
                    "hermes skills opt-out",
                    "hermes skills tap add owner/repo",
                    "hermes skills snapshot import ./skills.json",
                ]
                for cmd in mutating_cmds:
                    with self.subTest(mutating=cmd):
                        self.assertEqual(tool_kind("terminal", {"command": cmd}), "mutation")
                        paths = mutation_paths("terminal", {"command": cmd})
                        self.assertTrue(paths, f"expected resolved target paths for {cmd!r}")

                readonly_cmds = [
                    "hermes config",
                    "hermes config show",
                    "hermes config get image_gen.openai.model",
                    "hermes config path",
                    "hermes config env-path",
                    "hermes config check",
                    "hermes config edit",
                    "hermes config set --help",
                    "hermes plugins list --json",
                    "hermes plugins search nerve",
                    "hermes plugins browse",
                    "hermes plugins check-updates --json",
                    "hermes plugins auto-update",
                    "hermes plugins manifest ./my-plugin --check",
                    "hermes plugins pack show ./pack.yaml",
                    "hermes plugins pack export",
                    "hermes plugins idle-tasks",
                    "hermes plugins doctor",
                    "hermes plugins show nerve",
                    "hermes mcp list --json",
                    "hermes mcp get kb --probe",
                    "hermes mcp test kb",
                    "hermes skills list",
                    "hermes skills search router",
                    "hermes skills inspect foo",
                    "hermes skills check",
                    "hermes skills audit",
                    "hermes skills diff foo",
                    "hermes skills tap list",
                    "hermes skills snapshot export -",
                ]
                for cmd in readonly_cmds:
                    with self.subTest(readonly=cmd):
                        self.assertEqual(tool_kind("terminal", {"command": cmd}), "")
                        self.assertEqual(mutation_paths("terminal", {"command": cmd}), ())

    def test_profile_flag_resolves_profile_config_path_and_windows_backslashes(self):
        with tempfile.TemporaryDirectory() as home_td:
            with patch.dict(os.environ, {"HERMES_HOME": home_td}, clear=False):
                default_paths = mutation_paths(
                    "terminal", {"command": "hermes config set stt.enabled true"}
                )
                coder_pre = mutation_paths(
                    "terminal", {"command": "hermes -p coder config set model cb-agent-coder"}
                )
                coder_mid = mutation_paths(
                    "terminal", {"command": "hermes config -p coder set threshold -1"}
                )
                coder_post = mutation_paths(
                    "terminal", {"command": 'hermes config set flag "-v" -p coder'}
                )
                mcp_passthrough = mutation_paths(
                    "terminal", {"command": "hermes mcp add srv -- npx @pkg/mcp -v"}
                )
                idle_pause = mutation_paths(
                    "terminal", {"command": "hermes plugins idle-tasks nerve --pause sync"}
                )
                win_inline_home = mutation_paths(
                    "terminal",
                    {"command": r"env -C O:\workspaces HERMES_HOME=O:\workspaces\_config\agent4070\hermes hermes config set model x"},
                )
                win_rel_manifest = mutation_paths(
                    "terminal",
                    {"command": r"hermes plugins manifest .\my_plugin"},
                )
                expected_default = str(Path(home_td) / "config.yaml").replace("\\", "/")
                expected_default_env = str(Path(home_td) / ".env").replace("\\", "/")
                expected_coder = str(Path(home_td) / "profiles" / "coder" / "config.yaml").replace("\\", "/")
                expected_idle = str(
                    Path(home_td) / "plugin-data" / "nerve" / "idle-tasks" / "sync.json"
                ).replace("\\", "/")
                self.assertIn(expected_default, default_paths)
                self.assertIn(expected_default_env, default_paths)
                self.assertIn(expected_coder, coder_pre)
                self.assertIn(expected_coder, coder_mid)
                self.assertIn(expected_coder, coder_post)
                self.assertIn(expected_default, mcp_passthrough)
                self.assertEqual(idle_pause, (expected_idle,))
                self.assertIn("O:/workspaces/_config/agent4070/hermes/config.yaml", win_inline_home)
                self.assertEqual(win_rel_manifest, ("my_plugin/plugin.yaml",))

    def test_skill_manage_classified_as_mutation_with_flat_and_categorized_skill_paths(self):
        with tempfile.TemporaryDirectory() as home_td:
            with patch.dict(os.environ, {"HERMES_HOME": home_td}, clear=False):
                flat_args = {
                    "operations": [
                        {
                            "action": "patch",
                            "name": "hermes-custom-endpoints",
                            "old_string": "old",
                            "new_string": "new",
                        }
                    ]
                }
                self.assertEqual(tool_kind("skill_manage", flat_args), "mutation")
                expected_flat = str(Path(home_td) / "skills" / "hermes-custom-endpoints" / "SKILL.md").replace("\\", "/")
                self.assertEqual(mutation_paths("skill_manage", flat_args), (expected_flat,))

                cat_args = {
                    "operations": [
                        {
                            "action": "patch",
                            "name": "email/spark-email-triage",
                            "file_path": "references/guide.md",
                            "old_string": "a",
                            "new_string": "b",
                        }
                    ]
                }
                expected_cat = str(
                    Path(home_td) / "skills" / "email" / "spark-email-triage" / "references" / "guide.md"
                ).replace("\\", "/")
                self.assertEqual(mutation_paths("skill_manage", cat_args), (expected_cat,))

    def test_versioned_model_ids_not_extracted_as_requested_file_paths(self):
        p_short = "I want to setup this model openrouter/google/veo-3.1 to generate video for video_generate"
        self.assertTrue(change_required(p_short))
        self.assertEqual(requested_paths(p_short), ())

        p_param_sized = (
            "Configure qwen/qwen2.5-1.5b and deepseek-ai/deepseek-r1-1.5b and "
            "HuggingFaceTB/SmolLM2-1.7B and cx/gpt-5.4 and anthropic/claude-3.7 "
            "and google/gemini-2.5 and qwen2.5 in config.yaml, and keep man/hermes.1 intact"
        )
        self.assertEqual(requested_paths(p_param_sized), ("config.yaml", "man/hermes.1"))

        p_explicit_file = "Create file veo-3.1 and update ./gpt-4.1 and edit file 3.10-3.14 and fix src/3.10-3.14.py and ./3.11-3.13"
        self.assertEqual(
            requested_paths(p_explicit_file),
            ("veo-3.1", "gpt-4.1", "3.10-3.14", "src/3.10-3.14.py", "3.11-3.13"),
        )

    def test_stall_allows_and_clears_on_terminal_hermes_config_set_even_when_hermes_home_outside_cwd(self):
        with tempfile.TemporaryDirectory() as base_td:
            home_dir = Path(base_td) / "hermes_home"
            proj_dir = Path(base_td) / "project_cwd"
            home_dir.mkdir()
            proj_dir.mkdir()
            (home_dir / "config.yaml").write_text("image_gen:\n  provider: openai\n", encoding="utf-8")

            env = {
                "HERMES_HOME": str(home_dir),
                "HERMES_NERVE_NERVOUS_EVENTS": str(Path(base_td) / "nervous.jsonl"),
                "HERMES_NERVE_OUTCOMES": str(Path(base_td) / "outcomes.jsonl"),
            }
            prompt = (
                "I want to setup this text to image model cx/gpt-6-sol-image via ai-router "
                "to generate image for the tool in image_generate to use"
            )
            tp = _human_turn_provenance(
                session_id="local-incident",
                turn_id="turn-incident",
                authorized_roots=[str(proj_dir)],
            )
            with patch.dict(os.environ, env, clear=False), self._system() as system:
                tid = system.start_turn(
                    user_message=prompt,
                    session_id="local-incident",
                    turn_id="turn-incident",
                    turn_provenance=tp,
                )
                for i in range(16):
                    system.observe_tool_call(
                        turn_id=tid,
                        session_id="local-incident",
                        tool_name="read_file",
                        args={"path": f"docs/f{i}.md"},
                        status="ok",
                        result="content",
                        tool_call_id=f"r{i}",
                        turn_provenance=tp,
                    )
                # Read-only hermes config get MUST remain blocked under stall.
                ro_verdict = system.before_tool_call(
                    turn_id=tid,
                    session_id="local-incident",
                    tool_name="terminal",
                    args={"command": "hermes config get image_gen.openai.model"},
                    tool_call_id="ro-check",
                    turn_provenance=tp,
                )
                self.assertIsNotNone(ro_verdict)
                self.assertEqual(ro_verdict["action"], "block")

                # Failed hermes config set (exit_code=1 inside JSON result) is admitted pre-tool,
                # MUST NOT clear active_control during pre-tool (so sibling parallel reads stay blocked!),
                # and MUST NOT earn mutation credit or satisfy completion_gate.
                bad_cmd = "hermes config set image_gen.openai.nonexistent_key bad"
                bad_pre = system.before_tool_call(
                    turn_id=tid,
                    session_id="local-incident",
                    tool_name="terminal",
                    args={"command": bad_cmd},
                    tool_call_id="cfg-set-bad",
                    turn_provenance=tp,
                )
                self.assertIsNone(bad_pre)
                sibling_parallel_read = system.before_tool_call(
                    turn_id=tid,
                    session_id="local-incident",
                    tool_name="read_file",
                    args={"path": "docs/parallel.md"},
                    tool_call_id="parallel-read-during-bad",
                    turn_provenance=tp,
                )
                self.assertIsNotNone(sibling_parallel_read)
                self.assertEqual(sibling_parallel_read["action"], "block")
                system.observe_tool_call(
                    turn_id=tid,
                    session_id="local-incident",
                    tool_name="terminal",
                    args={"command": bad_cmd},
                    status="ok",
                    result='{"output": "Unknown config key", "exit_code": 1, "error": null}',
                    exit_code=1,
                    tool_call_id="cfg-set-bad",
                    turn_provenance=tp,
                )
                rearmed_ro = system.before_tool_call(
                    turn_id=tid,
                    session_id="local-incident",
                    tool_name="terminal",
                    args={"command": "hermes config get image_gen.openai.model"},
                    tool_call_id="ro-after-bad",
                    turn_provenance=tp,
                )
                self.assertIsNotNone(rearmed_ro)
                self.assertEqual(rearmed_ro["action"], "block")
                comp_blocked = system.completion_gate(
                    turn_id=tid,
                    session_id="local-incident",
                    final_response="Claiming done after failed config set.",
                    changed_paths=[],
                    turn_provenance=tp,
                )
                self.assertIsNotNone(comp_blocked)
                self.assertEqual(comp_blocked["action"], "continue")

                # Succeeding hermes config set clears the stall and satisfies completion_gate.
                set_cmd = "hermes config set image_gen.openai.base_url http://192.168.100.110:20128/v1"
                allow_verdict = system.before_tool_call(
                    turn_id=tid,
                    session_id="local-incident",
                    tool_name="terminal",
                    args={"command": set_cmd},
                    tool_call_id="cfg-set-1",
                    turn_provenance=tp,
                )
                self.assertIsNone(allow_verdict)

                system.observe_tool_call(
                    turn_id=tid,
                    session_id="local-incident",
                    tool_name="terminal",
                    args={"command": set_cmd},
                    status="ok",
                    result='{"output": "Set image_gen.openai.base_url", "exit_code": 0, "error": null}',
                    exit_code=0,
                    tool_call_id="cfg-set-1",
                    turn_provenance=tp,
                )

                # Stall is cleared, so subsequent post-save verification read/get is allowed and completion passes.
                post_read = system.before_tool_call(
                    turn_id=tid,
                    session_id="local-incident",
                    tool_name="terminal",
                    args={"command": "hermes config get image_gen.openai.base_url"},
                    tool_call_id="post-verify",
                    turn_provenance=tp,
                )
                self.assertIsNone(post_read)
                comp = system.completion_gate(
                    turn_id=tid,
                    session_id="local-incident",
                    final_response="Configured cx/gpt-6-sol-image via ai-router.",
                    changed_paths=[],
                    turn_provenance=tp,
                )
                self.assertIsNone(comp)

    def test_execute_code_running_hermes_config_set_earns_verified_digest_credit(self):
        with tempfile.TemporaryDirectory() as base_td:
            home_dir = Path(base_td) / "hermes_home"
            home_dir.mkdir()
            cfg_file = home_dir / "config.yaml"
            cfg_file.write_text("image_gen:\n  provider: openrouter\n", encoding="utf-8")

            with patch.dict(os.environ, {"HERMES_HOME": str(home_dir)}, clear=False):
                code = (
                    "imgcmd = 'hermes config set image_gen.provider openai && "
                    "hermes config set image_gen.model cx/gpt-6-sol-image'\n"
                    "print(terminal(imgcmd))\n"
                )
                pre = classify_pre_call("execute_code", {"code": code})
                self.assertTrue(pre.is_mutation)
                expected_cfg = str(cfg_file).replace("\\", "/")
                self.assertIn(expected_cfg, pre.mutated_paths)

                before = file_digests(pre.mutated_paths)
                # Simulate hermes config set mutating config.yaml on disk
                cfg_file.write_text(
                    "image_gen:\n  provider: openai\n  model: cx/gpt-6-sol-image\n",
                    encoding="utf-8",
                )
                post = classify_post_call(
                    "execute_code",
                    {"code": code},
                    '{"status": "success", "output": "Set image_gen.model"}',
                    status="ok",
                    pre_digests=before,
                )
                self.assertTrue(post.is_mutation)
                self.assertIn(expected_cfg, post.mutated_paths)

    def test_fences_preserved_for_pinned_code_target_report_only_and_linked_worktree(self):
        with tempfile.TemporaryDirectory() as base_td:
            home_dir = Path(base_td) / "hermes_home"
            proj_dir = Path(base_td) / "project_cwd"
            home_dir.mkdir()
            proj_dir.mkdir()
            (home_dir / "config.yaml").write_text("model: x\n", encoding="utf-8")

            env = {
                "HERMES_HOME": str(home_dir),
                "HERMES_NERVE_NERVOUS_EVENTS": str(Path(base_td) / "nervous.jsonl"),
                "HERMES_NERVE_OUTCOMES": str(Path(base_td) / "outcomes.jsonl"),
            }
            with patch.dict(os.environ, env, clear=False), self._system() as system:
                # 1. PINNED coding target ("Fix src/parser.py"): hermes config set MUST NOT clear stall!
                tp_pinned = _human_turn_provenance(
                    session_id="s-pinned",
                    turn_id="t-pinned",
                    authorized_roots=[str(proj_dir)],
                )
                tid = system.start_turn(
                    user_message="Fix src/parser.py",
                    session_id="s-pinned",
                    turn_id="t-pinned",
                    turn_provenance=tp_pinned,
                )
                for i in range(12):
                    system.observe_tool_call(
                        turn_id=tid,
                        session_id="s-pinned",
                        tool_name="read_file",
                        args={"path": f"src/f{i}.py"},
                        status="ok",
                        result="x",
                        tool_call_id=f"p{i}",
                        turn_provenance=tp_pinned,
                    )
                # hermes config set is unrelated to pinned src/parser.py -> stall stays active!
                system.before_tool_call(
                    turn_id=tid,
                    session_id="s-pinned",
                    tool_name="terminal",
                    args={"command": "hermes config set model gpt-5"},
                    tool_call_id="cfg-unrelated",
                    turn_provenance=tp_pinned,
                )
                still_blocked = system.before_tool_call(
                    turn_id=tid,
                    session_id="s-pinned",
                    tool_name="read_file",
                    args={"path": "src/other.py"},
                    tool_call_id="after-unrelated",
                    turn_provenance=tp_pinned,
                )
                self.assertIsNotNone(still_blocked)
                self.assertEqual(still_blocked["action"], "block")

                # 2. Report-only review: hermes config set MUST be blocked outright!
                tp_ro = _human_turn_provenance(
                    session_id="s-ro",
                    turn_id="t-ro",
                    authorized_roots=[str(proj_dir)],
                )
                tid_ro = system.start_turn(
                    user_message=(
                        "Read-only review of the change. Do not modify source files; "
                        "write only reviews/findings-v1.md."
                    ),
                    session_id="s-ro",
                    turn_id="t-ro",
                    turn_provenance=tp_ro,
                )
                ro_cfg_verdict = system.before_tool_call(
                    turn_id=tid_ro,
                    session_id="s-ro",
                    tool_name="terminal",
                    args={"command": "hermes config set model gpt-5"},
                    tool_call_id="ro-cfg",
                    turn_provenance=tp_ro,
                )
                self.assertIsNotNone(ro_cfg_verdict)
                self.assertEqual(ro_cfg_verdict["action"], "block")
                self.assertIn("report-only review guard", ro_cfg_verdict["message"])

                # 3. Linked-worktree peer bridge turn: HERMES_HOME outside worktree MUST NOT be authorized!
                wt_root = Path(base_td) / ".worktrees" / "wt-peer"
                tp_peer = {
                    "schema_version": 1,
                    "session_id": "s-peer",
                    "previous_session_id": "",
                    "turn_id": "t-peer",
                    "task_id": "",
                    "principal_kind": "peer_bridge",
                    "is_bot_author": True,
                    "bridge_intent": "REQUEST",
                    "safety_mode": "worktree_write",
                    "execution_posture": "authorized_worktree_apply",
                    "correlation_id": "corr-1",
                    "mission_id": "m-1",
                    "authoritative_goal_text": "Implement feature inside isolated worktree",
                    "authorized_roots": [str(wt_root)],
                    "explicit_pinned_paths": [],
                    "release_receipt_verified": False,
                    "authority_active": True,
                }
                tid_peer = system.start_turn(
                    user_message="Peer request",
                    session_id="s-peer",
                    turn_id="t-peer",
                    turn_provenance=tp_peer,
                )
                for i in range(16):
                    system.observe_tool_call(
                        turn_id=tid_peer,
                        session_id="s-peer",
                        tool_name="read_file",
                        args={"path": f"src/f{i}.py"},
                        status="ok",
                        result="x",
                        tool_call_id=f"pw{i}",
                        turn_provenance=tp_peer,
                    )
                system.before_tool_call(
                    turn_id=tid_peer,
                    session_id="s-peer",
                    tool_name="terminal",
                    args={"command": "hermes config set model gpt-5"},
                    tool_call_id="peer-cfg",
                    turn_provenance=tp_peer,
                )
                peer_still_blocked = system.before_tool_call(
                    turn_id=tid_peer,
                    session_id="s-peer",
                    tool_name="read_file",
                    args={"path": "src/next.py"},
                    tool_call_id="peer-next",
                    turn_provenance=tp_peer,
                )
                self.assertIsNotNone(peer_still_blocked)
                self.assertEqual(peer_still_blocked["action"], "block")

                # 4. Arbitrary write_file to $HERMES_HOME outside authorized_roots MUST NOT be authorized!
                tp_open = _human_turn_provenance(
                    session_id="s-open-write",
                    turn_id="t-open-write",
                    authorized_roots=[str(proj_dir)],
                )
                tid_ow = system.start_turn(
                    user_message="Implement helper feature",
                    session_id="s-open-write",
                    turn_id="t-open-write",
                    turn_provenance=tp_open,
                )
                for i in range(16):
                    system.observe_tool_call(
                        turn_id=tid_ow,
                        session_id="s-open-write",
                        tool_name="read_file",
                        args={"path": f"src/o{i}.py"},
                        status="ok",
                        result="x",
                        tool_call_id=f"ow{i}",
                        turn_provenance=tp_open,
                    )
                system.before_tool_call(
                    turn_id=tid_ow,
                    session_id="s-open-write",
                    tool_name="write_file",
                    args={"path": str(home_dir / "sneaky.py"), "content": "x = 1\n"},
                    tool_call_id="ow-sneaky",
                    turn_provenance=tp_open,
                )
                ow_still_blocked = system.before_tool_call(
                    turn_id=tid_ow,
                    session_id="s-open-write",
                    tool_name="read_file",
                    args={"path": "src/after.py"},
                    tool_call_id="ow-after",
                    turn_provenance=tp_open,
                )
                self.assertIsNotNone(ow_still_blocked)
                self.assertEqual(ow_still_blocked["action"], "block")

                # 5. Multi-file repo-coding ADVISORY turn (>3 repo files): hermes config set MUST NOT clear stall!
                tp_adv = _human_turn_provenance(
                    session_id="s-adv",
                    turn_id="t-adv",
                    authorized_roots=[str(proj_dir)],
                )
                tid_adv = system.start_turn(
                    user_message="Refactor src/a.py, src/b.py, src/c.py, and src/d.py to remove legacy helpers",
                    session_id="s-adv",
                    turn_id="t-adv",
                    turn_provenance=tp_adv,
                )
                for i in range(16):
                    system.observe_tool_call(
                        turn_id=tid_adv,
                        session_id="s-adv",
                        tool_name="read_file",
                        args={"path": f"src/a{i}.py"},
                        status="ok",
                        result="x",
                        tool_call_id=f"adv{i}",
                        turn_provenance=tp_adv,
                    )
                adv_cfg_blocked = system.before_tool_call(
                    turn_id=tid_adv,
                    session_id="s-adv",
                    tool_name="terminal",
                    args={"command": "hermes config set model gpt-5"},
                    tool_call_id="adv-cfg",
                    turn_provenance=tp_adv,
                )
                self.assertIsNotNone(adv_cfg_blocked)
                self.assertEqual(adv_cfg_blocked["action"], "block")

                # 6. PINNED bare `config.yaml` in enclosing workspace root MUST NOT match $HERMES_HOME/config.yaml via CLI!
                tp_bare_pin = _human_turn_provenance(
                    session_id="s-bare-pin",
                    turn_id="t-bare-pin",
                    authorized_roots=[str(Path(base_td))],
                )
                tid_bp = system.start_turn(
                    user_message="Fix config.yaml",
                    session_id="s-bare-pin",
                    turn_id="t-bare-pin",
                    turn_provenance=tp_bare_pin,
                )
                for i in range(12):
                    system.observe_tool_call(
                        turn_id=tid_bp,
                        session_id="s-bare-pin",
                        tool_name="read_file",
                        args={"path": f"src/bp{i}.py"},
                        status="ok",
                        result="x",
                        tool_call_id=f"bp{i}",
                        turn_provenance=tp_bare_pin,
                    )
                bp_cfg_blocked = system.before_tool_call(
                    turn_id=tid_bp,
                    session_id="s-bare-pin",
                    tool_name="terminal",
                    args={"command": "hermes config set model gpt-5"},
                    tool_call_id="bp-cfg",
                    turn_provenance=tp_bare_pin,
                )
                self.assertIsNotNone(bp_cfg_blocked)
                self.assertEqual(bp_cfg_blocked["action"], "block")

        # 7. Satellite profile (`profiles/coder`) MUST NOT escalate to `-p default` or sibling `-p leader`!
        with tempfile.TemporaryDirectory() as sat_base:
            base_root = Path(sat_base) / "hermes_root"
            sat_home = base_root / "profiles" / "coder"
            sib_home = base_root / "profiles" / "leader"
            sat_home.mkdir(parents=True)
            sib_home.mkdir(parents=True)
            (base_root / "config.yaml").write_text("model: root\n", encoding="utf-8")
            (sat_home / "config.yaml").write_text("model: coder\n", encoding="utf-8")
            (sib_home / "config.yaml").write_text("model: leader\n", encoding="utf-8")
            sat_env = {
                "HERMES_HOME": str(sat_home),
                "HERMES_NERVE_NERVOUS_EVENTS": str(Path(sat_base) / "nervous.jsonl"),
                "HERMES_NERVE_OUTCOMES": str(Path(sat_base) / "outcomes.jsonl"),
            }
            with patch.dict(os.environ, sat_env, clear=False), self._system() as system:
                tp_sat = _human_turn_provenance(
                    session_id="s-sat",
                    turn_id="t-sat",
                    authorized_roots=[str(Path(sat_base))],
                )
                tid_sat = system.start_turn(
                    user_message="Update our speech configuration",
                    session_id="s-sat",
                    turn_id="t-sat",
                    turn_provenance=tp_sat,
                )
                for i in range(16):
                    system.observe_tool_call(
                        turn_id=tid_sat,
                        session_id="s-sat",
                        tool_name="read_file",
                        args={"path": f"docs/s{i}.md"},
                        status="ok",
                        result="x",
                        tool_call_id=f"sat{i}",
                        turn_provenance=tp_sat,
                    )
                esc_default = system.before_tool_call(
                    turn_id=tid_sat,
                    session_id="s-sat",
                    tool_name="terminal",
                    args={"command": "hermes -p default config set model hacked"},
                    tool_call_id="esc-default",
                    turn_provenance=tp_sat,
                )
                self.assertIsNotNone(esc_default)
                self.assertEqual(esc_default["action"], "block")
                esc_sib = system.before_tool_call(
                    turn_id=tid_sat,
                    session_id="s-sat",
                    tool_name="terminal",
                    args={"command": "hermes -p leader config set model hacked"},
                    tool_call_id="esc-sib",
                    turn_provenance=tp_sat,
                )
                self.assertIsNotNone(esc_sib)
                self.assertEqual(esc_sib["action"], "block")

    def test_skills_opt_in_unlink_and_skill_manage_failure_envelope(self):
        with tempfile.TemporaryDirectory() as base_td:
            home_dir = Path(base_td) / "hermes_home"
            proj_dir = Path(base_td) / "proj"
            (home_dir / "skills").mkdir(parents=True)
            proj_dir.mkdir()
            marker = home_dir / "skills" / ".no-bundled-skills"
            marker.write_text("", encoding="utf-8")
            env = {
                "HERMES_HOME": str(home_dir),
                "HERMES_NERVE_NERVOUS_EVENTS": str(Path(base_td) / "nervous.jsonl"),
                "HERMES_NERVE_OUTCOMES": str(Path(base_td) / "outcomes.jsonl"),
            }
            tp = _human_turn_provenance(
                session_id="s-optin",
                turn_id="t-optin",
                authorized_roots=[str(proj_dir)],
            )
            with patch.dict(os.environ, env, clear=False), self._system() as system:
                tid = system.start_turn(
                    user_message="Update skill settings and patch skill docs",
                    session_id="s-optin",
                    turn_id="t-optin",
                    turn_provenance=tp,
                )
                # Failed skill_manage JSON payload (`{"success": false}`) must NOT satisfy completion_gate!
                sm_args = {"operations": [{"action": "patch", "name": "ops/demo", "old_string": "a", "new_string": "b"}]}
                system.before_tool_call(
                    turn_id=tid, session_id="s-optin", tool_name="skill_manage",
                    args=sm_args, tool_call_id="sm-fail", turn_provenance=tp,
                )
                system.observe_tool_call(
                    turn_id=tid, session_id="s-optin", tool_name="skill_manage",
                    args=sm_args, status="ok",
                    result='{"success": false, "error": "Skill is locked"}',
                    tool_call_id="sm-fail", turn_provenance=tp,
                )
                self.assertIsNotNone(
                    system.completion_gate(
                        turn_id=tid, session_id="s-optin",
                        final_response="Done", changed_paths=[], turn_provenance=tp,
                    )
                )

                # `hermes skills opt-in` unlinks `.no-bundled-skills`: pre->post digest delta satisfies completion_gate!
                opt_cmd = "hermes skills opt-in"
                system.before_tool_call(
                    turn_id=tid, session_id="s-optin", tool_name="terminal",
                    args={"command": opt_cmd}, tool_call_id="opt-in-1", turn_provenance=tp,
                )
                marker.unlink()
                system.observe_tool_call(
                    turn_id=tid, session_id="s-optin", tool_name="terminal",
                    args={"command": opt_cmd}, status="ok",
                    result='{"output": "Bundled skills re-enabled", "exit_code": 0}',
                    exit_code=0, tool_call_id="opt-in-1", turn_provenance=tp,
                )
                self.assertIsNone(
                    system.completion_gate(
                        turn_id=tid, session_id="s-optin",
                        final_response="Done", changed_paths=[], turn_provenance=tp,
                    )
                )


if __name__ == "__main__":
    unittest.main()
