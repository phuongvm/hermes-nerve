"""TDD tests for Task 1.5: unified pre_verify / pre_verify_no_edits runtime arbitration."""
from __future__ import annotations

import importlib.util
import inspect
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class _StubDecision:
    value: str
    confidence: float = 0.96
    probabilities: dict[str, float] | None = None
    receipt_id: str = "stub-receipt"
    usage: dict[str, int] = field(default_factory=lambda: {"input_tokens": 20, "output_tokens": 5})

    def __post_init__(self) -> None:
        if self.probabilities is None:
            self.probabilities = {self.value: self.confidence}


class _StubWorkEngine:
    def __init__(self, verify_value: str = "FAIL") -> None:
        self.verify_value = verify_value
        self.verify_calls = 0

    def decide(self, **_kwargs: Any) -> _StubDecision:
        return _StubDecision("ACCEPT", receipt_id="preflight-accept")

    def verify(self, **_kwargs: Any) -> _StubDecision:
        self.verify_calls += 1
        return _StubDecision(self.verify_value, receipt_id=f"verify-{self.verify_calls}")


class _ArbitrationHostCtx:
    """Minimal PluginContext double exposing both register_hook and register_pre_verify_no_edits."""

    def __init__(
        self,
        home: Path,
        settings: dict[str, Any] | None = None,
        dispatcher: Any = None,
    ) -> None:
        self.home = home
        self.plugin_id = "nerve"
        self.settings: dict[str, Any] = {
            "work_supervision_db": str(home / "work-supervision.sqlite3"),
            "remote_data_dir": str(home / "remote"),
            **(settings or {}),
        }
        self.tools: dict[str, tuple[Any, Any]] = {}
        self.hooks: list[tuple[str, Any]] = []
        self.pre_verify_no_edits_cbs: list[Any] = []
        self.middleware: list[tuple[str, Any]] = []
        self.engine: Any = None
        self._unload_callbacks: list[Any] = []
        if dispatcher is not None:
            self.dispatch_tool = dispatcher

    def get_config(self, key: str, default: Any = None) -> Any:
        return self.settings.get(key, default)

    def register_tool(self, *, name: str, schema: Any = None, handler: Any = None, **_kwargs: Any) -> None:
        self.tools[name] = (schema, handler)

    def register_hook(self, name: str, callback: Any, **_kwargs: Any) -> None:
        self.hooks.append((name, callback))

    def register_pre_verify_no_edits(self, callback: Any) -> None:
        self.pre_verify_no_edits_cbs.append(callback)

    def register_middleware(self, kind: str, callback: Any) -> None:
        self.middleware.append((kind, callback))

    def register_context_engine(self, engine: Any) -> None:
        self.engine = engine

    def on_unload(self, callback: Any) -> None:
        self._unload_callbacks.append(callback)

    def hook(self, name: str) -> Any:
        matches = [cb for hook_name, cb in self.hooks if hook_name == name]
        assert matches, f"expected hook {name!r} to be registered"
        return matches[0]


def _load_fresh_plugin(module_name: str = "hermes_nerve_arbitration_test"):
    prefix = f"{module_name}."
    for key in list(sys.modules):
        if key == module_name or key.startswith(prefix):
            sys.modules.pop(key, None)
    spec = importlib.util.spec_from_file_location(
        module_name,
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_provenance(
    *,
    session_id: str = "sess-arb-1",
    previous_session_id: str = "",
    turn_id: str = "turn-arb-1",
    task_id: str = "",
    principal_kind: str = "human",
    execution_posture: str = "interactive_task",
    authoritative_goal_text: str | None = "Edit app.py to fix bug and run regression tests.",
    authorized_roots: list[str] | None = None,
    explicit_pinned_paths: list[str] | None = None,
    release_receipt_verified: bool = False,
    authority_active: bool = True,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "session_id": session_id,
        "previous_session_id": previous_session_id,
        "turn_id": turn_id,
        "task_id": task_id,
        "principal_kind": principal_kind,
        "is_bot_author": False,
        "bridge_intent": "NONE",
        "safety_mode": "standard",
        "execution_posture": execution_posture,
        "correlation_id": "",
        "mission_id": "",
        "authoritative_goal_text": authoritative_goal_text,
        "authorized_roots": list(authorized_roots or []),
        "explicit_pinned_paths": list(explicit_pinned_paths or []),
        "release_receipt_verified": release_receipt_verified,
        "authority_active": authority_active,
    }


class PreVerifyArbitrationTests(unittest.TestCase):
    def _isolated_env(self, td: str) -> dict[str, str]:
        home = Path(td)
        return {
            "HERMES_HOME": str(home),
            "HERMES_NERVE_SUPERVISION_DB": str(home / "work-supervision.sqlite3"),
            "HERMES_NERVE_NERVOUS_EVENTS": str(home / "nervous-events.jsonl"),
            "HERMES_NERVE_ACCOUNTING_RECEIPTS": str(home / "accounting-receipts.jsonl"),
            "HERMES_NERVE_OUTCOMES": str(home / "outcomes.jsonl"),
            "HERMES_NERVE_POLICY_MEMORY": str(home / "policy.jsonl"),
            "HERMES_NERVE_PREFERENCES": str(home / "preferences.json"),
            "HERMES_NERVE_GATE_EVENTS": str(home / "gate-events.jsonl"),
            "HERMES_KANBAN_TASK": "",
            "HERMES_KANBAN_TASK_ID": "",
            "HERMES_KANBAN_RUN_ID": "",
            "HERMES_KANBAN_CLAIM_LOCK": "",
            "HERMES_KANBAN_CLAIM_IDENTITY": "",
            "HERMES_DELEGATED_CHILD_CONTEXT": "",
        }

    def _bind_supervised_card(self, mod: Any, engine: _StubWorkEngine, task_id: str = "t_deadbeef") -> Any:
        run_identity_cls = mod.hermes_nerve.work.models.RunIdentity
        sup = mod.work_runtime.supervisor()
        sup.engine_factory = lambda: engine
        bound = sup.bind_contract(
            task_id=task_id,
            goal="Implement feature and pass unit tests",
            criteria=[
                {
                    "id": "DOD-01",
                    "description": "Unit tests pass cleanly",
                    "kind": "test",
                    "required_evidence": ["test_result"],
                }
            ],
            actor="orchestrator",
        )
        contract_hash = str(bound["contract"]["contract_hash"])
        ident = run_identity_cls(
            task_id=task_id,
            run_id=1,
            contract_hash=contract_hash,
            claim_identity="claim-arb-1",
            worker_id="worker-arb-1",
        )
        sup.bind_run(ident)
        return ident

    def test_fat_cat_supervised_card_delegates_exclusively_to_work_supervision_without_nudge_cap_leak(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            dispatched: list[tuple[str, dict[str, Any]]] = []

            def _fake_dispatch(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
                dispatched.append((tool_name, dict(args)))
                return {"ok": True, "status": "done"}

            with patch.dict(os.environ, self._isolated_env(td), clear=False):
                mod = _load_fresh_plugin("nerve_arb_fat_cat_sup")
                with mod.nervous.NervousSystem(
                    engine_factory=lambda: (_ for _ in ()).throw(RuntimeError("offline test"))
                ) as local_ns:
                    mod.nervous._default = local_ns
                    ctx = _ArbitrationHostCtx(
                        home,
                        {
                            "nerve_profile": "fat_cat",
                            "nervous_enabled": True,
                            "nervous_mode": "correct_next",
                            "nervous_accounting_receipts": True,
                            "work_supervision_enabled": True,
                            "work_supervision_mode": "shadow",
                        },
                        dispatcher=_fake_dispatch,
                    )
                    mod.register(ctx)
                    self.assertEqual(len(ctx.pre_verify_no_edits_cbs), 1)
                    pre_llm = ctx.hook("pre_llm_call")
                    pre_verify = ctx.hook("pre_verify")
                    pre_verify_no_edits = ctx.pre_verify_no_edits_cbs[0]

                    stub_engine = _StubWorkEngine(verify_value="FAIL")
                    ident = self._bind_supervised_card(mod, stub_engine, task_id="t_deadbeef")

                    tp = _make_provenance(
                        session_id="sess-sup-1",
                        turn_id="turn-sup-1",
                        task_id=ident.task_id,
                        explicit_pinned_paths=["app.py"],
                    )
                    pre_llm(
                        user_message="Edit app.py to fix bug and run regression tests.",
                        session_id="sess-sup-1",
                        turn_id="turn-sup-1",
                        task_id=ident.task_id,
                        turn_provenance=tp,
                    )

                    # 4 consecutive unmet calls (exceeding nervous's <= 2 unsupervised nudge cap!)
                    # MUST all be enforced by work_supervision and never converted into PASS.
                    for attempt in range(4):
                        if attempt % 2 == 0:
                            verdict = pre_verify(
                                session_id="sess-sup-1",
                                turn_id="turn-sup-1",
                                task_id="",  # resolved from active turn_provenance["task_id"]!
                                turn_provenance=tp,
                                final_response="Claiming done early",
                            )
                        else:
                            verdict = pre_verify_no_edits(
                                assignment_id="tp:turn-sup-1",
                                session_id="sess-sup-1",
                                turn_id="turn-sup-1",
                                task_id="",
                                turn_provenance=tp,
                            )
                        self.assertIsInstance(verdict, dict, f"attempt {attempt} unexpectedly passed")
                        self.assertEqual(verdict.get("action"), "continue")

                    # Nervous recorded explicit deferral receipts without incrementing completion_nudges.
                    local_ns.flush_io(timeout=2.0)
                    receipts = local_ns.accounting_receipts(session_id="sess-sup-1", turn_id="turn-sup-1")
                    defer_receipts = [
                        r for r in receipts
                        if r.get("stage") == "completion_gate"
                        and r.get("guard_disposition") == "deferred_to_work_supervision"
                    ]
                    self.assertEqual(len(defer_receipts), 4)
                    st = local_ns.status(turn_id="turn-sup-1", session_id="sess-sup-1")
                    self.assertEqual(st.get("completion_nudges"), 0)

                    # Once work_supervision verifies PASS, pre_verify returns None (terminal controller
                    # completion) even though nervous itself saw 0 mutations on app.py.
                    stub_engine.verify_value = "PASS"
                    mod.work_runtime.supervisor().observe_evidence(
                        ident,
                        value={"output": "1 passed", "exit_code": 0},
                        kind="test_result",
                        source="controller_observed",
                        criterion_id="DOD-01",
                        tool_name="terminal",
                        is_error=False,
                    )
                    passed_verdict = pre_verify(
                        session_id="sess-sup-1",
                        turn_id="turn-sup-1",
                        turn_provenance=tp,
                        final_response="Implemented and verified.",
                    )
                    self.assertIsNone(passed_verdict)
                    self.assertTrue(any(name == "kanban_complete" for name, _ in dispatched))
                    mod.work_runtime.set_tool_dispatcher(None)

    def test_unsupervised_and_zero_controller_authority_turns_fall_back_to_nervous(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            with patch.dict(os.environ, self._isolated_env(td), clear=False):
                mod = _load_fresh_plugin("nerve_arb_fallback")
                with mod.nervous.NervousSystem(
                    engine_factory=lambda: (_ for _ in ()).throw(RuntimeError("offline test"))
                ) as local_ns:
                    mod.nervous._default = local_ns
                    ctx = _ArbitrationHostCtx(
                        home,
                        {
                            "nerve_profile": "fat_cat",
                            "nervous_enabled": True,
                            "nervous_mode": "correct_next",
                            "nervous_accounting_receipts": True,
                            "work_supervision_enabled": True,
                            "work_supervision_mode": "shadow",
                        },
                        dispatcher=None,  # No controller tool_dispatcher
                    )
                    mod.register(ctx)
                    pre_llm = ctx.hook("pre_llm_call")
                    pre_verify = ctx.hook("pre_verify")
                    pre_verify_no_edits = ctx.pre_verify_no_edits_cbs[0]

                    # Case A: Plain interactive turn with no task_id -> nervous enforces & caps nudges at 2.
                    tp_chat = _make_provenance(
                        session_id="sess-chat-1",
                        turn_id="turn-chat-1",
                        task_id="",
                        explicit_pinned_paths=["app.py"],
                    )
                    pre_llm(
                        user_message="Edit app.py to fix bug and run regression tests.",
                        session_id="sess-chat-1",
                        turn_id="turn-chat-1",
                        turn_provenance=tp_chat,
                    )
                    r1 = pre_verify_no_edits(
                        assignment_id="tp:turn-chat-1",
                        session_id="sess-chat-1",
                        turn_id="turn-chat-1",
                        turn_provenance=tp_chat,
                    )
                    self.assertIsInstance(r1, dict)
                    self.assertEqual(r1.get("action"), "continue")
                    r2 = pre_verify(
                        session_id="sess-chat-1",
                        turn_id="turn-chat-1",
                        turn_provenance=tp_chat,
                        changed_paths=[],
                    )
                    self.assertIsInstance(r2, dict)
                    self.assertEqual(r2.get("action"), "continue")
                    # 3rd unmet unsupervised nudge hits <= 2 cap -> returns None cleanly.
                    r3 = pre_verify(
                        session_id="sess-chat-1",
                        turn_id="turn-chat-1",
                        turn_provenance=tp_chat,
                        changed_paths=[],
                    )
                    self.assertIsNone(r3)

                    # Case B: Bound RunIdentity exists, BUT child-fenced without tool_dispatcher
                    # (zero controller/terminal authority in work_supervision) -> MUST fall back to nervous
                    # instead of creating a zero-authority gap!
                    stub_engine = _StubWorkEngine(verify_value="FAIL")
                    ident = self._bind_supervised_card(mod, stub_engine, task_id="t_cafe1234")
                    with patch.dict(os.environ, {"HERMES_DELEGATED_CHILD_CONTEXT": "1"}, clear=False):
                        self.assertFalse(
                            mod.work_hooks.holds_completion_authority(
                                task_id=ident.task_id,
                                session_id="sess-child-1",
                            )
                        )
                        tp_child = _make_provenance(
                            session_id="sess-child-1",
                            turn_id="turn-child-1",
                            task_id=ident.task_id,
                            principal_kind="subagent_delegate",
                            explicit_pinned_paths=["app.py"],
                        )
                        pre_llm(
                            user_message="Edit app.py to fix bug and run regression tests.",
                            session_id="sess-child-1",
                            turn_id="turn-child-1",
                            task_id=ident.task_id,
                            turn_provenance=tp_child,
                        )
                        fallback_res = pre_verify(
                            session_id="sess-child-1",
                            turn_id="turn-child-1",
                            task_id=ident.task_id,
                            turn_provenance=tp_child,
                            changed_paths=[],
                        )
                        self.assertIsInstance(fallback_res, dict)
                        self.assertEqual(fallback_res.get("action"), "continue")
                        self.assertEqual(stub_engine.verify_calls, 0)

    def test_session_rotation_and_hook_keyword_forwarding_across_registered_hooks(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            with patch.dict(os.environ, self._isolated_env(td), clear=False):
                mod = _load_fresh_plugin("nerve_arb_rotation")
                with mod.nervous.NervousSystem(
                    engine_factory=lambda: (_ for _ in ()).throw(RuntimeError("offline test"))
                ) as local_ns:
                    mod.nervous._default = local_ns
                    ctx = _ArbitrationHostCtx(
                        home,
                        {
                            "nerve_profile": "legacy",
                            "nervous_enabled": True,
                            "nervous_mode": "correct_next",
                            "nervous_accounting_receipts": True,
                            "work_supervision_enabled": True,
                        },
                    )
                    mod.register(ctx)

                    # Verify explicit turn_provenance support in hook signatures
                    for fn in (
                        mod.nervous.pre_llm_call,
                        mod.nervous.pre_tool_call,
                        mod.nervous.post_tool_call,
                        mod.nervous.pre_verify,
                        mod.nervous.pre_verify_no_edits,
                        mod.work_hooks.pre_llm_call,
                        mod.work_hooks.pre_tool_call,
                        mod.work_hooks.post_tool_call,
                        mod.work_hooks.pre_verify,
                    ):
                        sig = inspect.signature(fn)
                        self.assertIn("turn_provenance", sig.parameters, f"{fn.__module__}.{fn.__name__} missing turn_provenance")

                    pre_llm = ctx.hook("pre_llm_call")
                    pre_tool = ctx.hook("pre_tool_call")
                    post_tools = [cb for name, cb in ctx.hooks if name == "post_tool_call"]
                    pre_verify_no_edits = ctx.pre_verify_no_edits_cbs[0]

                    tp_start = _make_provenance(
                        session_id="sess-seg-1",
                        turn_id="turn-rot-1",
                        explicit_pinned_paths=["app.py"],
                    )
                    pre_llm(
                        user_message="Edit app.py to fix bug and run regression tests.",
                        session_id="sess-seg-1",
                        turn_id="turn-rot-1",
                        task_id="",
                        turn_provenance=tp_start,
                    )
                    pre_tool(
                        tool_name="read_file",
                        args={"path": "app.py"},
                        tool_call_id="call-1",
                        session_id="sess-seg-1",
                        turn_id="turn-rot-1",
                        task_id="",
                        turn_provenance=tp_start,
                    )
                    for cb in post_tools:
                        cb(
                            tool_name="read_file",
                            args={"path": "app.py"},
                            result="def run(): pass",
                            status="ok",
                            tool_call_id="call-1",
                            session_id="sess-seg-1",
                            turn_id="turn-rot-1",
                            task_id="",
                            turn_provenance=tp_start,
                        )

                    # Rotate session segment mid-turn via turn_provenance["previous_session_id"]
                    tp_rotated = _make_provenance(
                        session_id="sess-seg-2",
                        previous_session_id="sess-seg-1",
                        turn_id="turn-rot-1",
                        explicit_pinned_paths=["app.py"],
                    )
                    verdict = pre_verify_no_edits(
                        assignment_id="tp:turn-rot-1",
                        session_id="sess-seg-2",
                        turn_id="turn-rot-1",
                        task_id="",
                        turn_provenance=tp_rotated,
                    )
                    self.assertIsInstance(verdict, dict)
                    self.assertEqual(verdict.get("action"), "continue")
                    st = local_ns.status(session_id="sess-seg-2")
                    self.assertTrue(st.get("active"))
                    self.assertEqual(st.get("turn_id"), "turn-rot-1")
                    self.assertEqual(st.get("tool_actions"), 1)

    def test_headless_kanban_worker_routes_pre_verify_to_work_supervision_with_zero_tools(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            env = {
                **self._isolated_env(td),
                "HERMES_KANBAN_TASK": "t_12345678",
                "HERMES_KANBAN_RUN_ID": "1",
                "HERMES_KANBAN_CLAIM_LOCK": "claim-headless-1",
                "HERMES_NERVE_OFFLINE_VERIFY": "1",
            }
            with patch.dict(os.environ, env, clear=False):
                mod = _load_fresh_plugin("nerve_arb_headless")
                ctx = _ArbitrationHostCtx(home, {"nerve_profile": "fat_cat"})
                mod.register(ctx)
                self.assertEqual(ctx.tools, {})
                stub_engine = _StubWorkEngine(verify_value="FAIL")
                ident = self._bind_supervised_card(mod, stub_engine, task_id="t_12345678")
                with patch.dict(
                    os.environ,
                    {
                        "HERMES_KANBAN_TASK": ident.task_id,
                        "HERMES_KANBAN_RUN_ID": str(ident.run_id),
                        "HERMES_KANBAN_CLAIM_LOCK": ident.claim_identity,
                        "HERMES_NERVE_CONTRACT_HASH": ident.contract_hash,
                    },
                    clear=False,
                ):
                    pre_verify = ctx.hook("pre_verify")
                    res = pre_verify(task_id=ident.task_id, session_id="sess-hl-1")
                    self.assertIsInstance(res, dict)
                    self.assertEqual(res.get("action"), "continue")


if __name__ == "__main__":
    unittest.main()
