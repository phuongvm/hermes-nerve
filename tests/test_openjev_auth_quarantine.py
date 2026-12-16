"""Task 1.6 (H2/H6): OpenJev lazy profile-scoped credentials + shared AUTH_QUARANTINED breaker.

Seams under test:
- plugin ``register()``            -> zero secret resolution at registration (multiplex-safe)
- ``OpenJevClient.system_one``     -> lazy per-request credential snapshot, failure routing, fail-fast
- ``OpenJevCircuitBreaker``        -> CLOSED / OPEN / HALF_OPEN / AUTH_QUARANTINED + generation fencing
- ``reflex.config.get_provider``   -> shared keyed breakers across fresh ``DecisionEngine()`` + per-home config
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from hermes_nerve.engine import DecisionEngine
from hermes_nerve.reflex import config as reflex_config
from hermes_nerve.reflex.openjev import (
    OpenJevAuthQuarantinedError,
    OpenJevCircuitBreaker,
    OpenJevCircuitOpenError,
    OpenJevClient,
    OpenJevError,
)

ROOT = Path(__file__).resolve().parents[1]
TOKEN_ENV = "HERMES_REFLEX_OPENJEV_TOKEN"
Q = {"q": {"type": "noul", "instructions": "test"}}
OK_BODY = json.dumps({"answers": {"q": {"type": "noul", "noul": 0.8}}, "usage": {}}).encode()


class _UnscopedSecretError(RuntimeError):
    pass


def _fake_secret_scope(*, multiplex: bool, scope: dict | None, calls: list | None = None):
    """Stand-in for ``agent.secret_scope`` mirroring its fail-closed contract."""
    mod = types.ModuleType("agent.secret_scope")
    holder = {"scope": scope}

    def is_multiplex_active():
        return multiplex

    def get_secret(name, default=None):
        if calls is not None:
            calls.append(name)
        bound = holder["scope"]
        if bound is not None:
            return bound.get(name, default)
        if multiplex:
            raise _UnscopedSecretError(name)
        return os.environ.get(name, default)

    mod.is_multiplex_active = is_multiplex_active
    mod.get_secret = get_secret
    mod.UnscopedSecretError = _UnscopedSecretError
    mod._holder = holder
    return mod


def _install_scope(test: unittest.TestCase, mod) -> None:
    p = patch.dict(sys.modules, {"agent": types.ModuleType("agent"), "agent.secret_scope": mod})
    p.start()
    test.addCleanup(p.stop)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        srv = self.server
        with srv.lock:
            srv.hits += 1
            srv.auth_headers.append(self.headers.get("Authorization") or "")
        n = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(n))
        token = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
        if token not in srv.good_tokens:
            raw = json.dumps({"error": "invalid token " + srv.body_secret}).encode()
            self.send_response(401)
        else:
            labels = list(payload["questions"]["decision"]["criteria"])
            raw = json.dumps({
                "id": "x", "model": "openjev-test",
                "answers": {"decision": {"type": "choice", "choice": labels[0],
                                         "probabilities": {labels[0]: 0.9, labels[1]: 0.1}, "confidence": 0.8}},
                "usage": {},
            }).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, good_tokens=(), body_secret="BODY-SECRET-XYZ"):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.lock = threading.Lock()
        self.hits = 0
        self.auth_headers: list[str] = []
        self.good_tokens = set(good_tokens)
        self.body_secret = body_secret


def _decide():
    return DecisionEngine().decide(state={"x": 1}, instructions="choose", choices=["WATCH", "REPLAN"],
                                   contract="dev17/openjev/v1")


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = patch.dict(os.environ, {"HERMES_HOME": self.tmp.name}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(TOKEN_ENV, None)
        reflex_config.configure(backend="jev")
        self.addCleanup(reflex_config.configure, backend="jev")

    def _server(self, **kw) -> _Server:
        srv = _Server(**kw)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv


class RegisterResolvesNoSecretsTests(_Base):
    def test_register_performs_zero_secret_resolution_under_multiplex(self):
        calls: list[str] = []
        _install_scope(self, _fake_secret_scope(multiplex=True, scope=None, calls=calls))
        os.environ[TOKEN_ENV] = "LAUNCH-PROFILE-SECRET"
        for name in ("HERMES_REFLEX_LAYA_TOKEN", "HERMES_REFLEX_SYSTEMONE_TOKEN", "HERMES_REFLEX_D1_TOKEN"):
            os.environ[name] = "LAUNCH-PROFILE-SECRET"
        self.addCleanup(lambda: [os.environ.pop(n, None) for n in (
            TOKEN_ENV, "HERMES_REFLEX_LAYA_TOKEN", "HERMES_REFLEX_SYSTEMONE_TOKEN", "HERMES_REFLEX_D1_TOKEN")])

        spec = importlib.util.spec_from_file_location(
            "nerve_auth_quarantine_root", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(mod)

        home = Path(self.tmp.name)

        class Ctx:
            def get_config(self, key, default=None):
                return {"work_supervision_db": str(home / "work.db"), "remote_data_dir": str(home / "remote"),
                        "reflex_backend": "openjev"}.get(key, default)

            def register_tool(self, **kwargs):
                pass

            def register_hook(self, name, callback):
                pass

            def register_context_engine(self, engine):
                pass

        real_getenv = os.getenv
        getenv_names: list[str] = []

        def spy_getenv(name, default=None):
            getenv_names.append(name)
            return real_getenv(name, default)

        with patch.object(mod.reflex, "configure", wraps=mod.reflex.configure) as conf, \
                patch("os.getenv", side_effect=spy_getenv):
            mod.register(Ctx())

        token_reads = [n for n in getenv_names + calls if n.startswith("HERMES_REFLEX_") and n.endswith("_TOKEN")]
        self.assertEqual(token_reads, [])
        self.assertTrue(conf.called)
        for call in conf.call_args_list:
            for key in ("laya_token", "openjev_token", "systemone_token", "d1_token"):
                self.assertEqual(call.kwargs[key], "", key)
                self.assertNotIn("LAUNCH-PROFILE-SECRET", repr(call.kwargs))


class LazyCredentialTests(_Base):
    def test_credentials_resolve_lazily_per_request_inside_active_scope(self):
        calls: list[str] = []
        scope_mod = _fake_secret_scope(multiplex=True, scope={TOKEN_ENV: "tok-A"}, calls=calls)
        _install_scope(self, scope_mod)
        seen: list[str] = []

        def transport(url, headers, body, timeout):
            seen.append(headers.get("Authorization", ""))
            return 200, OK_BODY, {}

        client = OpenJevClient(base_url="http://127.0.0.1:3000", transport=transport)
        self.assertEqual(calls, [])  # construction resolves nothing
        client.system_one(state="x", questions=Q)
        scope_mod._holder["scope"] = {TOKEN_ENV: "tok-B"}
        client.system_one(state="x", questions=Q)
        self.assertEqual(seen, ["Bearer tok-A", "Bearer tok-B"])

    def test_multiplex_without_scope_never_falls_back_to_launch_environment(self):
        _install_scope(self, _fake_secret_scope(multiplex=True, scope=None))
        os.environ[TOKEN_ENV] = "LAUNCH-PROFILE-SECRET"
        self.addCleanup(os.environ.pop, TOKEN_ENV, None)
        sockets = []

        def transport(url, headers, body, timeout):
            sockets.append(headers)
            return 200, OK_BODY, {}

        client = OpenJevClient(base_url="http://127.0.0.1:3000", transport=transport)
        with self.assertRaises(OpenJevError) as ctx:
            client.system_one(state="x", questions=Q)
        self.assertEqual(sockets, [])
        self.assertNotIn("LAUNCH-PROFILE-SECRET", str(ctx.exception))

    def test_routed_scope_miss_sends_no_launch_token(self):
        # Scope bound for the routed profile but it holds no token: never borrow the launch env value.
        _install_scope(self, _fake_secret_scope(multiplex=True, scope={}))
        os.environ[TOKEN_ENV] = "LAUNCH-PROFILE-SECRET"
        self.addCleanup(os.environ.pop, TOKEN_ENV, None)
        seen = []

        def transport(url, headers, body, timeout):
            seen.append(dict(headers))
            return 200, OK_BODY, {}

        OpenJevClient(base_url="http://127.0.0.1:3000", transport=transport).system_one(state="x", questions=Q)
        self.assertNotIn("Authorization", seen[0])

    def test_standalone_fallback_reads_process_env_when_secret_scope_absent(self):
        p = patch.dict(sys.modules, {"agent.secret_scope": None})
        p.start()
        self.addCleanup(p.stop)
        os.environ[TOKEN_ENV] = "standalone-token"
        self.addCleanup(os.environ.pop, TOKEN_ENV, None)
        seen = []

        def transport(url, headers, body, timeout):
            seen.append(headers.get("Authorization"))
            return 200, OK_BODY, {}

        client = OpenJevClient(base_url="http://127.0.0.1:3000", transport=transport)
        client.system_one(state="x", questions=Q)
        self.assertEqual(seen, ["Bearer standalone-token"])


class _SpyBreaker(OpenJevCircuitBreaker):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.successes = 0

    def record_success(self, ticket=None):
        self.successes += 1
        return super().record_success(ticket)


class FailureRoutingTests(_Base):
    def _client(self, transport, breaker):
        return OpenJevClient(base_url="http://127.0.0.1:3000", token="t", transport=transport, circuit_breaker=breaker)

    def test_non_2xx_tuples_route_to_failure_before_record_success(self):
        for status in (401, 403, 500, 502, 503):
            with self.subTest(status=status):
                breaker = _SpyBreaker()
                client = self._client(lambda u, h, b, t, s=status: (s, b'{"error":"x"}', {}), breaker)
                with self.assertRaises(OpenJevError) as ctx:
                    client.system_one(state="x", questions=Q)
                self.assertIn(f"HTTP {status}", str(ctx.exception))
                self.assertEqual(breaker.successes, 0)
                expected = "AUTH_QUARANTINED" if status in (401, 403) else "CLOSED"
                self.assertEqual(breaker.state, expected)

    def test_raised_http_error_401_quarantines(self):
        def transport(url, headers, body, timeout):
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, BytesIO(b"nope"))

        breaker = _SpyBreaker()
        client = self._client(transport, breaker)
        with self.assertRaises(OpenJevError):
            client.system_one(state="x", questions=Q)
        self.assertEqual(breaker.state, "AUTH_QUARANTINED")
        self.assertEqual(breaker.successes, 0)

    def test_quarantine_fails_fast_with_zero_sockets(self):
        calls = []

        def transport(url, headers, body, timeout):
            calls.append(1)
            return 401, b"{}", {}

        client = self._client(transport, OpenJevCircuitBreaker())
        with self.assertRaises(OpenJevError):
            client.system_one(state="x", questions=Q)
        for _ in range(5):
            with self.assertRaises(OpenJevAuthQuarantinedError) as ctx:
                client.system_one(state="x", questions=Q)
            self.assertIsInstance(ctx.exception, OpenJevCircuitOpenError)
        self.assertEqual(len(calls), 1)
        self.assertEqual(client.circuit_state, "AUTH_QUARANTINED")


class BreakerStateMachineTests(unittest.TestCase):
    def test_auth_quarantine_600s_is_independent_of_timeout_open_60s(self):
        clock = _Clock()
        b = OpenJevCircuitBreaker(clock=clock)
        timeout = OpenJevError("OpenJev helper connection failed: timed out")
        # 2 timeouts are below threshold, then the first 401 quarantines immediately.
        for _ in range(2):
            b.record_failure(timeout, b.before_request("fp"))
        self.assertEqual(b.state, "CLOSED")
        b.record_failure(_status_error(401), b.before_request("fp"))
        self.assertEqual(b.state, "AUTH_QUARANTINED")
        clock.now += 61.0
        self.assertEqual(b.state, "AUTH_QUARANTINED")
        with self.assertRaises(OpenJevAuthQuarantinedError):
            b.before_request("fp")
        clock.now += 538.0  # t+599
        with self.assertRaises(OpenJevAuthQuarantinedError):
            b.before_request("fp")
        clock.now += 2.0  # t+601 -> trial admitted
        self.assertEqual(b.state, "HALF_OPEN")
        ticket = b.before_request("fp")
        b.record_success(ticket)
        self.assertEqual(b.state, "CLOSED")

        t = _Clock()
        o = OpenJevCircuitBreaker(clock=t)
        for _ in range(3):
            o.record_failure(timeout, o.before_request("fp"))
        self.assertEqual(o.state, "OPEN")
        with self.assertRaises(OpenJevCircuitOpenError) as ctx:
            o.before_request("fp")
        self.assertNotIsInstance(ctx.exception, OpenJevAuthQuarantinedError)
        t.now += 59.0
        self.assertEqual(o.state, "OPEN")
        t.now += 2.0
        self.assertEqual(o.state, "HALF_OPEN")

    def test_auth_trial_401_starts_new_window_and_timeouts_do_not_clear_quarantine(self):
        clock = _Clock()
        b = OpenJevCircuitBreaker(clock=clock)
        b.record_failure(_status_error(403), b.before_request("fp"))
        self.assertEqual(b.state, "AUTH_QUARANTINED")
        b.record_failure(OpenJevError("timed out"))  # late in-flight timeout is irrelevant
        self.assertEqual(b.state, "AUTH_QUARANTINED")
        clock.now += 601.0
        trial = b.before_request("fp")
        self.assertTrue(b.record_failure(_status_error(401), trial))  # new window
        self.assertEqual(b.state, "AUTH_QUARANTINED")

    def test_stale_success_from_old_generation_cannot_clear_new_quarantine(self):
        b = OpenJevCircuitBreaker()
        old = b.before_request("fp-A")     # in flight with credential A
        new = b.before_request("fp-B")     # credential rotated to B mid-flight
        self.assertTrue(b.record_failure(_status_error(401), new))
        self.assertEqual(b.state, "AUTH_QUARANTINED")
        self.assertFalse(b.record_success(old))   # late 200 from generation A
        self.assertEqual(b.state, "AUTH_QUARANTINED")
        self.assertFalse(b.record_failure(_status_error(401), old))  # no duplicate window
        with self.assertRaises(OpenJevAuthQuarantinedError):
            b.before_request("fp-B")

    def test_rotated_credential_gets_fresh_state_on_shared_single_breaker(self):
        b = OpenJevCircuitBreaker()
        b.record_failure(_status_error(401), b.before_request("fp-A"))
        self.assertEqual(b.state, "AUTH_QUARANTINED")
        ticket = b.before_request("fp-C")  # new credential generation admitted immediately
        b.record_success(ticket)
        self.assertEqual(b.state, "CLOSED")

    def test_concurrent_auth_failures_open_exactly_one_window(self):
        b = OpenJevCircuitBreaker()
        tickets = [b.before_request("fp") for _ in range(16)]
        results: list[bool] = []
        lock = threading.Lock()
        barrier = threading.Barrier(16)

        def worker(t):
            barrier.wait()
            r = b.record_failure(_status_error(401), t)
            with lock:
                results.append(r)

        threads = [threading.Thread(target=worker, args=(t,)) for t in tickets]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(results.count(True), 1)
        self.assertEqual(b.state, "AUTH_QUARANTINED")


def _status_error(status: int) -> OpenJevError:
    from hermes_nerve.reflex.openjev import OpenJevHTTPStatusError
    return OpenJevHTTPStatusError(status)


class SharedBreakerAcrossEnginesTests(_Base):
    def test_quarantine_survives_fresh_decision_engine_instances(self):
        srv = self._server(good_tokens={"good"})
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        reflex_config.configure(backend="openjev", openjev_base_url=base, openjev_token="bad-explicit")
        with self.assertRaises(OpenJevError) as first:
            _decide()
        self.assertNotIsInstance(first.exception, OpenJevCircuitOpenError)
        for _ in range(3):
            with self.assertRaises(OpenJevAuthQuarantinedError):
                _decide()
        self.assertEqual(srv.hits, 1)

    def test_credential_rotation_in_scope_recovers_with_fresh_breaker(self):
        scope_mod = _fake_secret_scope(multiplex=True, scope={TOKEN_ENV: "bad"})
        _install_scope(self, scope_mod)
        srv = self._server(good_tokens={"good"})
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        reflex_config.configure(backend="openjev", openjev_base_url=base)
        with self.assertRaises(OpenJevError):
            _decide()
        with self.assertRaises(OpenJevAuthQuarantinedError):
            _decide()
        self.assertEqual(srv.hits, 1)
        scope_mod._holder["scope"] = {TOKEN_ENV: "good"}  # operator rotates the profile credential
        result = _decide()
        self.assertEqual(result.provider, "OpenJev")
        self.assertEqual(srv.hits, 2)
        self.assertEqual(srv.auth_headers, ["Bearer bad", "Bearer good"])

    def test_local_guard_v3_continues_unaffected_while_openjev_auth_quarantined(self):
        from hermes_nerve import nervous

        srv = self._server(good_tokens={"valid-token"})
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        reflex_config.configure(backend="openjev", openjev_base_url=base, openjev_token="stale-token")
        with nervous.NervousSystem() as ns:
            ns.configure(enabled=True, admission_enabled=True, mode="correct_next")
            tid = ns.start_turn(
                user_message="Edit app.py to fix bug and run regression tests.",
                session_id="sess-quarantined-1",
                turn_id="turn-quarantined-1",
            )
            ns.drain(timeout=2.0)
            # First turn's admission hit OpenJev once (401 -> AUTH_QUARANTINED); subsequent turns hit 0 sockets.
            self.assertEqual(srv.hits, 1)
            verdict = ns.completion_gate(
                turn_id=tid,
                session_id="sess-quarantined-1",
                changed_paths=[],
            )
            self.assertIsInstance(verdict, dict)
            self.assertEqual(verdict.get("action"), "continue")

            tid2 = ns.start_turn(
                user_message="Edit app.py to fix bug and run regression tests.",
                session_id="sess-quarantined-2",
                turn_id="turn-quarantined-2",
            )
            ns.drain(timeout=2.0)
            self.assertEqual(srv.hits, 1)
            verdict2 = ns.completion_gate(
                turn_id=tid2,
                session_id="sess-quarantined-2",
                changed_paths=[],
            )
            self.assertIsInstance(verdict2, dict)
            self.assertEqual(verdict2.get("action"), "continue")


class ConfigSecretHygieneTests(_Base):
    def test_profile_json_tokens_are_never_read_into_reflex_config(self):
        from hermes_nerve.profiles import save_profile
        srv = self._server(good_tokens={"PROFILE-JSON-SECRET"})
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        save_profile({"version": 1, "nerve_profile": "fat_cat", "nerve_modules": {}, "advanced": {
            "reflex_backend": "openjev", "reflex_openjev_base_url": base,
            "reflex_openjev_token": "PROFILE-JSON-SECRET", "reflex_laya_token": "PROFILE-JSON-SECRET"}})
        self.assertFalse(reflex_config.settings()["openjev_token_configured"])
        self.assertFalse(reflex_config.settings()["laya_token_configured"])
        provider = reflex_config.get_provider()
        self.assertIsInstance(provider, OpenJevClient)
        with self.assertRaises(OpenJevError):
            provider.system_one(state="x", questions={"decision": {
                "type": "choice", "instructions": "c", "criteria": {"WATCH": "w", "REPLAN": "r"}}})
        self.assertEqual(srv.auth_headers, [""])

    def test_explicit_tokens_are_keyed_per_hermes_home(self):
        reflex_config.configure(backend="openjev", openjev_token="home-A-token")
        self.assertTrue(reflex_config.settings()["openjev_token_configured"])
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        with patch.dict(os.environ, {"HERMES_HOME": other.name}):
            cfg = reflex_config.settings()
            self.assertFalse(cfg["openjev_token_configured"])
            self.assertEqual(cfg["backend"], "openjev")  # non-secret settings still apply
        self.assertTrue(reflex_config.settings()["openjev_token_configured"])


class TelemetrySanitizationTests(_Base):
    def test_single_sanitized_quarantine_event_per_window(self):
        srv = self._server(good_tokens=set(), body_secret="BODY-SECRET-XYZ")
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        events: list[dict] = []
        client = OpenJevClient(base_url=base, token="TOKEN-SECRET-123", event_sink=events.append,
                               circuit_breaker=OpenJevCircuitBreaker())
        messages: list[str] = []
        with self.assertLogs("hermes_nerve.reflex.openjev", level=logging.WARNING) as logs:
            for _ in range(4):
                try:
                    client.system_one(state="x", questions={"decision": {
                        "type": "choice", "instructions": "c", "criteria": {"WATCH": "w", "REPLAN": "r"}}})
                except OpenJevError as exc:
                    messages.append(str(exc) + repr(exc))
        self.assertEqual(srv.hits, 1)
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event["event"], "reflex_auth_quarantined")
        self.assertEqual(event["http_status"], 401)
        self.assertEqual(event["cooldown_seconds"], 600.0)
        blob = json.dumps(event) + "\n".join(logs.output) + "\n".join(messages)
        for forbidden in ("TOKEN-SECRET-123", "Bearer", "Authorization", "BODY-SECRET-XYZ", "invalid token"):
            self.assertNotIn(forbidden, blob)
        self.assertIsNone(re.search(r"[0-9a-f]{16,}", json.dumps(event)))
        self.assertEqual(sum("reflex_auth_quarantined" in line for line in logs.output), 1)

    def test_event_endpoint_strips_userinfo_path_and_query(self):
        events: list[dict] = []
        client = OpenJevClient(base_url="https://user:URL-PASSWORD@openjev.example.com/base?k=QUERY-SECRET",
                               token="t", event_sink=events.append, circuit_breaker=OpenJevCircuitBreaker(),
                               transport=lambda u, h, b, t: (403, b"{}", {}))
        with self.assertRaises(OpenJevError) as ctx:
            client.system_one(state="x", questions=Q)
        blob = json.dumps(events) + str(ctx.exception)
        for forbidden in ("URL-PASSWORD", "QUERY-SECRET", "user:"):
            self.assertNotIn(forbidden, blob)
        self.assertEqual(events[0]["endpoint"], "https://openjev.example.com:443")


class NerveInv1AnchorTests(unittest.TestCase):
    def test_openjev_endpoint_anchors_intact(self):
        text = (ROOT / "hermes_nerve" / "reflex" / "openjev.py").read_text(encoding="utf-8")
        for anchor in ('ipaddress.IPv4Network("10.0.0.0/8")', 'ipaddress.IPv4Network("172.16.0.0/12")',
                       'ipaddress.IPv4Network("192.168.0.0/16")', "if not _endpoint_allowed(self.base_url):",
                       "loopback HTTP, private LAN, or HTTPS"):
            self.assertIn(anchor, text)
        self.assertNotIn("base_url.startswith(", text)
        self.assertNotIn(r"http://(172|10|192\.168)", text)


if __name__ == "__main__":
    unittest.main()
