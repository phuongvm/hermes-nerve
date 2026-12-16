"""Dependency-free HTTP client for a self-hosted OpenJev /v1/systemone helper.

Credential and breaker model (``nerve-reflex-resilience``):

* Credentials are resolved lazily, once per request, inside the active Hermes profile secret
  scope (``agent.secret_scope.get_secret``). Under multiplex isolation that resolver fails closed
  and never falls back to the launch profile's ``os.environ``; outside Hermes (standalone tests,
  scripts) the process environment is used.
* Each request carries one consistent :class:`_CredentialSnapshot` used both for the
  ``Authorization`` header and for a non-reversible ``scope_fingerprint`` that keys the circuit
  breaker. The fingerprint is an HMAC under a per-process random key; it is never logged.
* :class:`OpenJevCircuitBreaker` states: ``CLOSED`` -> ``OPEN`` (3 consecutive timeouts, 60s) ->
  ``HALF_OPEN`` trial; and, independently, ``AUTH_QUARANTINED`` on the first HTTP 401/403 (600s).
  Both raised HTTP errors and returned non-2xx ``(status, body)`` tuples are classified *before*
  any success is recorded.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://127.0.0.1:3000"
DEFAULT_PATH = "/v1/systemone"
DEFAULT_VERSION_PATH = "/v1/version"
DEFAULT_MODEL = "openjev"
DEFAULT_TIMEOUT = 10.0
TOKEN_SECRET_NAME = "HERMES_REFLEX_OPENJEV_TOKEN"
AUTH_QUARANTINE_EVENT = "reflex_auth_quarantined"


class OpenJevError(RuntimeError):
    pass


class OpenJevCircuitOpenError(OpenJevError):
    """Raised when the OpenJev circuit breaker is OPEN due to repeated timeouts."""
    pass


class OpenJevAuthQuarantinedError(OpenJevCircuitOpenError):
    """Raised (with zero network I/O) while the credential generation is AUTH_QUARANTINED.

    Subclasses :class:`OpenJevCircuitOpenError` so existing fail-open handlers keep working.
    """


class OpenJevHTTPStatusError(OpenJevError):
    """A non-2xx HTTP response. Carries only the status code, never the response body."""

    def __init__(self, status: int, what: str = "OpenJev helper") -> None:
        self.status = int(status)
        super().__init__(f"{what} returned HTTP {self.status}")


class OpenJevCredentialScopeError(OpenJevError):
    """The credential could not be read inside an active profile secret scope (host scoping bug)."""


DEFAULT_CIRCUIT_FAILURE_THRESHOLD = 3
DEFAULT_CIRCUIT_COOLDOWN_SECONDS = 60.0
DEFAULT_AUTH_QUARANTINE_SECONDS = 600.0
_AUTH_STATUSES = frozenset({401, 403})


@dataclass(frozen=True)
class BreakerTicket:
    """Admission ticket for one in-flight request: the breaker epoch and credential generation."""

    epoch: int
    fingerprint: str = field(repr=False)


def _http_status(exc: BaseException | None) -> int | None:
    seen = 0
    while exc is not None and seen < 8:
        if isinstance(exc, OpenJevHTTPStatusError):
            return exc.status
        if isinstance(exc, urllib.error.HTTPError):
            try:
                return int(exc.code)
            except (TypeError, ValueError):
                return None
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return None


def _is_timeout(exc: BaseException) -> bool:
    seen, cur = 0, exc
    while cur is not None and seen < 8:
        if isinstance(cur, TimeoutError):
            return True
        cur = cur.__cause__ or cur.__context__
        seen += 1
    msg = str(exc).lower()
    return "timeout" in msg or "timed out" in msg


class OpenJevCircuitBreaker:
    """Thread-safe OpenJev breaker with a separate AUTH_QUARANTINED state and generation fencing.

    ``before_request(fingerprint)`` admits a request (or raises) and returns a :class:`BreakerTicket`;
    pass that ticket back to ``record_success`` / ``record_failure``. A ticket whose epoch predates
    the current quarantine (or a credential rotation) is stale: it can neither clear nor re-open a
    quarantine window. ``record_failure`` returns ``True`` exactly once per new quarantine window.
    """

    def __init__(
        self,
        failure_threshold: int = DEFAULT_CIRCUIT_FAILURE_THRESHOLD,
        cooldown_seconds: float = DEFAULT_CIRCUIT_COOLDOWN_SECONDS,
        auth_cooldown_seconds: float = DEFAULT_AUTH_QUARANTINE_SECONDS,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(0.05, float(cooldown_seconds))
        self.auth_cooldown_seconds = max(0.05, float(auth_cooldown_seconds))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._state: str = "CLOSED"
        self._consecutive_timeouts: int = 0
        self._opened_at: float = 0.0
        self._trial_in_flight: bool = False
        self._epoch: int = 0
        self._quarantined_at: float = 0.0
        # None = generation unknown (failure recorded without a ticket): quarantine every fingerprint.
        self._quarantine_fingerprint: str | None = None
        self._quarantine_status: int = 0

    @property
    def state(self) -> str:
        with self._lock:
            now = self._clock()
            if self._state == "OPEN" and now - self._opened_at >= self.cooldown_seconds:
                return "HALF_OPEN"
            if self._state == "AUTH_QUARANTINED" and now - self._quarantined_at >= self.auth_cooldown_seconds:
                return "HALF_OPEN"
            return self._state

    def before_request(self, fingerprint: str = "") -> BreakerTicket:
        fingerprint = str(fingerprint or "")
        with self._lock:
            now = self._clock()
            if self._state == "AUTH_QUARANTINED":
                if self._quarantine_fingerprint is not None and fingerprint != self._quarantine_fingerprint:
                    # Rotated credential: a new generation starts with fresh state immediately.
                    self._enter_closed()
                    self._epoch += 1
                else:
                    elapsed = now - self._quarantined_at
                    if elapsed < self.auth_cooldown_seconds:
                        raise OpenJevAuthQuarantinedError(
                            f"OpenJev credential is AUTH_QUARANTINED after HTTP {self._quarantine_status}; "
                            f"{max(0.0, self.auth_cooldown_seconds - elapsed):.1f}s cooldown remaining"
                        )
                    self._state = "HALF_OPEN"
                    self._trial_in_flight = True
                    return BreakerTicket(self._epoch, fingerprint)
            if self._state == "OPEN":
                elapsed = now - self._opened_at
                if elapsed >= self.cooldown_seconds:
                    self._state = "HALF_OPEN"
                    self._trial_in_flight = True
                    return BreakerTicket(self._epoch, fingerprint)
                raise OpenJevCircuitOpenError(
                    f"OpenJev circuit breaker is OPEN ({self._consecutive_timeouts} consecutive timeouts; "
                    f"{max(0.0, self.cooldown_seconds - elapsed):.1f}s cooldown remaining)"
                )
            if self._state == "HALF_OPEN":
                if self._trial_in_flight:
                    raise OpenJevCircuitOpenError("OpenJev circuit breaker is HALF_OPEN (trial request in flight)")
                self._trial_in_flight = True
            return BreakerTicket(self._epoch, fingerprint)

    def _stale(self, ticket: BreakerTicket | None) -> bool:
        return ticket is not None and ticket.epoch != self._epoch

    def _enter_closed(self) -> None:
        self._state = "CLOSED"
        self._consecutive_timeouts = 0
        self._trial_in_flight = False

    def record_success(self, ticket: BreakerTicket | None = None) -> bool:
        """Record a 2xx response. Returns ``False`` (and changes nothing) for a stale ticket."""
        with self._lock:
            if self._stale(ticket):
                return False
            self._enter_closed()
            return True

    def record_failure(self, exc: Exception, ticket: BreakerTicket | None = None) -> bool:
        """Classify a failure. Returns ``True`` only when it opens a new AUTH_QUARANTINED window."""
        status = _http_status(exc)
        is_timeout = status is None and _is_timeout(exc)
        with self._lock:
            if self._stale(ticket):
                return False
            if status in _AUTH_STATUSES:
                now = self._clock()
                if self._state == "AUTH_QUARANTINED" and now - self._quarantined_at < self.auth_cooldown_seconds:
                    return False
                self._state = "AUTH_QUARANTINED"
                self._quarantined_at = now
                self._quarantine_status = int(status)
                self._quarantine_fingerprint = ticket.fingerprint if ticket is not None else None
                self._trial_in_flight = False
                self._epoch += 1
                return True
            if self._state == "AUTH_QUARANTINED":
                return False  # independent of timeout/transport noise from in-flight requests
            self._trial_in_flight = False
            if is_timeout:
                self._consecutive_timeouts += 1
                if self._consecutive_timeouts >= self.failure_threshold or self._state == "HALF_OPEN":
                    self._state = "OPEN"
                    self._opened_at = self._clock()
            elif status is not None:
                # A non-auth HTTP error proves a responsive server: reset the timeout streak.
                self._consecutive_timeouts = 0
                if self._state == "HALF_OPEN":
                    self._state = "CLOSED"
            elif self._state == "HALF_OPEN":
                # Non-timeout error from responding server still proves connectivity
                self._state = "CLOSED"
                self._consecutive_timeouts = 0
            return False

    def reset(self) -> None:
        with self._lock:
            self._enter_closed()
            self._opened_at = 0.0
            self._quarantined_at = 0.0
            self._quarantine_fingerprint = None
            self._quarantine_status = 0
            self._epoch += 1


# Backwards-compatible private name (tests and callers constructed ``_CircuitBreaker`` directly).
_CircuitBreaker = OpenJevCircuitBreaker



# RFC 1918 private-use IPv4 blocks; plaintext HTTP is admitted only for these and loopback.
RFC1918_NETWORKS = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)


def _endpoint_allowed(base_url: str) -> bool:
    """Return True for HTTPS, or plaintext HTTP to loopback / an RFC 1918 IPv4 address.

    The host is parsed (not prefix-matched), so ``http://172.32.0.1`` or
    ``http://10.evil.example`` cannot pass as a private-LAN endpoint.
    """
    try:
        parts = urllib.parse.urlsplit(base_url)
        parts.port  # noqa: B018 - raises ValueError on a malformed port
    except ValueError:
        return False
    scheme = parts.scheme.lower()
    host = parts.hostname or ""
    if scheme == "https":
        return bool(host)
    if scheme != "http" or not host or parts.username is not None or parts.password is not None:
        return False
    if host == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if addr.version == 6:
        return addr == ipaddress.IPv6Address("::1")
    return addr.is_loopback or any(addr in net for net in RFC1918_NETWORKS)


def _endpoint_origin(base_url: str) -> str:
    """``scheme://host:port`` with userinfo, path, query and fragment removed (safe for telemetry)."""
    try:
        parts = urllib.parse.urlsplit(base_url)
        scheme = parts.scheme.lower()
        host = (parts.hostname or "").lower()
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError:
        return ""
    if ":" in host:
        host = f"[{host}]"
    return f"{scheme}://{host}:{port}"


def normalize_base_url(base_url: str) -> str:
    """Breaker-registry key component: origin plus normalized path, never userinfo or query."""
    origin = _endpoint_origin(base_url)
    try:
        path = urllib.parse.urlsplit(base_url).path.rstrip("/")
    except ValueError:
        path = ""
    return origin + path


def hermes_home_key() -> str:
    """Stable key for the active Hermes home/profile (host resolver first, standalone fallback)."""
    try:
        from hermes_constants import hermes_home_key as _host_home_key  # type: ignore

        value = str(_host_home_key() or "")
        if value:
            return value
    except Exception:
        pass
    from ..paths import hermes_home

    home = hermes_home()
    try:
        return str(home.expanduser().resolve(strict=False))
    except (OSError, RuntimeError):
        return str(home)


# Per-process random HMAC key: fingerprints are non-reversible and useless outside this process.
_FINGERPRINT_KEY = secrets.token_bytes(32)


def scope_fingerprint(home_key: str, token: str) -> str:
    """Non-reversible identifier of one credential generation within one profile scope. Never log it."""
    message = b"\x00".join((
        b"hermes-nerve/openjev-scope/v1",
        str(home_key).encode("utf-8", "replace"),
        b"1" if token else b"0",
        str(token).encode("utf-8", "replace"),
    ))
    return hmac.new(_FINGERPRINT_KEY, message, hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class _CredentialSnapshot:
    token: str = field(repr=False)
    fingerprint: str = field(repr=False)


def resolve_scoped_secret(name: str) -> str:
    """Read a credential in the active profile secret scope (fail closed under multiplex).

    Delegates to the shared Nerve resolver (``agent.secret_scope.get_secret`` when importable, the
    process environment only when running outside Hermes). Scope failures are re-raised as
    :class:`OpenJevCredentialScopeError` so they stay distinguishable from a missing key and are
    still caught by reflex fail-open handlers.
    """
    from ..client import _resolve_secret

    try:
        return _resolve_secret(name)
    except Exception as exc:
        raise OpenJevCredentialScopeError(
            f"OpenJev credential {name} is unavailable outside an active profile secret scope"
        ) from exc


def _default_event_sink(event: dict[str, Any]) -> None:
    logger.warning("%s %s", AUTH_QUARANTINE_EVENT, json.dumps(event, sort_keys=True))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse 3xx: a validated endpoint must not bounce the bearer token to another origin."""

    def redirect_request(self, *args, **kwargs):
        return None


# Shared by every reflex backend: no redirects and no environment proxies (HTTP(S)_PROXY).
_OPENER = urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class OpenJevResponse:
    model: str
    answers: dict[str, dict[str, Any]]
    usage: dict[str, Any]
    latency_ms: float
    request_id: str = ""
    provider: str = "OpenJev"
    transport: str = "openjev-local-http"
    live_provider_call: bool = False


BreakerRegistry = Callable[[str, str], OpenJevCircuitBreaker]


class OpenJevClient:
    """Talk to the OpenJev helper without importing vLLM/torch into Hermes.

    OpenJev's request ``model`` field is only a label; the helper's response
    ``model`` is a detailed served-model identity string.  We therefore pin the
    measured server through ``expected_identity`` (optional substring) rather
    than requiring response.model == request.model.

    ``token`` is explicit configuration; when ``None`` the bearer token is resolved lazily per
    request from the active profile secret scope. ``circuit_breaker`` pins one breaker for this
    client; ``breaker_registry(normalized_base_url, scope_fingerprint)`` instead selects a shared
    breaker per credential generation (injected by ``reflex.config``).
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        token: str | None = None,
        expected_identity: str | None = None,
        transport: Callable | None = None,
        circuit_breaker: OpenJevCircuitBreaker | None = None,
        breaker_registry: BreakerRegistry | None = None,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.base_url = str(base_url or os.getenv("HERMES_REFLEX_OPENJEV_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        if not _endpoint_allowed(self.base_url):
            raise OpenJevError(
                "OpenJev helper must use loopback HTTP, private LAN, or HTTPS. For a remote GPU, SSH-forward the helper port "
                "or terminate TLS before configuring a non-loopback endpoint."
            )
        self.model = str(model or os.getenv("HERMES_REFLEX_OPENJEV_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
        raw_timeout = timeout if timeout is not None else os.getenv("HERMES_REFLEX_OPENJEV_TIMEOUT", str(DEFAULT_TIMEOUT))
        try:
            parsed_timeout = float(raw_timeout)
        except (TypeError, ValueError):
            parsed_timeout = DEFAULT_TIMEOUT
        self.timeout = min(120.0, max(0.25, parsed_timeout))
        # Explicit configuration only; the scoped secret is never read at construction time.
        self._explicit_token: str | None = str(token).strip() if token is not None else None
        self.expected_identity = str(
            expected_identity if expected_identity is not None else os.getenv("HERMES_REFLEX_OPENJEV_EXPECTED_IDENTITY") or ""
        ).strip()
        self._transport = transport or self._urllib_transport
        self._breaker_registry = breaker_registry if circuit_breaker is None else None
        if circuit_breaker is not None:
            self.circuit_breaker: OpenJevCircuitBreaker | None = circuit_breaker
        else:
            self.circuit_breaker = None if breaker_registry is not None else OpenJevCircuitBreaker()
        self._event_sink = event_sink
        self._normalized_base_url = normalize_base_url(self.base_url)

    def __repr__(self) -> str:
        return f"OpenJevClient(base_url={_endpoint_origin(self.base_url)!r}, model={self.model!r})"

    # -- credentials & breaker selection -------------------------------------------------------
    def _credential_snapshot(self) -> _CredentialSnapshot:
        token = self._explicit_token if self._explicit_token is not None else resolve_scoped_secret(TOKEN_SECRET_NAME)
        return _CredentialSnapshot(token=token, fingerprint=scope_fingerprint(hermes_home_key(), token))

    def _breaker_for(self, snapshot: _CredentialSnapshot) -> OpenJevCircuitBreaker:
        if self.circuit_breaker is not None:
            return self.circuit_breaker
        assert self._breaker_registry is not None
        return self._breaker_registry(self._normalized_base_url, snapshot.fingerprint)

    @property
    def circuit_state(self) -> str:
        if self.circuit_breaker is not None:
            return self.circuit_breaker.state
        try:
            return self._breaker_for(self._credential_snapshot()).state
        except OpenJevCredentialScopeError:
            return "UNAVAILABLE"

    def reset_circuit(self) -> None:
        if self.circuit_breaker is not None:
            self.circuit_breaker.reset()
            return
        self._breaker_for(self._credential_snapshot()).reset()

    def _record_failure(self, breaker: OpenJevCircuitBreaker, exc: Exception, ticket: BreakerTicket) -> None:
        if not breaker.record_failure(exc, ticket):
            return
        event = {
            "event": AUTH_QUARANTINE_EVENT,
            "provider": "OpenJev",
            "http_status": _http_status(exc),
            "cooldown_seconds": float(breaker.auth_cooldown_seconds),
            "endpoint": _endpoint_origin(self.base_url),
        }
        _default_event_sink(event)  # sanitized diagnostic log line, always
        if self._event_sink is None:
            return
        try:
            self._event_sink(event)
        except Exception:  # telemetry must never affect the reflex path
            logger.debug("reflex_auth_quarantined sink failed", exc_info=False)

    # -- transport ---------------------------------------------------------------------------------
    @staticmethod
    def _urllib_transport(url: str, headers: dict[str, str], body: bytes, timeout: float):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with _OPENER.open(request, timeout=timeout) as response:
                return int(response.status), response.read(), {str(k).lower(): str(v) for k, v in response.headers.items()}
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()  # response bodies are never surfaced (they may echo credentials)
            raise OpenJevHTTPStatusError(code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OpenJevError(f"OpenJev helper connection failed: {exc}") from exc

    @staticmethod
    def _headers(snapshot: _CredentialSnapshot) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json", "User-Agent": "hermes-jev-reflex/dev17"}
        if snapshot.token:
            headers["Authorization"] = f"Bearer {snapshot.token}"
        return headers

    def version(self) -> dict[str, Any]:
        snapshot = self._credential_snapshot()
        breaker = self._breaker_for(snapshot)
        ticket = breaker.before_request(snapshot.fingerprint)
        request = urllib.request.Request(self.base_url + DEFAULT_VERSION_PATH, headers=self._headers(snapshot), method="GET")
        try:
            with _OPENER.open(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()
            err = OpenJevHTTPStatusError(code, "OpenJev version endpoint")
            self._record_failure(breaker, err, ticket)
            raise err from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            err = OpenJevError(f"OpenJev version endpoint failed: {exc}")
            self._record_failure(breaker, err, ticket)
            raise err from exc
        breaker.record_success(ticket)
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            raise OpenJevError("OpenJev version endpoint returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise OpenJevError("OpenJev version endpoint returned a non-object response")
        text = json.dumps(data, sort_keys=True, default=str)
        if self.expected_identity and self.expected_identity not in text:
            raise OpenJevError(
                f"OpenJev served identity mismatch: expected substring {self.expected_identity!r} was not present"
            )
        return data

    def system_one(self, *, state: Any, questions: dict[str, dict[str, Any]], model: str | None = None) -> OpenJevResponse:
        if not isinstance(questions, dict) or not questions:
            raise OpenJevError("At least one question is required")
        snapshot = self._credential_snapshot()  # one consistent credential generation for this request
        breaker = self._breaker_for(snapshot)
        ticket = breaker.before_request(snapshot.fingerprint)
        requested_model = str(model or self.model)
        payload = {"state": state, "questions": questions, "model": requested_model}
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
        started = time.monotonic()
        try:
            raw_result = self._transport(self.base_url + DEFAULT_PATH, self._headers(snapshot), body, self.timeout)
        except Exception as exc:
            self._record_failure(breaker, exc, ticket)
            if _http_status(exc) is not None and not isinstance(exc, OpenJevHTTPStatusError):
                raise OpenJevHTTPStatusError(_http_status(exc)) from None
            raise
        latency_ms = (time.monotonic() - started) * 1000.0
        # Classify the returned tuple BEFORE any success is recorded (never succeed on 401/403/5xx).
        if not isinstance(raw_result, tuple) or len(raw_result) not in {2, 3}:
            err = OpenJevError("OpenJev transport returned an invalid response tuple")
            self._record_failure(breaker, err, ticket)
            raise err
        status, raw = raw_result[0], raw_result[1]
        try:
            status_code = int(status)
        except (TypeError, ValueError, OverflowError):
            err = OpenJevError("OpenJev transport returned an invalid HTTP status")
            self._record_failure(breaker, err, ticket)
            raise err from None
        if status_code < 200 or status_code >= 300:
            err = OpenJevHTTPStatusError(status_code)
            self._record_failure(breaker, err, ticket)
            raise err
        breaker.record_success(ticket)
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            raise OpenJevError("OpenJev helper returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise OpenJevError("OpenJev helper returned a non-object response")
        answers = data.get("answers")
        if not isinstance(answers, dict):
            raise OpenJevError("OpenJev helper response is missing answers")
        response_model = str(data.get("model") or requested_model)
        if self.expected_identity and self.expected_identity not in response_model:
            raise OpenJevError(
                f"OpenJev response identity mismatch: expected substring {self.expected_identity!r}, got {response_model!r}"
            )
        usage = dict(data.get("usage")) if isinstance(data.get("usage"), dict) else {}
        return OpenJevResponse(
            model=response_model,
            answers=answers,
            usage=usage,
            latency_ms=latency_ms,
            request_id=str(data.get("id") or data.get("request_id") or ""),
            provider="OpenJev",
            transport="openjev-local-http",
            live_provider_call=False,
        )
