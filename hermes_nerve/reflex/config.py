"""Global Reflex backend configuration used by DecisionEngine default construction."""
from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path
from typing import Any

from ..client import JevClient
from ..paths import report_home
from .laya import DEFAULT_BASE_URL as LAYA_BASE_URL, DEFAULT_MODEL as LAYA_MODEL, LayaClient
from .openjev import (
    DEFAULT_BASE_URL as OPENJEV_BASE_URL,
    DEFAULT_MODEL as OPENJEV_MODEL,
    OpenJevCircuitBreaker,
    OpenJevClient,
    OpenJevCredentialScopeError,
    hermes_home_key,
    resolve_scoped_secret,
)
from .shadow import ShadowProvider
from .systemone import (
    DEFAULT_BASE_URL as SYSTEMONE_BASE_URL,
    DEFAULT_MODEL as SYSTEMONE_MODEL,
    DEFAULT_PATH as SYSTEMONE_PATH,
    D1_DEFAULT_MODEL,
    D1Client,
    SystemOneHTTPClient,
)
from . import telemetry

logger = logging.getLogger(__name__)

_LOCK = threading.RLock()
_TOKEN_KEYS = ("laya_token", "openjev_token", "systemone_token", "d1_token")
_TOKEN_SECRET_NAMES = {
    "laya_token": "HERMES_REFLEX_LAYA_TOKEN",
    "openjev_token": "HERMES_REFLEX_OPENJEV_TOKEN",
    "systemone_token": "HERMES_REFLEX_SYSTEMONE_TOKEN",
    "d1_token": "HERMES_REFLEX_D1_TOKEN",
}
# Non-secret settings from the latest configure(); credentials are never stored here.
_BASE_SETTINGS: dict[str, Any] = {
    "backend": "jev",
    "laya_base_url": LAYA_BASE_URL,
    "laya_model": LAYA_MODEL,
    "laya_timeout_seconds": 5.0,
    "openjev_base_url": OPENJEV_BASE_URL,
    "openjev_model": OPENJEV_MODEL,
    "openjev_timeout_seconds": 10.0,
    "openjev_expected_identity": "",
    "systemone_base_url": SYSTEMONE_BASE_URL,
    "systemone_path": SYSTEMONE_PATH,
    "systemone_model": SYSTEMONE_MODEL,
    "systemone_timeout_seconds": 5.0,
    "systemone_provider": "SystemOne",
    "systemone_expected_identity": "",
    "d1_base_url": SYSTEMONE_BASE_URL,
    "d1_path": SYSTEMONE_PATH,
    "d1_model": D1_DEFAULT_MODEL,
    "d1_timeout_seconds": 5.0,
    "d1_expected_identity": "",
    "shadow_backend": "laya",
    "shadow_async": True,
    "shadow_log": "",
}
# Per hermes_home_key(): {"settings": base + that home's profile.json overlay, "sidecar_sig": ...}.
_DERIVED_BY_HOME: dict[str, dict[str, Any]] = {}
# Per hermes_home_key(): tokens passed explicitly to configure() in that home. Never env/secret values,
# never profile.json values, and never visible from another profile home.
_EXPLICIT_TOKENS_BY_HOME: dict[str, dict[str, str]] = {}

# Shared OpenJev breakers keyed by (normalized_base_url, scope_fingerprint) so AUTH_QUARANTINED
# survives fresh DecisionEngine()/OpenJevClient instances while a rotated credential starts fresh.
_BREAKER_LOCK = threading.Lock()
_CIRCUIT_BREAKERS: dict[tuple[str, str], OpenJevCircuitBreaker] = {}
_MAX_CIRCUIT_BREAKERS = 256

_BACKENDS = {"jev", "laya", "openjev", "systemone", "d1", "shadow"}
_SHADOW_BACKENDS = {"laya", "openjev", "systemone", "d1"}


def _timeout(value: Any, default: float) -> float:
    try:
        return min(120.0, max(0.25, float(value)))
    except (TypeError, ValueError):
        return default


def _current_sidecar_sig() -> tuple[str, str] | None:
    try:
        from ..profiles import profile_path
        path = profile_path()
        raw = path.read_bytes()
        return (str(path), hashlib.sha256(raw).hexdigest())
    except Exception:
        return None


def _home_settings(key: str) -> dict[str, Any]:
    """Non-secret settings for one profile home, hot-reloading that home's profile.json overlay."""
    with _LOCK:
        entry = _DERIVED_BY_HOME.get(key)
        if entry is None:
            entry = _DERIVED_BY_HOME[key] = {"settings": dict(_BASE_SETTINGS), "sidecar_sig": None}
    sig = _current_sidecar_sig()
    if sig is None or sig == entry["sidecar_sig"]:
        with _LOCK:
            return dict(entry["settings"])
    try:
        from ..profiles import load_profile
        doc = load_profile()
    except Exception:
        with _LOCK:
            return dict(entry["settings"])
    with _LOCK:
        entry["sidecar_sig"] = sig
        _apply_sidecar(entry["settings"], doc)
        return dict(entry["settings"])


def _apply_sidecar(target: dict[str, Any], doc: Any) -> None:
    # NERVE-INV-5 / H2: profile.json is a non-secret sidecar; ``reflex_*_token`` keys are ignored.
    if not isinstance(doc, dict):
        return
    adv = doc.get("advanced")
    if not isinstance(adv, dict):
        return
    if "reflex_backend" in adv and str(adv["reflex_backend"] or "").strip().lower() in {"jev", "laya", "openjev", "shadow"}:
        target["backend"] = str(adv["reflex_backend"]).strip().lower()
    for src, dst in (
        ("reflex_laya_base_url", "laya_base_url"),
        ("reflex_laya_model", "laya_model"),
        ("reflex_openjev_base_url", "openjev_base_url"),
        ("reflex_openjev_model", "openjev_model"),
        ("reflex_openjev_expected_identity", "openjev_expected_identity"),
    ):
        if src in adv and adv[src] is not None:
            val = str(adv[src]).strip()
            if dst.endswith("_base_url"):
                val = val.rstrip("/")
            if val or dst.endswith("_identity"):
                target[dst] = val
    for src, dst in (
        ("reflex_laya_timeout_seconds", "laya_timeout_seconds"),
        ("reflex_openjev_timeout_seconds", "openjev_timeout_seconds"),
    ):
        if src in adv and adv[src] is not None:
            try:
                target[dst] = min(120.0, max(0.25, float(adv[src])))
            except (TypeError, ValueError):
                pass


def shared_openjev_breaker(normalized_base_url: str, scope_fingerprint: str) -> OpenJevCircuitBreaker:
    """Thread-safe registry lookup injected into every configured ``OpenJevClient``."""
    key = (str(normalized_base_url), str(scope_fingerprint))
    with _BREAKER_LOCK:
        breaker = _CIRCUIT_BREAKERS.get(key)
        if breaker is None:
            while len(_CIRCUIT_BREAKERS) >= _MAX_CIRCUIT_BREAKERS:
                _CIRCUIT_BREAKERS.pop(next(iter(_CIRCUIT_BREAKERS)))
            breaker = _CIRCUIT_BREAKERS[key] = OpenJevCircuitBreaker()
        return breaker


def _scoped_token(name: str) -> str:
    """Lazily resolve a reflex bearer token in the active profile scope ('' when unavailable).

    Returning ``''`` (never ``None``) stops provider clients from falling back to the launch
    profile's ``os.environ``.
    """
    try:
        return resolve_scoped_secret(name)
    except OpenJevCredentialScopeError:
        logger.warning("reflex credential %s is unavailable outside an active profile secret scope; sending none", name)
        return ""


def configure(
    *,
    backend: Any = "jev",
    laya_base_url: Any = LAYA_BASE_URL,
    laya_model: Any = LAYA_MODEL,
    laya_timeout_seconds: Any = 5.0,
    laya_token: Any = "",
    openjev_base_url: Any = OPENJEV_BASE_URL,
    openjev_model: Any = OPENJEV_MODEL,
    openjev_timeout_seconds: Any = 10.0,
    openjev_token: Any = "",
    openjev_expected_identity: Any = "",
    systemone_base_url: Any = SYSTEMONE_BASE_URL,
    systemone_path: Any = SYSTEMONE_PATH,
    systemone_model: Any = SYSTEMONE_MODEL,
    systemone_timeout_seconds: Any = 5.0,
    systemone_token: Any = "",
    systemone_provider: Any = "SystemOne",
    systemone_expected_identity: Any = "",
    d1_base_url: Any = SYSTEMONE_BASE_URL,
    d1_path: Any = SYSTEMONE_PATH,
    d1_model: Any = D1_DEFAULT_MODEL,
    d1_timeout_seconds: Any = 5.0,
    d1_token: Any = "",
    d1_expected_identity: Any = "",
    shadow_backend: Any = "laya",
    shadow_async: Any = True,
    shadow_log: Any = "",
) -> None:
    global _BASE_SETTINGS
    selected = str(backend or "jev").strip().lower()
    if selected not in _BACKENDS:
        raise ValueError("reflex backend must be one of: jev, laya, openjev, systemone, d1, shadow")
    selected_shadow = str(shadow_backend or "laya").strip().lower()
    if selected_shadow not in _SHADOW_BACKENDS:
        raise ValueError("reflex shadow backend must be one of: laya, openjev, systemone, d1")

    key = hermes_home_key()
    with _LOCK:
        _BASE_SETTINGS = {
            "backend": selected,
            "laya_base_url": str(laya_base_url or LAYA_BASE_URL).rstrip("/"),
            "laya_model": str(laya_model or LAYA_MODEL).strip() or LAYA_MODEL,
            "laya_timeout_seconds": _timeout(laya_timeout_seconds, 5.0),
            "openjev_base_url": str(openjev_base_url or OPENJEV_BASE_URL).rstrip("/"),
            "openjev_model": str(openjev_model or OPENJEV_MODEL).strip() or OPENJEV_MODEL,
            "openjev_timeout_seconds": _timeout(openjev_timeout_seconds, 10.0),
            "openjev_expected_identity": str(openjev_expected_identity or "").strip(),
            "systemone_base_url": str(systemone_base_url or SYSTEMONE_BASE_URL).rstrip("/"),
            "systemone_path": str(systemone_path or SYSTEMONE_PATH).strip() or SYSTEMONE_PATH,
            "systemone_model": str(systemone_model or "").strip(),
            "systemone_timeout_seconds": _timeout(systemone_timeout_seconds, 5.0),
            "systemone_provider": str(systemone_provider or "SystemOne").strip() or "SystemOne",
            "systemone_expected_identity": str(systemone_expected_identity or "").strip(),
            "d1_base_url": str(d1_base_url or SYSTEMONE_BASE_URL).rstrip("/"),
            "d1_path": str(d1_path or SYSTEMONE_PATH).strip() or SYSTEMONE_PATH,
            "d1_model": str(d1_model or D1_DEFAULT_MODEL).strip() or D1_DEFAULT_MODEL,
            "d1_timeout_seconds": _timeout(d1_timeout_seconds, 5.0),
            "d1_expected_identity": str(d1_expected_identity or "").strip(),
            "shadow_backend": selected_shadow,
            "shadow_async": bool(shadow_async),
            "shadow_log": str(shadow_log or "").strip(),
        }
        tokens = {
            "laya_token": str(laya_token or "").strip(),
            "openjev_token": str(openjev_token or "").strip(),
            "systemone_token": str(systemone_token or "").strip(),
            "d1_token": str(d1_token or "").strip(),
        }
        if any(tokens.values()):
            _EXPLICIT_TOKENS_BY_HOME[key] = tokens
        else:
            _EXPLICIT_TOKENS_BY_HOME.pop(key, None)
        # configure() wins over every home's previous overlay; the configuring home records its
        # current sidecar signature so profile.json only overrides it after a later edit.
        _DERIVED_BY_HOME.clear()
        _DERIVED_BY_HOME[key] = {"settings": dict(_BASE_SETTINGS), "sidecar_sig": _current_sidecar_sig()}


def settings() -> dict[str, Any]:
    out = _raw_settings()
    for name in _TOKEN_KEYS:
        out[name + "_configured"] = bool(out.pop(name, ""))
    return out


def _raw_settings() -> dict[str, Any]:
    key = hermes_home_key()
    out = _home_settings(key)
    with _LOCK:
        tokens = dict(_EXPLICIT_TOKENS_BY_HOME.get(key) or {})
    for name in _TOKEN_KEYS:
        out[name] = tokens.get(name, "")
    return out


def _laya_client(cfg: dict[str, Any]) -> LayaClient:
    return LayaClient(
        base_url=cfg["laya_base_url"],
        model=cfg["laya_model"],
        timeout=cfg["laya_timeout_seconds"],
        token=cfg["laya_token"] or _scoped_token(_TOKEN_SECRET_NAMES["laya_token"]),
    )


def _openjev_client(cfg: dict[str, Any]) -> OpenJevClient:
    # token=None -> resolved lazily per request inside the active profile secret scope.
    return OpenJevClient(
        base_url=cfg["openjev_base_url"],
        model=cfg["openjev_model"],
        timeout=cfg["openjev_timeout_seconds"],
        token=cfg["openjev_token"] or None,
        expected_identity=cfg["openjev_expected_identity"] or None,
        breaker_registry=shared_openjev_breaker,
    )


def _systemone_client(cfg: dict[str, Any]) -> SystemOneHTTPClient:
    return SystemOneHTTPClient(
        base_url=cfg["systemone_base_url"],
        path=cfg["systemone_path"],
        model=cfg["systemone_model"],
        timeout=cfg["systemone_timeout_seconds"],
        token=cfg["systemone_token"] or _scoped_token(_TOKEN_SECRET_NAMES["systemone_token"]),
        provider_name=cfg["systemone_provider"],
        expected_identity=cfg["systemone_expected_identity"] or None,
    )


def _d1_client(cfg: dict[str, Any]) -> D1Client:
    return D1Client(
        base_url=cfg["d1_base_url"],
        path=cfg["d1_path"],
        model=cfg["d1_model"],
        timeout=cfg["d1_timeout_seconds"],
        token=cfg["d1_token"] or _scoped_token(_TOKEN_SECRET_NAMES["d1_token"]),
        expected_identity=cfg["d1_expected_identity"] or None,
    )


def _open_source_client(name: str, cfg: dict[str, Any]):
    if name == "laya":
        return _laya_client(cfg)
    if name == "openjev":
        return _openjev_client(cfg)
    if name == "systemone":
        return _systemone_client(cfg)
    if name == "d1":
        return _d1_client(cfg)
    raise ValueError(f"unsupported Reflex provider: {name}")


def get_provider():
    cfg = _raw_settings()
    backend = cfg["backend"]
    if backend == "jev":
        return JevClient()
    if backend in _SHADOW_BACKENDS:
        return _open_source_client(backend, cfg)

    shadow = _open_source_client(cfg["shadow_backend"], cfg)
    shadow_path = Path(cfg["shadow_log"]).expanduser() if cfg["shadow_log"] else report_home() / "reflex" / "shadow.jsonl"
    return ShadowProvider(JevClient(), shadow, path=shadow_path, asynchronous=cfg["shadow_async"])


def report(*, recent_limit: int = 5) -> dict[str, Any]:
    cfg = settings()
    path = Path(str(cfg.get("shadow_log") or "")).expanduser() if cfg.get("shadow_log") else report_home() / "reflex" / "shadow.jsonl"
    return {"settings": cfg, "shadow": telemetry.report(path, recent_limit=recent_limit)}
