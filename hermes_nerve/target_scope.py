"""Guard v3 module 2: authorization-first target scope.

Precedence (B6): canonical path -> scratch/decoy rejection -> authorized-root
containment -> linked-worktree / protected-primary check -> only then
``TargetScope`` relevance (``PINNED`` | ``ADVISORY`` | ``OPEN``).

* ``PINNED`` is reserved for structured pins (host ``explicit_pinned_paths``,
  trusted ``TaskIntent`` targets) or a concise single-target human imperative
  (<= 240 chars naming 1-3 explicit paths, no section/bridge headers).
* ``ADVISORY`` keeps prose paths as hints only: any authorized non-scratch file
  is task-relevant, so an incidental path in a brief can never exclude real work.
* ``OPEN`` has no target restriction beyond non-scratch + root authorization.

No provider calls. Git probes run only when linked-worktree isolation is
required, and callers must invoke ``evaluate`` outside their own locks.
"""
from __future__ import annotations

import functools
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

from .paths import hermes_home as active_hermes_home
from .progress_integrity import _looks_like_scratch, _normalize_path, _same_or_related

ScopeMode = Literal["PINNED", "ADVISORY", "OPEN"]

PINNED_MAX_CHARS = 240
PINNED_MAX_PATHS = 3
_DEFAULT_PROTECTED_PRIMARIES = (
    "O:/workspaces/oss/hermes-nerve",
    "O:/workspaces/oss/hermes-agent",
    "O:/workspaces/oss/crew",
    "O:/workspaces/oss/9router",
)
_SECTION_HEADER_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s")
_BRIDGE_PREFIXES = ("[HERMES <-> ANTIGRAVITY SESSION BRIDGE HANDOFF]", "[HERMES <-> HERMES OPERATOR SESSION HANDOFF]")
_TEMP_SEGMENTS = frozenset({"tmp", "temp", ".tmp", "scratch"})


@dataclass(frozen=True)
class TargetScope:
    mode: ScopeMode
    pinned_paths: tuple[str, ...] = ()
    advisory_hints: tuple[str, ...] = ()
    authorized_roots: tuple[str, ...] = ()
    pinned_worktrees: tuple[str, ...] = ()
    require_linked_worktree: bool = False

    @property
    def has_pinned_target(self) -> bool:
        return self.mode == "PINNED" or bool(self.pinned_worktrees)


@dataclass(frozen=True)
class ScopeVerdict:
    relevant: bool
    reason: str
    path: str = ""


def _canonical(path: str, cwd: str | None = None) -> str:
    raw = str(path or "").strip().strip("'\"")
    if not raw:
        return ""
    if not os.path.isabs(raw) and not re.match(r"^[A-Za-z]:[\\/]", raw):
        raw = os.path.join(cwd or os.getcwd(), raw)
    try:
        resolved = os.path.realpath(raw)
    except (OSError, ValueError):
        resolved = os.path.abspath(raw)
    return os.path.normcase(os.path.normpath(resolved))


def _contained(child: str, root: str) -> bool:
    return bool(child and root) and (child == root or child.startswith(root.rstrip("\\/") + os.sep))


def _protected_primaries() -> tuple[str, ...]:
    raw = os.getenv("HERMES_NERVE_PROTECTED_PRIMARY_CHECKOUTS")
    items: Iterable[str] = raw.split(os.pathsep) if raw is not None else _DEFAULT_PROTECTED_PRIMARIES
    return tuple(c for c in (_canonical(item) for item in items if item.strip()) if c)


@functools.lru_cache(maxsize=256)
def _repo_identity(directory: str) -> tuple[str, bool] | None:
    """``(toplevel, is_linked_worktree)`` for the repo holding ``directory`` (cached)."""
    probe = directory
    while probe and not os.path.isdir(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            return None
        probe = parent
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        proc = subprocess.run(
            ["git", "-C", probe, "rev-parse", "--show-toplevel", "--git-dir", "--git-common-dir"],
            capture_output=True, text=True, timeout=2.0, check=False, env=env, stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if proc.returncode != 0 or len(lines) != 3:
        return None
    top = _canonical(lines[0])
    git_dir = _canonical(lines[1], probe)
    common = _canonical(lines[2], probe)
    return top, git_dir != common


def _worktree_anchor(canonical: str) -> str:
    """Return the ``.../.worktrees/<slug>`` prefix of ``canonical`` if present, else ``""``."""
    p = Path(canonical)
    parts = p.parts
    for idx, part in enumerate(parts):
        if part.casefold() == ".worktrees" and idx + 1 < len(parts) and parts[idx + 1]:
            return str(Path(*parts[: idx + 2]))
    return ""


def _is_linked_root(root: str) -> bool:
    wt_anchor = _worktree_anchor(root)
    if wt_anchor:
        if os.path.isdir(wt_anchor):
            identity = _repo_identity(wt_anchor)
            return bool(identity and identity[1])
        return True
    identity = _repo_identity(root)
    return bool(identity and identity[1])


class TargetScopeResolver:
    """Two operations: ``resolve`` a turn's scope, ``evaluate`` mutated paths against it."""

    def resolve(
        self,
        *,
        task_text: str,
        requested_paths: tuple[str, ...],
        change_required: bool,
        explicit_pinned_paths: tuple[str, ...] = (),
        authorized_roots: tuple[str, ...] = (),
        authorized_worktrees: tuple[str, ...] = (),
        trusted_task_intent: bool = False,
        advisory: bool = False,
    ) -> TargetScope:
        roots = tuple(dict.fromkeys(r for r in (str(x).strip() for x in authorized_roots) if r))
        wts = tuple(dict.fromkeys(w for w in (str(x).strip() for x in authorized_worktrees) if w))
        linked = any(_is_linked_root(_canonical(root)) for root in roots)
        common = dict(authorized_roots=roots, require_linked_worktree=linked)
        pins = tuple(dict.fromkeys(p for p in (_normalize_path(x) for x in explicit_pinned_paths) if p))
        requested = tuple(dict.fromkeys(p for p in requested_paths if p))
        if pins:
            return TargetScope(mode="PINNED", pinned_paths=pins, **common)
        if not change_required:
            return TargetScope(mode="OPEN", advisory_hints=requested, **common)
        if trusted_task_intent and requested:
            return TargetScope(mode="PINNED", pinned_paths=requested, **common)
        if advisory:
            return TargetScope(mode="ADVISORY", advisory_hints=requested, **common)
        if not requested:
            pinned_wts = wts if self._concise_single_target(task_text, wts) else ()
            return TargetScope(mode="OPEN", pinned_worktrees=pinned_wts, **common)
        if self._concise_single_target(task_text, requested):
            return TargetScope(mode="PINNED", pinned_paths=requested, **common)
        return TargetScope(mode="ADVISORY", advisory_hints=requested, **common)

    @staticmethod
    def _concise_single_target(task_text: str, requested: tuple[str, ...]) -> bool:
        text = str(task_text or "").strip()
        return (
            0 < len(text) <= PINNED_MAX_CHARS
            and 1 <= len(requested) <= PINNED_MAX_PATHS
            and not text.startswith(_BRIDGE_PREFIXES)
            and not _SECTION_HEADER_RE.search(text)
        )

    def evaluate(
        self,
        paths: Iterable[str],
        scope: TargetScope,
        *,
        cwd: str | None = None,
        allow_hermes_home: bool = False,
    ) -> ScopeVerdict:
        """Relevant iff at least one path is authorized AND in scope. First rejection reason is reported."""
        first_reject: ScopeVerdict | None = None
        roots = tuple(_canonical(root) for root in scope.authorized_roots)
        protected = _protected_primaries()
        active_home = _canonical(str(active_hermes_home()))
        hermes_home_root = self._authorized_active_hermes_home_root(
            scope, active_home=active_home, allow_hermes_home=allow_hermes_home,
        )
        seen_any = False
        for raw in paths:
            norm = _normalize_path(raw)
            if not norm:
                continue
            seen_any = True
            verdict = self._evaluate_one(
                norm, scope, roots, protected, cwd,
                active_home=active_home,
                hermes_home_root=hermes_home_root,
                is_hermes_self_mgmt=allow_hermes_home,
            )
            if verdict.relevant:
                return verdict
            first_reject = first_reject or verdict
        return first_reject or ScopeVerdict(False, "no_path" if not seen_any else "not_relevant")

    def evaluate_all(
        self,
        paths: Iterable[str],
        scope: TargetScope,
        *,
        cwd: str | None = None,
        allow_hermes_home: bool = False,
    ) -> ScopeVerdict:
        """Relevant iff at least one path is present AND every path is authorized and in scope."""
        roots = tuple(_canonical(root) for root in scope.authorized_roots)
        protected = _protected_primaries()
        active_home = _canonical(str(active_hermes_home()))
        hermes_home_root = self._authorized_active_hermes_home_root(
            scope, active_home=active_home, allow_hermes_home=allow_hermes_home,
        )
        last_ok: ScopeVerdict | None = None
        for raw in paths:
            norm = _normalize_path(raw)
            if not norm:
                continue
            verdict = self._evaluate_one(
                norm, scope, roots, protected, cwd,
                active_home=active_home,
                hermes_home_root=hermes_home_root,
                is_hermes_self_mgmt=allow_hermes_home,
            )
            if not verdict.relevant:
                return verdict
            last_ok = verdict
        return last_ok or ScopeVerdict(False, "no_path")

    @staticmethod
    def _effective_cwd(norm: str, roots: tuple[str, ...], scope: TargetScope, cwd: str | None) -> str | None:
        if cwd is not None or not roots:
            return cwd
        if os.path.isabs(norm) or re.match(r"^[A-Za-z]:[\\/]", norm):
            return cwd
        if scope.require_linked_worktree:
            for root in roots:
                if _is_linked_root(root):
                    return root
        return roots[0]

    @staticmethod
    def _authorized_active_hermes_home_root(
        scope: TargetScope,
        *,
        active_home: str,
        allow_hermes_home: bool,
    ) -> str:
        """Authorize active ``$HERMES_HOME`` strictly for Hermes CLI/skill self-management tools."""
        if not allow_hermes_home or scope.has_pinned_target or scope.require_linked_worktree:
            return ""
        return active_home

    def _evaluate_one(
        self,
        norm: str,
        scope: TargetScope,
        roots: tuple[str, ...],
        protected: tuple[str, ...],
        cwd: str | None,
        *,
        active_home: str = "",
        hermes_home_root: str = "",
        is_hermes_self_mgmt: bool = False,
    ) -> ScopeVerdict:
        eff_cwd = self._effective_cwd(norm, roots, scope, cwd)
        canonical = _canonical(norm, eff_cwd)
        matched_roots = tuple(root for root in roots if _contained(canonical, root))
        in_hermes_home = bool(
            hermes_home_root
            and _contained(canonical, hermes_home_root)
            and (
                scope.mode == "OPEN"
                or not scope.advisory_hints
                or any(_same_or_related(norm, hint) for hint in scope.advisory_hints)
            )
        )
        # Prevent satellite profile escalation (`profiles/<sat>` mutating parent `<base>` or sibling profiles)
        # even when an enclosing super-root (`O:/workspaces`) contains `_config/<node>/hermes`.
        if is_hermes_self_mgmt and active_home:
            active_path = Path(active_home)
            if active_path.parent.name.lower() == "profiles":
                base_root = _canonical(str(active_path.parent.parent))
                if _contained(canonical, base_root) and not _contained(canonical, active_home):
                    return ScopeVerdict(False, "outside_authorized_roots", norm)
        if matched_roots:
            for root in matched_roots:
                rel_inside_root = os.path.relpath(canonical, root).replace("\\", "/")
                if self._scratch(rel_inside_root):
                    return ScopeVerdict(False, "scratch", norm)
        elif in_hermes_home:
            rel_inside_home = os.path.relpath(canonical, hermes_home_root).replace("\\", "/")
            if self._scratch(rel_inside_home):
                return ScopeVerdict(False, "scratch", norm)
        elif self._scratch(norm):
            return ScopeVerdict(False, "scratch", norm)
        if roots and not matched_roots and not in_hermes_home:
            return ScopeVerdict(False, "outside_authorized_roots", norm)
        if any(_contained(canonical, primary) for primary in protected):
            return ScopeVerdict(False, "primary_checkout", norm)
        if scope.require_linked_worktree:
            wt_anchor = _worktree_anchor(canonical)
            if wt_anchor and not os.path.isdir(wt_anchor):
                # Synthetic/uncreated .worktrees/<slug> fixture: never walk above <slug>
                # into an enclosing primary workspace checkout on the host machine.
                pass
            else:
                identity = _repo_identity(os.path.dirname(canonical))
                if identity is None or not identity[1]:
                    return ScopeVerdict(False, "primary_checkout", norm)
        if scope.mode == "PINNED":
            candidates = [norm, canonical.replace("\\", "/")]
            for root in roots:
                if _contained(canonical, root):
                    candidates.append(os.path.relpath(canonical, root).replace("\\", "/"))
            pin_variants: list[str] = []
            for pin in scope.pinned_paths:
                # A bare relative filename pin ("config.yaml", ".env", "SKILL.md") denotes a project-root
                # file unless the turn explicitly points into $HERMES_HOME; never let `hermes config set`
                # collide with a repo-local `config.yaml` pin via basename suffix matching.
                is_bare_pin = "/" not in pin and "\\" not in pin and not os.path.isabs(pin)
                if is_hermes_self_mgmt and is_bare_pin and active_home and _contained(canonical, active_home):
                    if not roots or not any(r == active_home for r in roots):
                        continue
                pin_variants.append(pin)
                if os.path.isabs(pin) or re.match(r"^[A-Za-z]:[\\/]", pin):
                    pin_variants.append(_canonical(pin).replace("\\", "/"))
            if any(_same_or_related(c, pin) for c in candidates for pin in pin_variants):
                return ScopeVerdict(True, "pinned_match", norm)
            return ScopeVerdict(False, "not_pinned", norm)
        reason = "advisory_workspace_mutation" if scope.mode == "ADVISORY" else "open_workspace_mutation"
        return ScopeVerdict(True, reason, norm)

    @staticmethod
    def _scratch(norm: str) -> bool:
        # Probe names and untracked temp/scratch locations; tracked files inside a
        # temp-located isolated worktree stay eligible (see _looks_like_scratch).
        return _looks_like_scratch(norm)


__all__ = ["PINNED_MAX_CHARS", "PINNED_MAX_PATHS", "ScopeMode", "ScopeVerdict", "TargetScope", "TargetScopeResolver"]
