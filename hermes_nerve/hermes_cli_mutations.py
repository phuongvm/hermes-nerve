"""Hermes CLI and ``skill_manage`` self-configuration mutation analysis.

Isolates Hermes CLI subcommand/flag grammar and ``$HERMES_HOME`` target-file
resolution from ``progress_integrity``'s generic prompt, shell, and AST logic.
"""
from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from .paths import hermes_home as active_hermes_home

_HERMES_CLI_EXES = frozenset({"hermes", "hermes.exe", "hermes.cmd"})
_HERMES_TOP_VALUE_FLAGS = frozenset({
    "-p", "--profile", "-z", "--oneshot", "-m", "--model", "--provider",
    "--reasoning", "-t", "--toolsets", "-r", "--resume", "-s", "--skills",
    "--usage-file", "--in", "--cpu-profile",
})
_HERMES_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_NON_MUTATING_HELP_OR_DRY_FLAGS = frozenset({"-h", "--help", "--dry-run", "-v", "--version"})
_ENV_TWO_ARG_OPTS = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"})


def resolve_hermes_home(profile: str | None = None, *, env_override: str | None = None) -> Path | None:
    """Resolve active or ``-p``/``--profile``-targeted ``HERMES_HOME`` directory.

    Delegates to ``hermes_nerve.paths.hermes_home()`` when ``env_override`` is not
    set so multiplexed ``hermes_constants`` ContextVar overrides and Windows
    ``%LOCALAPPDATA%\\hermes`` defaults stay aligned with the live Hermes host.
    """
    if env_override is not None:
        clean_override = env_override.strip()
        active = Path(clean_override).expanduser() if clean_override else active_hermes_home()
    else:
        active = active_hermes_home()
    if profile is None:
        return active
    prof = profile.strip()
    if not prof:
        return active
    if not _HERMES_SAFE_SLUG_RE.fullmatch(prof):
        return None
    in_named_profile = active.parent.name.lower() == "profiles"
    base = active.parent.parent if in_named_profile else active
    if prof.lower() == "default":
        return base
    if in_named_profile and prof.lower() == active.name.lower():
        return active
    return base / "profiles" / prof


def _extract_inline_hermes_home(raw_argv: list[str]) -> str | None:
    """Extract inline ``HERMES_HOME=...`` from leading shell/``env`` assignments."""
    idx = 0
    inline_home: str | None = None
    if idx < len(raw_argv) and PurePosixPath(raw_argv[idx].replace("\\", "/")).name.lower() == "env":
        idx += 1
        while idx < len(raw_argv):
            item = raw_argv[idx]
            if item == "--":
                idx += 1
                break
            if item in _ENV_TWO_ARG_OPTS:
                idx += 2
                continue
            if item.startswith("-") and "=" not in item:
                idx += 1
                continue
            if item.startswith(("--unset=", "--chdir=", "--split-string=")):
                idx += 1
                continue
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", item):
                if item.startswith("HERMES_HOME="):
                    inline_home = item.partition("=")[2]
                idx += 1
                continue
            break
    while idx < len(raw_argv):
        item = raw_argv[idx]
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", item):
            break
        if item.startswith("HERMES_HOME="):
            inline_home = item.partition("=")[2]
        idx += 1
    return inline_home


def _hermes_sub_argv(
    raw_argv: list[str],
    unwrap_argv_fn: Callable[[list[str]], list[str]],
) -> tuple[list[str], str | None]:
    """Return ``(hermes_cli_args, inline_hermes_home)`` when ``raw_argv`` invokes ``hermes`` CLI."""
    inline_home = _extract_inline_hermes_home(raw_argv)
    argv = unwrap_argv_fn(raw_argv)
    if not argv:
        return [], inline_home
    exe = PurePosixPath(argv[0].replace("\\", "/")).name.lower()
    if exe in _HERMES_CLI_EXES:
        return argv[1:], inline_home
    if re.fullmatch(r"(?:python(?:\d+(?:\.\d+)*)?|py)(?:\.exe)?", exe):
        rest = argv[1:]
        i = 0
        while i < len(rest):
            arg = rest[i]
            if arg == "-m" and i + 1 < len(rest):
                mod = rest[i + 1].lower()
                if mod in {"hermes_cli", "hermes_cli.main"}:
                    return rest[i + 2:], inline_home
                return [], inline_home
            if arg in {"-W", "-X", "--check-hash-based-pycs"}:
                i += 2
                continue
            if arg.startswith(("-W", "-X", "--check-hash-based-pycs=")):
                i += 1
                continue
            if arg.startswith("-") and arg != "--":
                i += 1
                continue
            break
    return [], inline_home


def _strip_profile_and_global_help(arg_items: list[str], *, subcmd: str = "") -> tuple[list[str], str | None, bool]:
    """Strip ``-p``/``--profile`` anywhere before passthrough delimiters and detect help/dry-run flags.

    Stops option scanning at ``--`` (and ``--args`` for ``mcp``) so passthrough
    arguments such as ``hermes mcp add srv -- npx @pkg/mcp -v`` or positional
    values in ``hermes config set field "-v"`` are never misread as Hermes flags.
    """
    cleaned: list[str] = []
    profile: str | None = None
    saw_config_set_field = False
    config_set_mode = False
    i = 0
    while i < len(arg_items):
        item = arg_items[i]
        if item == "--":
            cleaned.extend(arg_items[i:])
            break
        if subcmd == "mcp" and item.lower() == "--args":
            cleaned.extend(arg_items[i:])
            break
        if config_set_mode and saw_config_set_field:
            low_val_opt = item.lower().partition("=")[0]
            if low_val_opt in {"-p", "--profile"}:
                if "=" in item:
                    profile = item.partition("=")[2]
                    i += 1
                elif i + 1 < len(arg_items):
                    profile = arg_items[i + 1]
                    i += 2
                else:
                    return [], None, True
                continue
            if low_val_opt in {"--force", "-h", "--help"}:
                if low_val_opt in {"-h", "--help"}:
                    return [], None, True
                i += 1
                continue
            cleaned.append(item)
            i += 1
            continue
        if item.startswith("-"):
            opt, has_eq, eq_val = item.partition("=")
            opt_low = opt.lower()
            if opt_low in _NON_MUTATING_HELP_OR_DRY_FLAGS:
                return [], None, True
            if opt_low in {"-p", "--profile"}:
                if has_eq:
                    profile = eq_val
                    i += 1
                elif i + 1 < len(arg_items):
                    profile = arg_items[i + 1]
                    i += 2
                else:
                    return [], None, True
                continue
        else:
            if subcmd == "config":
                if not cleaned and item.lower() == "set":
                    config_set_mode = True
                elif config_set_mode and len(cleaned) == 1:
                    saw_config_set_field = True
        cleaned.append(item)
        i += 1
    return cleaned, profile, False


def _option_value(arg_items: list[str], names: set[str]) -> str | None:
    i = 0
    while i < len(arg_items):
        item = arg_items[i]
        if item == "--":
            break
        opt, has_eq, eq_val = item.partition("=")
        if opt.lower() in names:
            if has_eq:
                return eq_val
            if i + 1 < len(arg_items):
                return arg_items[i + 1]
            return None
        i += 1
    return None


def _positional_args(
    arg_items: list[str],
    *,
    value_flags: frozenset[str] = frozenset(),
    allow_dash_after: int | None = None,
) -> list[str]:
    pos: list[str] = []
    i = 0
    after_double_dash = False
    while i < len(arg_items):
        item = arg_items[i]
        if not after_double_dash and item == "--":
            after_double_dash = True
            i += 1
            continue
        if not after_double_dash and item.startswith("-"):
            if allow_dash_after is not None and len(pos) >= allow_dash_after:
                pos.append(item)
                i += 1
                continue
            opt, has_eq, _ = item.partition("=")
            if opt.lower() in value_flags and not has_eq:
                i += 2
            else:
                i += 1
            continue
        pos.append(item)
        i += 1
    return pos


def hermes_cli_mutation_paths(
    command: str,
    *,
    split_stages_fn: Callable[[str], list[list[str]] | None],
    unwrap_argv_fn: Callable[[list[str]], list[str]],
    normalize_path_fn: Callable[[str], str],
) -> tuple[str, ...]:
    """Return concrete files mutated by ``hermes config|plugins|mcp|skills`` CLI stages; ``()`` if read-only."""
    if not command or not command.strip():
        return ()
    stages = split_stages_fn(command)
    if not stages:
        return ()
    paths: list[str] = []

    def _add(p: Path | str) -> None:
        norm = normalize_path_fn(str(p))
        if norm and norm not in paths:
            paths.append(norm)

    for raw_argv in stages:
        tail, inline_home = _hermes_sub_argv(raw_argv, unwrap_argv_fn)
        if not tail:
            continue
        profile: str | None = None
        abort_stage = False
        i = 0
        while i < len(tail):
            item = tail[i]
            if item == "--":
                i += 1
                break
            if not item.startswith("-"):
                break
            opt, has_eq, eq_val = item.partition("=")
            opt_low = opt.lower()
            if opt_low in _NON_MUTATING_HELP_OR_DRY_FLAGS or opt_low in {"-z", "--oneshot"}:
                abort_stage = True
                break
            if opt_low in {"-p", "--profile"}:
                if has_eq:
                    profile = eq_val
                    i += 1
                elif i + 1 < len(tail):
                    profile = tail[i + 1]
                    i += 2
                else:
                    abort_stage = True
                    break
                continue
            if opt_low in _HERMES_TOP_VALUE_FLAGS:
                i += 1 if has_eq else 2
                continue
            i += 1
        if abort_stage or i >= len(tail):
            continue

        subcmd = tail[i].lower()
        rest, post_profile, aborted = _strip_profile_and_global_help(tail[i + 1:], subcmd=subcmd)
        if aborted:
            continue
        if post_profile is not None:
            profile = post_profile
        home = resolve_hermes_home(profile, env_override=inline_home)
        if home is None:
            continue

        action_idx = next((idx for idx, t in enumerate(rest) if not t.startswith("-")), -1)
        if action_idx < 0:
            continue
        action = rest[action_idx].lower()
        after = rest[action_idx + 1:]

        if subcmd == "config":
            if action == "set":
                pos = _positional_args(after, allow_dash_after=1)
                if len(pos) >= 2:
                    _add(home / "config.yaml")
                    _add(home / ".env")
            elif action == "unset":
                pos = _positional_args(after)
                if len(pos) >= 1:
                    _add(home / "config.yaml")
                    _add(home / ".env")
            elif action == "migrate":
                _add(home / "config.yaml")
        elif subcmd == "plugins":
            if action in {"enable", "disable"}:
                pos = _positional_args(after)
                if len(pos) >= 1:
                    _add(home / "config.yaml")
            elif action in {"auto-update", "autoupdate"}:
                pos = _positional_args(after)
                if pos and pos[0].lower() in {"on", "off"}:
                    _add(home / "config.yaml")
            elif action in {"install", "remove", "rm", "uninstall", "adopt", "trust-update-url"}:
                pos = _positional_args(after, value_flags=frozenset({"--ref"}))
                if len(pos) >= 1:
                    _add(home / "config.yaml")
                    _add(home / "plugins" / ".install-metadata.json")
            elif action == "update":
                _add(home / "config.yaml")
                _add(home / "plugins" / ".install-metadata.json")
            elif action == "pack":
                pos = _positional_args(after, value_flags=frozenset({"--name"}))
                if len(pos) >= 2 and pos[0].lower() == "install":
                    _add(home / "config.yaml")
                    _add(home / "plugins" / ".install-metadata.json")
            elif action == "manifest":
                has_check = any(t.lower() == "--check" for t in after if t != "--")
                pos = _positional_args(after)
                if not has_check and len(pos) >= 1:
                    target_dir = normalize_path_fn(pos[0]).rstrip("/")
                    if target_dir:
                        _add(f"{target_dir}/plugin.yaml")
            elif action == "idle-tasks":
                task_name = _option_value(after, {"--pause", "--resume"})
                pos = _positional_args(after, value_flags=frozenset({"--pause", "--resume"}))
                if (
                    task_name
                    and pos
                    and _HERMES_SAFE_SLUG_RE.fullmatch(pos[0])
                    and _HERMES_SAFE_SLUG_RE.fullmatch(task_name)
                ):
                    _add(home / "plugin-data" / pos[0] / "idle-tasks" / f"{task_name}.json")
        elif subcmd == "mcp":
            if action in {"add", "remove", "rm", "enable", "disable"}:
                cut = next((idx for idx, t in enumerate(after) if t == "--" or t.lower() == "--args"), len(after))
                pos = _positional_args(
                    after[:cut],
                    value_flags=frozenset({"--url", "--command", "--auth", "--preset"}),
                )
                if len(pos) >= 1:
                    _add(home / "config.yaml")
        elif subcmd == "skills":
            if action in {"trust", "untrust"}:
                _add(home / "config.yaml")
            elif action == "install":
                cat = (_option_value(after, {"--category"}) or "").strip().strip("/\\")
                override_name = (_option_value(after, {"--name"}) or "").strip()
                pos = _positional_args(after, value_flags=frozenset({"--category", "--name"}))
                if len(pos) >= 1:
                    _add(home / "skills" / ".hub" / "lock.json")
                    slug = override_name or pos[0].rstrip("/").rsplit("/", 1)[-1]
                    if _HERMES_SAFE_SLUG_RE.fullmatch(slug) and (not cat or _HERMES_SAFE_SLUG_RE.fullmatch(cat)):
                        skill_file = (home / "skills" / cat / slug / "SKILL.md") if cat else (home / "skills" / slug / "SKILL.md")
                        _add(skill_file)
            elif action == "uninstall":
                pos = _positional_args(after)
                if len(pos) >= 1:
                    _add(home / "skills" / ".hub" / "lock.json")
                    rel_parts = [p for p in pos[0].replace("\\", "/").strip("/").split("/") if p]
                    if 1 <= len(rel_parts) <= 2 and all(_HERMES_SAFE_SLUG_RE.fullmatch(p) for p in rel_parts):
                        _add(home.joinpath("skills", *rel_parts, "SKILL.md"))
            elif action == "update":
                _add(home / "skills" / ".hub" / "lock.json")
            elif action in {"reset", "repair-official"}:
                pos = _positional_args(after)
                if len(pos) >= 1:
                    _add(home / "skills" / ".bundled_manifest")
                    if pos[0].lower() != "all" and _HERMES_SAFE_SLUG_RE.fullmatch(pos[0]):
                        _add(home / "skills" / pos[0] / "SKILL.md")
            elif action in {"opt-out", "opt-in"}:
                _add(home / "skills" / ".no-bundled-skills")
            elif action == "tap":
                pos = _positional_args(after)
                if len(pos) >= 2 and pos[0].lower() in {"add", "remove"}:
                    _add(home / "skills" / ".hub" / "taps.json")
            elif action == "snapshot":
                pos = _positional_args(after)
                if len(pos) >= 2 and pos[0].lower() == "import":
                    _add(home / "skills" / ".hub" / "lock.json")
    return tuple(paths[:32])


def skill_manage_mutation_paths(
    args: dict[str, Any] | None,
    *,
    normalize_path_fn: Callable[[str], str],
) -> tuple[str, ...]:
    """Resolve concrete ``$HERMES_HOME/skills/...`` target files for ``skill_manage`` operations."""
    args = args or {}
    home = resolve_hermes_home()
    if home is None:
        return ()
    ops_raw = args.get("operations")
    ops = [op for op in ops_raw if isinstance(op, dict)] if isinstance(ops_raw, list) else [args]
    default_name = str(args.get("name") or "").strip()
    paths: list[str] = []
    for op in ops:
        raw_name = str(op.get("name") or default_name).strip().replace("\\", "/").strip("/")
        name_parts = [p for p in raw_name.split("/") if p]
        if not (1 <= len(name_parts) <= 2) or not all(_HERMES_SAFE_SLUG_RE.fullmatch(p) for p in name_parts):
            continue
        category = str(op.get("category") or "").strip().replace("\\", "/").strip("/")
        if category:
            if len(name_parts) > 1 or not _HERMES_SAFE_SLUG_RE.fullmatch(category):
                continue
            skill_parts = [category, *name_parts]
        else:
            skill_parts = name_parts
        rel_file = normalize_path_fn(str(op.get("file_path") or "SKILL.md")).lstrip("/")
        if not rel_file or ".." in PurePosixPath(rel_file).parts:
            continue
        target = home.joinpath("skills", *skill_parts, rel_file)
        norm = normalize_path_fn(str(target))
        if norm and norm not in paths:
            paths.append(norm)
    return tuple(paths[:32])


__all__ = [
    "hermes_cli_mutation_paths",
    "resolve_hermes_home",
    "skill_manage_mutation_paths",
]
