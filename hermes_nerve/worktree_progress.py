"""Two-phase disk-verified Git worktree progress accounting for Nerve.

Captures a read-only pre-tool Git snapshot on authorized isolated worktrees and
verifies post-tool on-disk Git state transitions (commits, merges, candidate
seals, and staging/conflict resolutions) without trusting stdout, exit status
alone, ``--allow-empty`` commits, scratch files, unrelated worktrees, or
unnamed primary checkouts.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Any, Callable, Sequence

from .progress_integrity import (
    SCRATCH_NAMES,
    SYSTEM_DELIVERY_RE,
    _extract_task_message,
    _normalize_path,
    changed_paths_relevant,
    harness_instructions_message,
    is_harness_path,
)

EMPTY_TREE_SHA1 = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
EMPTY_TREE_SHA256 = "6ef19b41225c5369f1c104d45d8d85efa9b057b53b14b4b9b939dd74decc5321"
GIT_PROBE_TIMEOUT_S = 2.0
MAX_PENDING_WORKTREE_SNAPSHOTS = 16
MAX_VERIFIED_WORKTREE_PATHS = 128

GitRunner = Callable[[Sequence[str], float], tuple[int, bytes]]

_HEX_OID_RE = re.compile(r"^[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?$")
_ENV_KV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_PY_EXE_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$", re.IGNORECASE)
_SCRATCH_SEGMENTS = frozenset({"tmp", "temp", ".tmp", "scratch"})

_GIT_ALLOWED_MUTATION_SUBCOMMANDS = frozenset({
    "add",
    "stage",
    "commit",
    "merge",
    "cherry-pick",
    "revert",
    "rebase",
    "am",
    "apply",
    "mv",
    "rm",
})
_GIT_DRY_RUN_SHORT_N_SUBCOMMANDS = frozenset({"add", "stage", "apply", "mv", "rm"})
_GIT_GLOBAL_FLAG_NO_ARG = frozenset({
    "--no-pager",
    "-p",
    "--paginate",
    "--no-optional-locks",
    "--literal-pathspecs",
    "--glob-pathspecs",
    "--noglob-pathspecs",
    "--icase-pathspecs",
})
_WATCHDOG_ALLOW_FLAGS = frozenset({"-sealcandidate", "-preparecandidate"})
_WATCHDOG_DENY_FLAGS = frozenset({
    "-statusonly",
    "-fetchmirror",
    "-gateonly",
    "-autonomousevaluate",
})
_WATCHDOG_PREPARE_SUBCOMMANDS = frozenset({"seal-candidate", "prepare-candidate"})
_WRAPPER_WORKTREE_FLAGS = frozenset({
    "-worktree",
    "--worktree",
    "-worktreepath",
    "--worktree-path",
    "-targetworktree",
    "--target-worktree",
})

_SINGLE_QUOTED_PATH_TOKEN_RE = re.compile(
    r"^(?:[A-Za-z]:[\\/][^\s\"'`<>|*?]+|/(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+|(?:\.\.?/)?(?:[A-Za-z0-9_.-]+/)*\.?worktrees/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)$"
)
_CLAUSE_SPLIT_RE = re.compile(
    r"[;!?\n]|\b(?:then|but|instead|however|while)\b"
    r"|,\s*(?=(?:and\s+)?(?:do\s+not|don['\u2019]t|never|without|no\s+|must\s+not|should\s+not|"
    r"read|inspect|verify|check|fix|implement|modify|patch|repair|refactor|edit|update|change|"
    r"rewrite|create|write|generate|seal|stage|commit|merge|rebase|cherry-pick|apply)\b)",
    re.IGNORECASE,
)
_LEADING_PROHIBITION_RE = re.compile(
    r"^\s*(?:(?:and|or|nor)\s+)?"
    r"(?:do\s+not|don['\u2019]t|never|must\s+not|mustn['\u2019]t|should\s+not|shouldn['\u2019]t|"
    r"cannot|can['\u2019]t|without|no\s+(?:changes?|edits?|modifications?|mutations?)\s+(?:to|in|on)\b|"
    r"forbid\w*\s+(?:from|to)\b|leave\b[^\n;]*?\buntouched\b)",
    re.IGNORECASE,
)
_INLINE_PROHIBITION_SPAN_RE = re.compile(
    r"(?:\b(?:do\s+not|don['\u2019]t|never|must\s+not|mustn['\u2019]t|should\s+not|shouldn['\u2019]t|"
    r"cannot|can['\u2019]t|without)\b"
    r"|\bno\s+(?:changes?|edits?|modifications?|mutations?)\s+(?:to|in|on)\b"
    r"|\bleave\b[^.;!?\n]{0,120}?\buntouched\b)"
    r"[^.;!?\n]*",
    re.IGNORECASE,
)
_TARGET_CANDIDATE_RE = re.compile(
    r"(?<![\w.-])("
    r"[A-Za-z]:[\\/][^\s\"'`,;<>|*?()]+"
    r"|/(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+"
    r"|(?:\.\.?/)?(?:[A-Za-z0-9_.-]+/)*\.?worktrees/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*"
    r")",
)
_EXPLICIT_WORKTREE_ARG_RE = re.compile(
    r"(?:\bworktree\b|--?worktree(?:-?path)?|-targetworktree)[=:\s]+[`\"']?([A-Za-z0-9_.:/\\-]+)[`\"']?",
    re.IGNORECASE,
)
_ALPHA_FILE_EXT_RE = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,11}$")


@dataclass(frozen=True)
class WorktreeSnapshot:
    toplevel: str
    git_dir: str
    git_common_dir: str
    is_linked_worktree: bool
    head_sha: str
    head_tree_sha: str
    cached_entries: tuple[tuple[str, str, str], ...]
    unmerged_entries: tuple[tuple[str, tuple[tuple[int, str, str], ...]], ...]
    candidate_kind: str


@dataclass(frozen=True)
class WorktreeTransition:
    verified: bool
    reason: str
    transition_kind: str = ""
    toplevel: str = ""
    old_head_sha: str = ""
    new_head_sha: str = ""
    verified_paths: tuple[str, ...] = ()
    non_deleted_paths: tuple[str, ...] = ()


def _is_abs_path(path: str) -> bool:
    p = str(path or "").strip()
    return p.startswith("/") or (len(p) > 2 and p[1] == ":" and p[2] in ("/", "\\"))


def _canonical_realpath(path: str | Path) -> str:
    return os.path.realpath(str(path))


def _canonical_key(path: str | Path) -> str:
    resolved = _canonical_realpath(path)
    normed = os.path.normcase(resolved).rstrip("\\/")
    return normed or os.path.normcase(resolved)


def _resolve_git_reported_path(base_dir: str, reported: str) -> str:
    raw = reported.strip()
    p = Path(raw)
    if not _is_abs_path(raw) and not p.is_absolute():
        p = Path(base_dir) / p
    return _canonical_realpath(p)


def _truncate_at_worktrees_segment(norm_path: str) -> str:
    parts = norm_path.split("/")
    for idx, part in enumerate(parts):
        if part.lower() in {".worktrees", "worktrees"} and idx + 1 < len(parts) and parts[idx + 1]:
            return "/".join(parts[: idx + 2])
    return norm_path


def _clean_extracted_target(raw_token: str) -> str:
    cleaned = raw_token.strip().strip("`'\".,:;)]}")
    norm = _normalize_path(cleaned).rstrip("/")
    if not norm or is_harness_path(norm):
        return ""
    truncated = _truncate_at_worktrees_segment(norm)
    if truncated != norm:
        return truncated
    leaf = PurePosixPath(norm).name
    if _ALPHA_FILE_EXT_RE.search(leaf):
        try:
            if _is_abs_path(norm) and Path(norm).is_dir():
                return norm
        except OSError:
            pass
        return ""
    return norm


def _unquote_preserving_bare_paths(text: str) -> str:
    text = re.sub(r"```[\s\S]*?```", " ", text)

    def _replace_quote(match: re.Match[str]) -> str:
        inner = match.group(0)[1:-1].strip()
        if _SINGLE_QUOTED_PATH_TOKEN_RE.fullmatch(inner):
            return f" {inner} "
        return " "

    return re.sub(r'"[^"]*"|(?<!\w)\'[^\']*\'(?!\w)', _replace_quote, text)


def extract_worktree_targets(user_message: str) -> tuple[str, ...]:
    """Extract explicitly named non-negated worktree/directory roots from task intent."""
    raw_msg = str(user_message or "").strip()
    if not raw_msg or SYSTEM_DELIVERY_RE.search(raw_msg) or harness_instructions_message(raw_msg):
        return ()
    cleaned = _extract_task_message(raw_msg).strip()
    if not cleaned or SYSTEM_DELIVERY_RE.search(cleaned) or harness_instructions_message(cleaned):
        return ()

    attachment_header = r"(?m)^\[The user sent a text document: [^\x0d\x0a]*\]\x0d?$"
    if re.search(attachment_header, cleaned):
        cleaned = re.sub(attachment_header, "", cleaned)
        cleaned = re.sub(r"(?m)^\[Content of [^\x0d\x0a]*\]:\x0d?$", "", cleaned)
    cleaned = re.sub(
        r"\[(?:The user attached an image|Examine it with the vision_analyze tool)[^\]]*\]",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"@?url:[^\s]+", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"@?file:[^\s]+", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"https?://[^\s`]+", " ", cleaned, flags=re.IGNORECASE)
    cleaned = _unquote_preserving_bare_paths(cleaned)
    cleaned = re.sub(r"(?<=\w)\.(?=\s|$)", ";", cleaned)

    seen: list[str] = []
    for clause in _CLAUSE_SPLIT_RE.split(cleaned):
        piece = clause.strip()
        if not piece or _LEADING_PROHIBITION_RE.search(piece):
            continue
        piece = _INLINE_PROHIBITION_SPAN_RE.sub(" ", piece)
        if not piece.strip():
            continue

        for match in _TARGET_CANDIDATE_RE.finditer(piece):
            target = _clean_extracted_target(match.group(1))
            if target and target not in seen:
                seen.append(target)

        for match in _EXPLICIT_WORKTREE_ARG_RE.finditer(piece):
            target = _clean_extracted_target(match.group(1))
            if target and target not in seen:
                seen.append(target)

    return tuple(seen[:32])


def _run_git_readonly(argv: Sequence[str], timeout_s: float = GIT_PROBE_TIMEOUT_S) -> tuple[int, bytes]:
    """Execute read-only Git plumbing with scrubbed GIT_* env and bounded timeout."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_OPTIONAL_LOCKS"] = "0"
    proc = subprocess.run(
        list(argv),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=timeout_s,
        env=env,
        check=False,
    )
    return proc.returncode, proc.stdout


def _safe_invoke_runner(
    runner: GitRunner,
    argv: Sequence[str],
    timeout_s: float = GIT_PROBE_TIMEOUT_S,
) -> tuple[int, bytes] | None:
    try:
        rc, out = runner(argv, timeout_s)
        if type(rc) is not int or not isinstance(out, (bytes, bytearray)):
            return None
        return rc, bytes(out)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None


def _tokenize_windows_safe_segments(command: str) -> list[list[str]]:
    """Split shell command into argv segments while preserving Windows backslashes."""
    text = str(command or "")
    segments: list[list[str]] = []
    current_segment: list[str] = []
    buf: list[str] = []
    token_started = False
    quote: str | None = None
    i = 0
    n = len(text)

    def _flush_token() -> None:
        nonlocal token_started
        if token_started:
            current_segment.append("".join(buf))
            buf.clear()
            token_started = False

    def _flush_segment() -> None:
        _flush_token()
        if current_segment:
            segments.append(list(current_segment))
            current_segment.clear()

    while i < n:
        ch = text[i]
        if quote == "'":
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    buf.append("'")
                    i += 2
                    continue
                quote = None
                i += 1
                continue
            buf.append(ch)
            i += 1
            continue
        if quote == '"':
            if ch == '"':
                quote = None
                i += 1
                continue
            if ch in ("\\", "`") and i + 1 < n and text[i + 1] == '"':
                buf.append('"')
                i += 2
                continue
            buf.append(ch)
            i += 1
            continue

        if ch in ("'", '"'):
            quote = ch
            token_started = True
            i += 1
            continue

        if ch in ("\r", "\n", ";"):
            _flush_segment()
            i += 1
            continue

        if ch == "&":
            if i + 1 < n and text[i + 1] == "&":
                _flush_segment()
                i += 2
                continue
            # Preserve PowerShell leading `&` call operator and fd redirections like `2>&1`.
            prev = text[i - 1] if i > 0 else ""
            if not current_segment and not token_started:
                current_segment.append("&")
                i += 1
                continue
            if prev == ">":
                buf.append(ch)
                token_started = True
                i += 1
                continue
            _flush_segment()
            i += 1
            continue

        if ch == "|":
            if i + 1 < n and text[i + 1] == "|":
                _flush_segment()
                i += 2
                continue
            _flush_segment()
            i += 1
            continue

        if ch in (" ", "\t"):
            _flush_token()
            i += 1
            continue

        buf.append(ch)
        token_started = True
        i += 1

    if quote is not None:
        return []
    _flush_segment()
    return segments


def _exe_stem(token: str) -> str:
    clean = token.strip().strip("\"'")
    name = PurePosixPath(clean.replace("\\", "/")).name.lower()
    if name.endswith(".exe"):
        return name[:-4]
    return name


def _exe_basename(token: str) -> str:
    clean = token.strip().strip("\"'")
    return PurePosixPath(clean.replace("\\", "/")).name.lower()


def _unwrap_shell_command_tokens(tokens: list[str]) -> str | None:
    """If tokens invoke a shell `-c`/`-Command` wrapper, return the inner script."""
    idx = 0
    while idx < len(tokens) and (tokens[idx] == "&" or _ENV_KV_RE.match(tokens[idx])):
        idx += 1
    if idx >= len(tokens):
        return None
    stem = _exe_stem(tokens[idx])
    rest = tokens[idx + 1 :]
    if stem in {"bash", "sh", "zsh", "dash"}:
        if len(rest) >= 2 and rest[0] in {"-c", "-lc"}:
            return rest[1]
        return None
    if stem == "cmd":
        if len(rest) >= 2 and rest[0].lower() == "/c":
            return " ".join(rest[1:])
        return None
    if stem in {"pwsh", "powershell"}:
        j = 0
        while j < len(rest):
            low = rest[j].lower()
            if low in {"-noprofile", "-noninteractive", "-nologo", "-sta", "-mta"}:
                j += 1
            elif low in {"-executionpolicy", "-ep", "-windowstyle"} and j + 1 < len(rest):
                j += 2
            elif low == "-file":
                return None
            elif low in {"-command", "-c"} and j + 1 < len(rest):
                return " ".join(rest[j + 1 :])
            else:
                break
    return None


def _expand_segments(command: str, *, depth: int = 0) -> list[list[str]]:
    raw_segments = _tokenize_windows_safe_segments(command)
    if depth >= 2:
        return raw_segments
    expanded: list[list[str]] = []
    for seg in raw_segments:
        inner = _unwrap_shell_command_tokens(seg)
        if inner is not None:
            expanded.extend(_expand_segments(inner, depth=depth + 1))
        else:
            expanded.append(seg)
    return expanded


def _join_if_relative(candidate: str, base: str | None) -> str | None:
    raw = str(candidate or "").strip().strip("\"'")
    if not raw:
        return None
    if _is_abs_path(raw):
        return raw
    if base and _is_abs_path(base):
        return str(Path(base) / raw)
    return None


def _parse_cd_segment(tokens: list[str], current_cwd: str | None, fallback_cwd: str | None) -> str | None:
    if not tokens:
        return None
    head = tokens[0].lower()
    rest = tokens[1:]
    target_raw: str | None = None
    if head == "cd":
        if rest and rest[0].lower() == "/d":
            rest = rest[1:]
        if len(rest) == 1 and not rest[0].startswith("-"):
            target_raw = rest[0]
    elif head in {"set-location", "sl", "push-location", "pushd"}:
        j = 0
        while j < len(rest):
            low = rest[j].lower()
            if low in {"-path", "-literalpath"} and j + 1 < len(rest):
                target_raw = rest[j + 1]
                break
            if not rest[j].startswith("-"):
                target_raw = rest[j]
                break
            j += 1
    if not target_raw:
        return None
    return _join_if_relative(target_raw, current_cwd or fallback_cwd)


def _strip_leading_prefixes(tokens: list[str]) -> list[str]:
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "&" or _ENV_KV_RE.match(tok):
            idx += 1
            continue
        if _exe_stem(tok) == "env":
            idx += 1
            continue
        break
    rem = tokens[idx:]
    if len(rem) >= 3 and _exe_stem(rem[0]) == "uv" and rem[1].lower() == "run":
        j = 2
        while j < len(rem) and rem[j].startswith("-"):
            if rem[j] in {"--directory", "--project", "--python", "--with", "--package"} and j + 1 < len(rem):
                j += 2
            else:
                j += 1
        rem = rem[j:]
    return rem


def _extract_wrapper_worktree_arg(tokens: Sequence[str]) -> str | None:
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        low = tok.lower()
        if low in _WRAPPER_WORKTREE_FLAGS and i + 1 < n:
            return tokens[i + 1]
        for prefix in _WRAPPER_WORKTREE_FLAGS:
            if low.startswith(prefix + "=") or low.startswith(prefix + ":"):
                return tok[len(prefix) + 1 :]
        i += 1
    return None


def _parse_git_segment(tokens: list[str]) -> tuple[str, str | None] | None:
    if not tokens or _exe_stem(tokens[0]) != "git":
        return None
    explicit_target: str | None = None
    idx = 1
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if not tok.startswith("-") or tok == "-":
            break
        if tok == "-C":
            if idx + 1 >= n:
                return None
            explicit_target = tokens[idx + 1]
            idx += 2
            continue
        if tok.startswith("-C") and len(tok) > 2:
            explicit_target = tok[2:]
            idx += 1
            continue
        if tok == "--work-tree":
            if idx + 1 >= n:
                return None
            explicit_target = tokens[idx + 1]
            idx += 2
            continue
        if tok.startswith("--work-tree="):
            explicit_target = tok.split("=", 1)[1]
            idx += 1
            continue
        if tok == "--git-dir":
            if idx + 1 >= n:
                return None
            idx += 2
            continue
        if tok.startswith("--git-dir="):
            idx += 1
            continue
        if tok == "-c":
            if idx + 1 >= n:
                return None
            idx += 2
            continue
        if tok.startswith("-c") and len(tok) > 2:
            idx += 1
            continue
        if tok in _GIT_GLOBAL_FLAG_NO_ARG:
            idx += 1
            continue
        return None

    if idx >= n:
        return None
    subcmd = tokens[idx].lower()
    if subcmd not in _GIT_ALLOWED_MUTATION_SUBCOMMANDS:
        return None
    rest_lower = {t.lower() for t in tokens[idx + 1 :]}
    if "--abort" in rest_lower or "--quit" in rest_lower or "--dry-run" in rest_lower:
        return None
    if subcmd in _GIT_DRY_RUN_SHORT_N_SUBCOMMANDS and "-n" in rest_lower:
        return None
    return "git_mutation", explicit_target


_PREP_ROOT = "O:/workspaces"
_PREP_REF = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*")


def _matches_authorized_worktree_target(
    resolved_target: str,
    *,
    authorized_worktrees: tuple[str, ...],
    requested_paths: tuple[str, ...],
) -> bool:
    target_key = _canonical_key(resolved_target)
    target_norm_cf = _normalize_path(resolved_target).rstrip("/").casefold()

    if authorized_worktrees:
        for auth in authorized_worktrees:
            if _is_abs_path(auth):
                if target_key == _canonical_key(auth):
                    return True
            else:
                rel_norm = _normalize_path(auth).rstrip("/").casefold()
                if rel_norm and (target_norm_cf == rel_norm or target_norm_cf.endswith("/" + rel_norm)):
                    return True
        return False

    anchored_wt_requests = [
        rp for rp in requested_paths
        if ".worktrees/" in _normalize_path(rp).casefold()
    ]
    if anchored_wt_requests:
        for rp in anchored_wt_requests:
            norm_rp = _normalize_path(rp)
            wt_root = _truncate_at_worktrees_segment(norm_rp)
            if _is_abs_path(wt_root):
                if target_key == _canonical_key(wt_root):
                    return True
            else:
                wt_cf = wt_root.rstrip("/").casefold()
                if wt_cf and target_norm_cf.endswith("/" + wt_cf.lstrip("/")):
                    return True
        return False

    return True


def is_dedicated_worktree_prep_command(
    command: str,
    args: dict[str, Any] | None = None,
    *,
    authorized_worktrees: tuple[str, ...] = (),
    requested_paths: tuple[str, ...] = (),
) -> bool:
    """Allow only a literal, non-forcing Git bootstrap in the dedicated workspace."""
    if not re.fullmatch(r'''[A-Za-z0-9_./:\- \t"']+''', command) or ".." in command:
        return False
    segments = _tokenize_windows_safe_segments(command)
    if len(segments) != 1 or segments[0][0] not in ("git", "git.exe"):
        return False
    tokens = segments[0][1:]
    opts = args or {}
    repo = str(opts.get("workdir") or opts.get("cwd") or os.getcwd()).replace("\\", "/")
    if tokens[:1] == ["-C"] and len(tokens) >= 2:
        repo, tokens = tokens[1], tokens[2:]
    if not re.fullmatch(r"O:/workspaces(?:/oss/[a-z0-9_][a-z0-9_.-]*)?/?", repo, re.I):
        return False
    if tokens[:2] != ["worktree", "add"]:
        return False
    tokens = tokens[2:]
    if tokens[:1] == ["-b"] and len(tokens) >= 2 and _PREP_REF.fullmatch(tokens[1]):
        tokens = tokens[2:]
    elif tokens[:1] == ["--detach"]:
        tokens = tokens[1:]
    if len(tokens) not in (1, 2) or (len(tokens) == 2 and not _PREP_REF.fullmatch(tokens[1])):
        return False
    norm_target = tokens[0].rstrip("/")
    if not re.fullmatch(r"O:/workspaces/\.worktrees/wt-[a-z0-9_][a-z0-9_.-]*", norm_target, re.I):
        return False
    # Resolve junctions before granting the exemption, even for a nonexistent leaf.
    root = _canonical_key(_PREP_ROOT)
    if os.path.dirname(_canonical_key(norm_target)) != os.path.join(root, ".worktrees"):
        return False
    if _canonical_key(repo) != root and not _canonical_key(repo).startswith(root + os.sep):
        return False
    if os.path.lexists(norm_target) or is_harness_path(norm_target):
        return False

    return _matches_authorized_worktree_target(
        norm_target,
        authorized_worktrees=authorized_worktrees,
        requested_paths=requested_paths,
    )


def _parse_watchdog_segment(tokens: list[str]) -> tuple[str, str | None] | None:
    if not tokens:
        return None
    stem = _exe_stem(tokens[0])
    base = _exe_basename(tokens[0])

    # Case 1: PowerShell invoking *daily-sync-watchdog.ps1 or direct *.ps1 invocation
    script_idx: int | None = None
    if base.endswith("daily-sync-watchdog.ps1"):
        script_idx = 0
    elif stem in {"pwsh", "powershell"}:
        j = 1
        while j < len(tokens):
            low = tokens[j].lower()
            if low in {"-noprofile", "-noninteractive", "-nologo", "-sta", "-mta", "-file"}:
                j += 1
                continue
            if low in {"-executionpolicy", "-ep", "-windowstyle"} and j + 1 < len(tokens):
                j += 2
                continue
            if _exe_basename(tokens[j]).endswith("daily-sync-watchdog.ps1"):
                script_idx = j
            break

    if script_idx is not None:
        script_args = tokens[script_idx + 1 :]
        lowered_flags = {t.split(":", 1)[0].split("=", 1)[0].lower() for t in script_args}
        if lowered_flags & _WATCHDOG_DENY_FLAGS:
            return None
        if not (lowered_flags & _WATCHDOG_ALLOW_FLAGS):
            return None
        return "watchdog_seal", _extract_wrapper_worktree_arg(script_args)

    # Case 2: Python invoking *watchdog_prepare.py seal-candidate | prepare-candidate
    if _PY_EXE_RE.match(stem):
        j = 1
        while j < len(tokens):
            tok = tokens[j]
            if tok in {"-B", "-E", "-u", "-s", "-S", "-I", "-O", "-OO", "-q"}:
                j += 1
                continue
            if tok in {"-X", "-W"} and j + 1 < len(tokens):
                j += 2
                continue
            break
        if j < len(tokens) and _exe_basename(tokens[j]) == "watchdog_prepare.py":
            sub_args = tokens[j + 1 :]
            subcmd = next((a.lower() for a in sub_args if not a.startswith("-")), "")
            if subcmd in _WATCHDOG_PREPARE_SUBCOMMANDS:
                return "watchdog_seal", _extract_wrapper_worktree_arg(sub_args)

    return None


def _parse_worktree_candidate(command: str, args: dict[str, Any]) -> tuple[str, str] | None:
    """Return `(candidate_kind, absolute_target_dir)` or `None` if not a candidate."""
    raw_workdir = args.get("workdir") or args.get("cwd")
    arg_cwd = str(raw_workdir).strip() if isinstance(raw_workdir, str) and raw_workdir.strip() else None
    if arg_cwd and not _is_abs_path(arg_cwd):
        arg_cwd = None

    current_cwd: str | None = None
    for raw_seg in _expand_segments(command):
        stripped = _strip_leading_prefixes(raw_seg)
        if not stripped:
            continue
        cd_next = _parse_cd_segment(stripped, current_cwd, arg_cwd)
        if cd_next is not None:
            current_cwd = cd_next
            continue

        parsed = _parse_git_segment(stripped) or _parse_watchdog_segment(stripped)
        if parsed is None:
            continue
        candidate_kind, explicit_target = parsed
        base_cwd = current_cwd or arg_cwd
        if explicit_target is not None:
            resolved_target = _join_if_relative(explicit_target, base_cwd)
        else:
            resolved_target = base_cwd
        if resolved_target and _is_abs_path(resolved_target):
            return candidate_kind, resolved_target
        return None
    return None


def _is_within_toplevel(candidate_path: str, toplevel: str) -> bool:
    top_key = _canonical_key(toplevel)
    cand_key = _canonical_key(candidate_path)
    if cand_key == top_key:
        return True
    sep = "\\" if "\\" in top_key else "/"
    return cand_key.startswith(top_key + sep)


def _target_is_authorized(
    *,
    toplevel: str,
    is_linked_worktree: bool,
    authorized_worktrees: tuple[str, ...],
    requested_paths: tuple[str, ...],
) -> bool:
    top_key = _canonical_key(toplevel)
    top_norm_cf = _normalize_path(toplevel).rstrip("/").casefold()

    anchored_requested = [
        rp for rp in requested_paths
        if _is_abs_path(rp) or ".worktrees/" in _normalize_path(rp).casefold()
    ]

    if authorized_worktrees:
        matched_auth = False
        for auth in authorized_worktrees:
            if _is_abs_path(auth):
                if top_key == _canonical_key(auth):
                    matched_auth = True
                    break
            else:
                rel_norm = _normalize_path(auth).rstrip("/").casefold()
                if rel_norm and (top_norm_cf == rel_norm or top_norm_cf.endswith("/" + rel_norm)):
                    matched_auth = True
                    break
        if not matched_auth:
            return False

    if anchored_requested:
        matched_req = False
        for rp in anchored_requested:
            if _is_abs_path(rp):
                if _is_within_toplevel(rp, toplevel):
                    matched_req = True
                    break
            else:
                wt_prefix = _truncate_at_worktrees_segment(_normalize_path(rp)).casefold()
                if wt_prefix and top_norm_cf.endswith("/" + wt_prefix.lstrip("/")):
                    matched_req = True
                    break
        if not matched_req:
            return False

    if not authorized_worktrees and not anchored_requested:
        return is_linked_worktree

    return True


def _probe_repo_identity(
    target_dir: str,
    runner: GitRunner,
) -> tuple[str, str, str, bool] | None:
    res = _safe_invoke_runner(
        runner,
        ["git", "-C", target_dir, "rev-parse", "--show-toplevel", "--git-dir", "--git-common-dir"],
    )
    if res is None or res[0] != 0:
        return None
    lines = [ln.strip() for ln in res[1].decode("utf-8", errors="replace").splitlines() if ln.strip()]
    if len(lines) != 3:
        return None
    toplevel = _resolve_git_reported_path(target_dir, lines[0])
    git_dir = _resolve_git_reported_path(target_dir, lines[1])
    git_common_dir = _resolve_git_reported_path(target_dir, lines[2])
    is_linked = _canonical_key(git_dir) != _canonical_key(git_common_dir)
    return toplevel, git_dir, git_common_dir, is_linked


def _probe_head_and_tree(toplevel: str, runner: GitRunner) -> tuple[str, str] | None:
    res = _safe_invoke_runner(runner, ["git", "-C", toplevel, "rev-parse", "HEAD", "HEAD^{tree}"])
    if res is None:
        return None
    if res[0] == 0:
        lines = [ln.strip() for ln in res[1].decode("utf-8", errors="replace").splitlines() if ln.strip()]
        if len(lines) == 2 and _HEX_OID_RE.fullmatch(lines[0]) and _HEX_OID_RE.fullmatch(lines[1]):
            return lines[0].lower(), lines[1].lower()
        return None
    # Distinguish unborn branch from corrupt/failed repository.
    sym = _safe_invoke_runner(runner, ["git", "-C", toplevel, "symbolic-ref", "-q", "HEAD"])
    if sym is not None and sym[0] == 0:
        return "", ""
    return None


def _parse_cached_raw_z(raw: bytes) -> tuple[tuple[str, str, str], ...]:
    if not raw:
        return ()
    tokens = raw.split(b"\x00")
    entries: list[tuple[str, str, str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        meta = tokens[i]
        if not meta:
            i += 1
            continue
        if not meta.startswith(b":") or i + 1 >= n:
            i += 1
            continue
        header = meta[1:].decode("utf-8", errors="replace").split()
        if len(header) < 5:
            i += 2
            continue
        new_oid = header[3].lower()
        status = header[4].upper()
        first_path = tokens[i + 1].decode("utf-8", errors="replace")
        if status.startswith(("R", "C")) and i + 2 < n:
            dest_path = tokens[i + 2].decode("utf-8", errors="replace")
            if dest_path:
                entries.append((dest_path.replace("\\", "/"), status[:1], new_oid))
            i += 3
        else:
            if first_path:
                entries.append((first_path.replace("\\", "/"), status[:1], new_oid))
            i += 2
    entries.sort()
    return tuple(entries)


def _parse_ls_files_stage_z(raw: bytes, *, unmerged_only: bool) -> Any:
    if not raw:
        return ()
    by_path: dict[str, list[tuple[int, str, str]]] = {}
    staged_unborn: list[tuple[str, str, str]] = []
    for rec in raw.split(b"\x00"):
        if not rec or b"\t" not in rec:
            continue
        meta_b, path_b = rec.split(b"\t", 1)
        parts = meta_b.decode("utf-8", errors="replace").split()
        rel_path = path_b.decode("utf-8", errors="replace").replace("\\", "/")
        if len(parts) < 3 or not rel_path:
            continue
        mode, oid, stage_s = parts[0], parts[1].lower(), parts[2]
        try:
            stage = int(stage_s)
        except ValueError:
            continue
        if unmerged_only:
            if stage > 0:
                by_path.setdefault(rel_path, []).append((stage, mode, oid))
        elif stage == 0:
            staged_unborn.append((rel_path, "A", oid))

    if unmerged_only:
        return tuple(
            (rel, tuple(sorted(stages)))
            for rel, stages in sorted(by_path.items())
        )
    staged_unborn.sort()
    return tuple(staged_unborn)


def _probe_index_state(
    toplevel: str,
    head_sha: str,
    runner: GitRunner,
) -> tuple[
    tuple[tuple[str, str, str], ...],
    tuple[tuple[str, tuple[tuple[int, str, str], ...]], ...],
] | None:
    if head_sha:
        cached_res = _safe_invoke_runner(
            runner,
            ["git", "-C", toplevel, "diff", "--cached", "--raw", "-z", "--no-renames", head_sha],
        )
        if cached_res is None or cached_res[0] != 0:
            return None
        cached = _parse_cached_raw_z(cached_res[1])
    else:
        stage_res = _safe_invoke_runner(runner, ["git", "-C", toplevel, "ls-files", "--stage", "-z"])
        if stage_res is None or stage_res[0] != 0:
            return None
        cached = _parse_ls_files_stage_z(stage_res[1], unmerged_only=False)

    unmerged_res = _safe_invoke_runner(runner, ["git", "-C", toplevel, "ls-files", "--unmerged", "-z"])
    if unmerged_res is None or unmerged_res[0] != 0:
        return None
    unmerged = _parse_ls_files_stage_z(unmerged_res[1], unmerged_only=True)
    return cached, unmerged


def capture_worktree_baseline(
    tool_name: str,
    args: dict[str, Any] | None,
    *,
    authorized_worktrees: tuple[str, ...] = (),
    requested_paths: tuple[str, ...] = (),
    runner: GitRunner | None = None,
) -> WorktreeSnapshot | None:
    """Capture pre-tool baseline Git state on an authorized worktree candidate."""
    selected = str(tool_name or "").strip().lower()
    if ":" in selected:
        selected = selected.rsplit(":", 1)[-1]
    if selected != "terminal" or not isinstance(args, dict):
        return None
    command = str(args.get("command") or "").strip()
    if not command:
        return None

    candidate = _parse_worktree_candidate(command, args)
    if candidate is None:
        return None
    candidate_kind, target_dir = candidate
    git_runner = runner or _run_git_readonly

    identity = _probe_repo_identity(target_dir, git_runner)
    if identity is None:
        return None
    toplevel, git_dir, git_common_dir, is_linked = identity

    if not _target_is_authorized(
        toplevel=toplevel,
        is_linked_worktree=is_linked,
        authorized_worktrees=authorized_worktrees,
        requested_paths=requested_paths,
    ):
        return None

    head_pair = _probe_head_and_tree(toplevel, git_runner)
    if head_pair is None:
        return None
    head_sha, head_tree_sha = head_pair

    index_state = _probe_index_state(toplevel, head_sha, git_runner)
    if index_state is None:
        return None
    cached_entries, unmerged_entries = index_state

    return WorktreeSnapshot(
        toplevel=toplevel,
        git_dir=git_dir,
        git_common_dir=git_common_dir,
        is_linked_worktree=is_linked,
        head_sha=head_sha,
        head_tree_sha=head_tree_sha,
        cached_entries=cached_entries,
        unmerged_entries=unmerged_entries,
        candidate_kind=candidate_kind,
    )


def terminal_command_succeeded(
    *,
    status: str,
    result: Any = "",
    error_message: str = "",
    exit_code: Any = None,
) -> bool:
    """Fail-closed command success check across status, exit_code, and JSON envelopes."""
    norm_status = str(status or "").strip().lower()
    if norm_status in {"error", "failed", "blocked", "failure"}:
        return False
    if error_message and str(error_message).strip():
        return False
    if exit_code is not None and (type(exit_code) is not int or exit_code != 0):
        return False

    envelope = result if isinstance(result, dict) else None
    if envelope is None and isinstance(result, (str, bytes, bytearray)):
        raw_str = result.decode("utf-8", errors="replace") if isinstance(result, (bytes, bytearray)) else result
        stripped = raw_str.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                envelope = parsed if isinstance(parsed, dict) else None
            except (ValueError, TypeError):
                try:
                    parsed_lit = ast.literal_eval(stripped)
                    envelope = parsed_lit if isinstance(parsed_lit, dict) else None
                except (ValueError, SyntaxError, TypeError):
                    envelope = None
    if isinstance(envelope, dict) and ("exit_code" in envelope or "error" in envelope or "returncode" in envelope):
        if envelope.get("error"):
            return False
        for code_key in ("exit_code", "returncode"):
            if code_key in envelope:
                code = envelope.get(code_key)
                if type(code) is not int or code != 0:
                    return False
    return True


def _is_relative_scratch_path(rel_path: str) -> bool:
    pure = PurePosixPath(rel_path.replace("\\", "/").lstrip("/"))
    name = pure.name.casefold()
    if not name or name in SCRATCH_NAMES:
        return True
    if name.startswith(("tmp_", "scratch_", "repro_", "debug_")):
        return True
    return any(part.casefold() in _SCRATCH_SEGMENTS for part in pure.parts)


def _parse_diff_name_status_z(raw: bytes) -> list[tuple[str, bool]]:
    if not raw:
        return []
    tokens = raw.split(b"\x00")
    items: list[tuple[str, bool]] = []
    i = 0
    n = len(tokens)
    while i < n:
        st_b = tokens[i]
        if not st_b:
            i += 1
            continue
        st = st_b.decode("utf-8", errors="replace").strip().upper()
        if st.startswith(("R", "C")) and i + 2 < n:
            dest = tokens[i + 2].decode("utf-8", errors="replace").replace("\\", "/")
            if dest:
                items.append((dest, False))
            i += 3
        elif i + 1 < n:
            rel = tokens[i + 1].decode("utf-8", errors="replace").replace("\\", "/")
            if rel:
                items.append((rel, st.startswith("D")))
            i += 2
        else:
            break
    return items


def _filter_verified_paths(
    toplevel: str,
    changed_rel_items: list[tuple[str, bool]],
    requested_paths: tuple[str, ...],
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    non_scratch = [
        (rel, is_del)
        for rel, is_del in changed_rel_items
        if not _is_relative_scratch_path(rel) and not is_harness_path(rel)
    ]
    if not non_scratch:
        return "scratch_only_changes", (), ()

    abs_items = [(str(Path(toplevel) / Path(rel)), is_del) for rel, is_del in non_scratch]
    if requested_paths:
        relevant_items = [
            (abs_p, is_del)
            for abs_p, is_del in abs_items
            if changed_paths_relevant([abs_p], requested_paths)
        ]
        if not relevant_items:
            return "irrelevant_paths", (), ()
    else:
        relevant_items = abs_items

    verified_paths = tuple(dict.fromkeys(abs_p for abs_p, _ in relevant_items))
    non_deleted_paths = tuple(dict.fromkeys(abs_p for abs_p, is_del in relevant_items if not is_del))
    return "", verified_paths, non_deleted_paths


def verify_worktree_transition(
    baseline: WorktreeSnapshot,
    *,
    command_succeeded: bool,
    requested_paths: tuple[str, ...] = (),
    runner: GitRunner | None = None,
) -> WorktreeTransition:
    """Verify on-disk post-tool Git state transition against pre-tool baseline."""
    if not command_succeeded:
        return WorktreeTransition(
            verified=False,
            reason="command_failed",
            toplevel=baseline.toplevel,
            old_head_sha=baseline.head_sha,
        )

    git_runner = runner or _run_git_readonly
    identity = _probe_repo_identity(baseline.toplevel, git_runner)
    if identity is None:
        return WorktreeTransition(
            verified=False,
            reason="git_probe_failed",
            toplevel=baseline.toplevel,
            old_head_sha=baseline.head_sha,
        )
    post_toplevel, post_git_dir, post_common_dir, _ = identity
    if (
        _canonical_key(post_toplevel) != _canonical_key(baseline.toplevel)
        or _canonical_key(post_git_dir) != _canonical_key(baseline.git_dir)
        or _canonical_key(post_common_dir) != _canonical_key(baseline.git_common_dir)
    ):
        return WorktreeTransition(
            verified=False,
            reason="worktree_identity_changed",
            toplevel=baseline.toplevel,
            old_head_sha=baseline.head_sha,
        )

    head_pair = _probe_head_and_tree(baseline.toplevel, git_runner)
    if head_pair is None:
        return WorktreeTransition(
            verified=False,
            reason="git_probe_failed",
            toplevel=baseline.toplevel,
            old_head_sha=baseline.head_sha,
        )
    post_head_sha, post_tree_sha = head_pair

    # Case 1: Commit / merge / rebase / cherry-pick / seal advanced HEAD
    if post_head_sha != baseline.head_sha:
        if not post_head_sha or not _HEX_OID_RE.fullmatch(post_head_sha):
            return WorktreeTransition(
                verified=False,
                reason="unchanged_git_state",
                toplevel=baseline.toplevel,
                old_head_sha=baseline.head_sha,
                new_head_sha=post_head_sha,
            )
        if post_tree_sha == baseline.head_tree_sha or post_tree_sha in {EMPTY_TREE_SHA1, EMPTY_TREE_SHA256}:
            return WorktreeTransition(
                verified=False,
                reason="empty_commit_tree",
                toplevel=baseline.toplevel,
                old_head_sha=baseline.head_sha,
                new_head_sha=post_head_sha,
            )

        if baseline.head_sha:
            diff_res = _safe_invoke_runner(
                git_runner,
                [
                    "git",
                    "-C",
                    baseline.toplevel,
                    "diff",
                    "--name-status",
                    "-z",
                    "--no-renames",
                    baseline.head_sha,
                    post_head_sha,
                ],
            )
            if diff_res is None or diff_res[0] != 0:
                return WorktreeTransition(
                    verified=False,
                    reason="git_probe_failed",
                    toplevel=baseline.toplevel,
                    old_head_sha=baseline.head_sha,
                    new_head_sha=post_head_sha,
                )
            changed_items = _parse_diff_name_status_z(diff_res[1])
        else:
            tree_res = _safe_invoke_runner(
                git_runner,
                ["git", "-C", baseline.toplevel, "ls-tree", "-r", "--name-only", "-z", post_head_sha],
            )
            if tree_res is None or tree_res[0] != 0:
                return WorktreeTransition(
                    verified=False,
                    reason="git_probe_failed",
                    toplevel=baseline.toplevel,
                    old_head_sha=baseline.head_sha,
                    new_head_sha=post_head_sha,
                )
            changed_items = [
                (p.decode("utf-8", errors="replace").replace("\\", "/"), False)
                for p in tree_res[1].split(b"\x00")
                if p
            ]

        if not changed_items:
            return WorktreeTransition(
                verified=False,
                reason="empty_commit_tree",
                toplevel=baseline.toplevel,
                old_head_sha=baseline.head_sha,
                new_head_sha=post_head_sha,
            )

        err_reason, verified_paths, non_deleted_paths = _filter_verified_paths(
            baseline.toplevel, changed_items, requested_paths
        )
        if err_reason:
            return WorktreeTransition(
                verified=False,
                reason=err_reason,
                toplevel=baseline.toplevel,
                old_head_sha=baseline.head_sha,
                new_head_sha=post_head_sha,
            )
        return WorktreeTransition(
            verified=True,
            reason="verified_commit",
            transition_kind="commit",
            toplevel=baseline.toplevel,
            old_head_sha=baseline.head_sha,
            new_head_sha=post_head_sha,
            verified_paths=verified_paths,
            non_deleted_paths=non_deleted_paths,
        )

    # Case 2: Index staging or unmerged conflict resolution without advancing HEAD
    post_index = _probe_index_state(baseline.toplevel, post_head_sha, git_runner)
    if post_index is None:
        return WorktreeTransition(
            verified=False,
            reason="git_probe_failed",
            toplevel=baseline.toplevel,
            old_head_sha=baseline.head_sha,
            new_head_sha=post_head_sha,
        )
    post_cached, post_unmerged = post_index
    if post_cached == baseline.cached_entries and post_unmerged == baseline.unmerged_entries:
        return WorktreeTransition(
            verified=False,
            reason="unchanged_git_state",
            toplevel=baseline.toplevel,
            old_head_sha=baseline.head_sha,
            new_head_sha=post_head_sha,
        )

    pre_cached_map = {rel: (st, oid) for rel, st, oid in baseline.cached_entries}
    post_cached_map = {rel: (st, oid) for rel, st, oid in post_cached}
    pre_unmerged_paths = {rel for rel, _stages in baseline.unmerged_entries}
    post_unmerged_paths = {rel for rel, _stages in post_unmerged}

    forward_items: list[tuple[str, bool]] = []
    seen_rel: set[str] = set()
    for rel, (st, oid) in post_cached_map.items():
        if rel not in pre_cached_map or pre_cached_map[rel] != (st, oid):
            forward_items.append((rel, st.startswith("D")))
            seen_rel.add(rel)

    for rel in sorted(pre_unmerged_paths - post_unmerged_paths):
        if rel not in seen_rel:
            is_del = not (Path(baseline.toplevel) / Path(rel)).exists()
            forward_items.append((rel, is_del))
            seen_rel.add(rel)

    if not forward_items:
        return WorktreeTransition(
            verified=False,
            reason="unchanged_git_state",
            toplevel=baseline.toplevel,
            old_head_sha=baseline.head_sha,
            new_head_sha=post_head_sha,
        )

    err_reason, verified_paths, non_deleted_paths = _filter_verified_paths(
        baseline.toplevel, forward_items, requested_paths
    )
    if err_reason:
        return WorktreeTransition(
            verified=False,
            reason=err_reason,
            toplevel=baseline.toplevel,
            old_head_sha=baseline.head_sha,
            new_head_sha=post_head_sha,
        )
    return WorktreeTransition(
        verified=True,
        reason="verified_stage",
        transition_kind="stage",
        toplevel=baseline.toplevel,
        old_head_sha=baseline.head_sha,
        new_head_sha=post_head_sha,
        verified_paths=verified_paths,
        non_deleted_paths=non_deleted_paths,
    )
