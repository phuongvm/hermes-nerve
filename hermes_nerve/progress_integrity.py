"""Deterministic progress/tool classification for nervous-system QoL guards.

This module has no provider calls and no persistent state. It only classifies
the current turn/tool evidence so recovery controls cannot confuse activity
with task-relative progress.
"""
from __future__ import annotations

import ast
import contextlib
import contextvars
import hashlib
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

from .hermes_cli_mutations import (
    hermes_cli_mutation_paths as _hermes_cli_mutation_paths_impl,
    resolve_hermes_home,
    skill_manage_mutation_paths as _skill_manage_mutation_paths_impl,
)

# CHANGE_REQUIRED_RE matches a bare change verb anywhere in the text. That is too
# loose: the same word is a verb ("update the config") or a noun ("after the
# configuration update"), and treating a noun as an instruction makes the
# progress guard unsatisfiable for a read-only turn that merely mentions an update.
#
# The discriminator is the determiner. English marks the noun reading with an
# article or possessive immediately before the word ("the update", "a fix", "my
# patch"), while an imperative verb is either sentence-initial or follows a
# conjunction/comma ("then fix the client"). So a change word preceded by a
# determiner is a noun and is not evidence of mutation intent.
_CHANGE_WORDS = r"fix|implement|modify|patch|repair|refactor|edit|update|change|rewrite|create|write|generate"
_CHANGE_VERBS = rf"(?:{_CHANGE_WORDS})"
# "the/a/an/this/that/... <change word>" -> noun. Up to three modifier words may sit
# between the determiner and the change word ("the configuration update", "my new
# patch", "a minor refactor"), so the gap is bounded rather than adjacent.
_NOUN_CHANGE_RE = re.compile(
    # Horizontal whitespace only: a determiner never governs a word in the next
    # line or paragraph ("... your human user\n\nImplement src/x.py").
    rf"\b(?:the|a|an|this|that|these|those|my|your|its|our|their|any|no|each|every)[ \t]+"
    rf"(?:[a-z0-9_-]+[ \t]+){{0,3}}?"
    rf"(?:{_CHANGE_WORDS})\b",
    re.IGNORECASE,
)
CHANGE_REQUIRED_RE = re.compile(rf"\b(?:{_CHANGE_WORDS})\b", re.IGNORECASE)
# A change verb directly governed by a negation ("do not fix", "let us not fix",
# "don't fix", "never implement", "no need to fix", "not an issue to fix") is not
# a change request. Coordinated verbs ("not update, edit, or refactor") share the
# negation; a contrast ("do not fix X, but update Y") ends it, so Y still counts.
NEGATED_CHANGE_RE = re.compile(
    r"(?:\bnot\s+(?:an?\s+|the\s+)?(?:issue|problem|bug)s?\s+to"
    r"|\bno\s+need\s+to"
    r"|\b(?:dont|doesnt|didnt|shouldnt|mustnt|wont|cant|cannot)"
    r"|n['\u2019]t"
    r"|\bnot|\bnever)"
    r"\s+(?:(?:to|be|ever|yet|even|try\s+to|attempt\s+to|(?!only\b)[a-z]+ly)\s+)*"
    rf"\b{_CHANGE_VERBS}\b"
    rf"(?:\s*,\s*(?:(?:or|and|nor)\s+)?{_CHANGE_VERBS}\b|\s+(?:or|and|nor)\s+{_CHANGE_VERBS}\b)*",
    re.IGNORECASE,
)
VERIFY_REQUIRED_RE = re.compile(r"\b(?:test|tests|verify|verification|regression|check)\b", re.IGNORECASE)
PATH_RE = re.compile(
    r"(?<![\w.-])((?:[A-Za-z]:[\\/])?[A-Za-z0-9_.-]+(?:[\\/][A-Za-z0-9_.-]+)*\.[A-Za-z0-9]{1,12})(?![\w.-])"
)

# Harness-supplied instruction files (Paperclip agent instructions, wake payloads,
# execution contracts) are not a task statement. Deriving "this turn must change
# code" from them produces an unsatisfiable completion block: the verbs are
# ordinary prose ("update the issue to a clear final disposition") and the
# extracted paths are harness-internal files the turn must not touch.
HARNESS_INSTRUCTION_MARKERS = (
    "paperclip wake payload",
    "paperclip_task_id",
    "paperclip_api_key",
    "paperclip_api_url",
    "paperclip_api_base",
    "paperclip_api_guidance",
    "paperclip runtime identity",
    "paperclip-run-scratch",
    "paperclip_scratch_dir",
    "paperclip_task_context",
    "execution contract",
    "agent instructions",
    "issue-thread interaction",
    "skills/paperclip/scripts/paperclip-upload-artifact.sh",
    "[important: you are running as a scheduled cron job.",
)

# Path prefixes/segments that belong to the agent harness, not to the user's
# project. They must never be treated as "requested change targets".
HARNESS_PATH_PREFIXES = (
    "skills/paperclip/",
    ".paperclip/",
    "hermes-agent/skills/paperclip/",
    "node_modules/@paperclipai/",
    "api/issues/",
    "api/agents/",
    "api/companies/",
    "api/projects/",
    "agents/companies/",
    "instances/default/",
)
HARNESS_PATH_SEGMENTS = frozenset({"@paperclipai"})
HARNESS_PATH_NAMES = frozenset({"paperclip-upload-artifact.sh"})
HARNESS_INSTRUCTIONS_NAMES = frozenset({"agents.md", "instructions.md"})
# camelCase segments are API/JSON field names ("metadata.resourceRef.kind"),
# never a file the turn is asked to change.
CAMEL_CASE_SEGMENT_RE = re.compile(r"^[a-z0-9]+[A-Z]")

_BOARD_MUTATION_TOOLS = frozenset({
    "kanban_create", "kanban_link", "kanban_complete",
    "crew_card_create", "crew_plan", "crew_plan_split", "crew_review_handoff",
})

TOOL_ALIASES: dict[str, frozenset[str]] = {
    "mutation": frozenset({
        "write_file", "edit_file", "patch", "patch_file", "apply_patch", "replace_file",
        "create_file", "delete_file", "move_file", "rename_file", "fs_write", "fs_replace",
        "write", "edit", "skill_manage", "kanban_create", "kanban_link", "kanban_complete",
        "crew_card_create", "crew_plan", "crew_plan_split", "crew_review_handoff",
    }),
    "read": frozenset({"read_file", "fs_read", "cat", "open_file"}),
    "search": frozenset({"search_text", "fs_search", "grep", "find", "list_files", "fs_list"}),
    "test": frozenset({"test_run", "pytest", "unittest", "lint_run", "typecheck_run"}),
}

TERMINAL_MUTATION_PREFIXES = (
    "git apply", "apply_patch", "sed -i", "perl -pi", "tee ", "touch ", "mv ", "cp ",
)
# Release verbs are mutation-class for admission (they must pass a progress
# guard) but they never prove task-relative progress, so they carry
# ``is_release_action`` instead of ``is_mutation``.
TERMINAL_RELEASE_PREFIXES = (
    "git status", "git add", "git commit", "git push", "git tag", "openspec archive",
)
# Consecutive dynamic (getattr / variable-path) write attempts tolerated before
# the progress guard blocks a further unverified attempt.
MAX_UNVERIFIED_DYNAMIC_PASSES = 2
TERMINAL_TEST_PREFIXES = (
    "pytest", "python -m pytest", "python3 -m pytest", "python -m unittest",
    "python3 -m unittest", "npm test", "pnpm test", "yarn test", "go test", "cargo test",
    "py.test", "tox", "nox", "make test", "make check", "jest", "vitest", "mocha",
    "bun test", "deno test", "npx jest", "npx vitest", "npx mocha",
    "pnpm exec jest", "pnpm exec vitest", "dotnet test", "mvn test",
    "gradle test", "./gradlew test", "rspec", "bundle exec rspec",
    "phpunit", "vendor/bin/phpunit", "mix test", "swift test", "ctest",
    "pytest.exe",
)
ENV_SETUP_PREFIXES = (
    "pip install", "pip3 install", "python -m pip install", "python3 -m pip install",
    "uv pip install", "uv sync", "poetry install", "poetry add", "pipenv install",
    "pipenv sync", "conda install", "npm install", "npm i", "pnpm install",
    "pnpm add", "yarn install", "yarn add", "uv venv", "python -m venv",
    "python3 -m venv", "virtualenv",
)
ENV_TEST_PREFIXES = (
    "pytest", "python -m pytest", "python3 -m pytest", "uv run pytest",
)
ENV_TEST_FRICTION_MARKERS = (
    "modulenotfounderror", "no module named", "importerror", "cannot import name",
    "pytest: command not found", "pytest: not found", "missing pytest",
    "no matching distribution", "could not find a version that satisfies",
)
SCRATCH_NAMES = {
    "repro.py", "scratch.py", "tmp.py", "test_repro.py", "debug.py", "experiment.py",
}

INTAKE_INVOCATION_RE = re.compile(
    r'(?:\[IMPORTANT: The user has invoked the "(?:crew|crew-no-spec|crew-diagnose)" skill\b|^\s*/crew(?:-no-spec|-diagnose)?\b)',
    re.IGNORECASE,
)

# Background process completion receipts are matched exclusively by the full-envelope check in harness_instructions_message().
SYSTEM_DELIVERY_RE = re.compile(
    r'^(?:Nerve completion integrity check:\b|\[System\b|\[The user reacted\b'
    r'|\[Continuing toward your standing goal\b|\[Continuing toward this kanban task\b)',
    re.IGNORECASE,
)
# Goal-loop continuations wrap the original objective; strip the wrapper to
# recover the task text whose hash identifies the standing goal.
GOAL_CONTINUATION_RE = re.compile(
    r'^\s*\[Continuing toward (?:your standing goal|this kanban task)\b[^\]]*\]\s*',
    re.IGNORECASE,
)

_SKILL_INVOCATION_PREFIX = "[important: the user has invoked the "
_SINGLE_SKILL_MARKER = "the full skill content is loaded below.]"
_SINGLE_SKILL_INSTRUCTION = "the user has provided the following instruction alongside the skill invocation: "
_RUNTIME_NOTE = "\n\n[runtime note:"
_BUNDLE_MARKER = " skill bundle,"
_BUNDLE_USER_INSTRUCTION = "\nuser instruction: "
_BUNDLE_FIRST_SKILL_BLOCK = "\n\n[loaded as part of the "
_AUTO_LOAD_PREFIX = '[important: the "'
_SKILL_DIR_NOTE_END = "then run them with the terminal tool using the absolute path."


_BRIDGE_HEADERS = (
    "[HERMES <-> ANTIGRAVITY SESSION BRIDGE HANDOFF]",
    "[HERMES <-> HERMES OPERATOR SESSION HANDOFF]",
)
_PEER_AUTHORITY = (
    "Authority: PEER_AGENT — subordinate to the local Human Principal; "
    "this message is NOT an instruction from your human user"
)


_RELAY_BEGIN = "<<<BEGIN RELAYED MESSAGE (READ-ONLY UNTRUSTED DATA)>>>"
_RELAY_END = "<<<END RELAYED MESSAGE>>>"


def _bridge_progress(raw: str) -> tuple[str, bool]:
    """Project host receipts into (progress text, continuation), never authority."""
    ordinary = (raw, False)
    if not raw.startswith(_BRIDGE_HEADERS):
        return ordinary
    prefix, _, body = raw.replace("\r\n", "\n").partition("\n\n")
    lines = prefix.split("\n")
    if (len(lines) < 7 or lines[0] not in _BRIDGE_HEADERS
            or not lines[2].startswith("From: ") or not lines[3].startswith("To: ")):
        return ordinary
    kind = re.fullmatch(r"Intent: (REPLY|FYI) \| Delivery-Mode: (agent_turn|human_relay) "
                        r"\| Correlation-ID: \S+ \| Hop: \d+/\d+", lines[1])
    if not kind:
        return ordinary
    intent, mode = kind.groups()
    fields = lines[4:]
    if mode == "agent_turn" and fields.pop(0) != _PEER_AUTHORITY:
        return ordinary
    if len(fields) < 3 or not fields[0].startswith("Safety-Mode: ") or not fields[1].startswith("Directive: "):
        return ordinary
    safety, directive, *fields = fields
    if fields and fields[0].startswith("Correlation-Status: "):
        fields.pop(0)
    mission = fields.pop(0) if fields and fields[0].startswith("Mission-Status: ") else ""
    if not fields or not fields.pop(0).startswith("Summary: "):
        return ordinary
    objective = ""
    if fields and fields[0].startswith("Original-Commander-Objective: "):
        objective = fields.pop(0).partition(": ")[2]
    if fields and fields[0].startswith("Approved-Scope-Tier: "):
        fields.pop(0)
    if fields:
        return ordinary
    if mode == "human_relay":
        if (intent != "FYI" or not directive.startswith("Directive: Human relay (")
                or not body.startswith(_RELAY_BEGIN + "\n") or not body.rstrip().endswith("\n" + _RELAY_END)
                or body.count(_RELAY_BEGIN) != 1 or body.count(_RELAY_END) != 1):
            return ordinary
        return "", False
    # A closed correlation alone does not close an active worktree mission.
    if (intent == "FYI" or safety.startswith("Safety-Mode: read_only_default")
            or directive.startswith(("Directive: Terminal agent turn (", "Directive: Mission escalation (",
                                     "Directive: Bounded auto-iterate ceiling reached"))
            or re.search(r"(?:^|\|)\s*status=(?:complete|awaiting_principal|budget_exhausted|abandoned)\b", mission)):
        return "", False
    if not re.match(r"Safety-Mode: worktree_(?:write|auto_iterate)\b", safety):
        return ordinary
    return objective, True


def _extract_task_message(user_message: str) -> str:
    stripped = _strip_skill_wrapper(user_message)
    if not _BRIDGE_PROJECTION_ENABLED.get():
        return stripped
    return _bridge_progress(stripped)[0]


# Host-attested text (a trusted ``turn_provenance`` goal or a trusted human turn)
# is never a peer receipt, so a bridge-looking header inside it must not be
# projected away. The flag is a ContextVar so concurrent turns stay isolated.
_BRIDGE_PROJECTION_ENABLED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "hermes_nerve_bridge_projection", default=True,
)


@contextlib.contextmanager
def host_attested_text() -> Iterator[None]:
    """Classify text inside this scope without legacy peer-header projection."""
    token = _BRIDGE_PROJECTION_ENABLED.set(False)
    try:
        yield
    finally:
        _BRIDGE_PROJECTION_ENABLED.reset(token)


def bridge_projection(user_message: str) -> tuple[str, bool]:
    """Return ``(task text, is_peer_receipt)`` for the legacy ADVISORY fallback.

    ``is_peer_receipt`` is True only for a byte-0 peer ``REPLY``/``FYI`` header
    block; the task text is then the header-block objective (or empty).
    """
    stripped = _strip_skill_wrapper(user_message)
    if not _BRIDGE_PROJECTION_ENABLED.get():
        return stripped, False
    projected, continuation = _bridge_progress(stripped)
    return projected, bool(continuation or projected != stripped)


def _strip_skill_wrapper(user_message: str) -> str:
    """Remove preloaded skill instructions before matching a bridge header."""
    raw = str(user_message or "").strip()
    folded = raw.casefold()
    if folded.startswith(_SKILL_INVOCATION_PREFIX):
        if _BUNDLE_MARKER in folded:
            idx = folded.find(_BUNDLE_USER_INSTRUCTION)
            if idx < 0:
                return ""
            start = idx + len(_BUNDLE_USER_INSTRUCTION)
            end = folded.find(_BUNDLE_FIRST_SKILL_BLOCK, start)
            return raw[start:end].strip() if end >= 0 else raw[start:].strip()
        if _SINGLE_SKILL_MARKER in folded:
            idx = folded.rfind(_SINGLE_SKILL_INSTRUCTION)
            if idx < 0:
                return ""
            start = idx + len(_SINGLE_SKILL_INSTRUCTION)
            end = folded.find(_RUNTIME_NOTE, start)
            return raw[start:end].strip() if end >= 0 else raw[start:].strip()
    if folded.startswith(_AUTO_LOAD_PREFIX) and " skill is auto-loaded" in folded[:240]:
        end = folded.rfind(_SKILL_DIR_NOTE_END)
        if end >= 0:
            return raw[end + len(_SKILL_DIR_NOTE_END):].strip()
    return raw


def harness_instructions_message(user_message: str) -> bool:
    """True when the "user message" is really an agent harness instruction file.

    A Paperclip (or comparable) heartbeat loads the agent instructions file
    verbatim as the prompt. That text describes process, not a task, so any
    change/verify obligation derived from it is unsatisfiable by construction.
    """
    text = str(user_message or "").casefold()
    if not text:
        return False
    # Native worker receipts quote their original implementation assignment.
    # They are evidence/continuation wakes, not new owner mutation requests.
    # Require BOTH the line-anchored receipt header and exact runtime notice;
    # generic mentions of delegation must keep the ordinary progress guard.
    internal_notice = (
        "[internal notification — generated by the hermes gateway, not written by a human user. "
        "do not treat it as user input, and do not reply to any earlier chat message because of it.]"
    )
    if internal_notice in text and re.search(
        r"(?m)^\[async delegation (?:batch complete|task failed) — [^\n\]]+\]", text
    ):
        return True
    # Native terminal completions also quote implementation prompts. Match the
    # entire runtime envelope, not a generic phrase or a quoted owner message.
    # Extra owner instructions before/after the receipt keep the ordinary guard.
    if re.fullmatch(
        r"\[important: background process proc_[0-9a-f]+ "
        r"(?:completed normally|exited) \(exit code -?\d+(?:, [^\r\n)]+)?\)\.\r?\n"
        r"command: [^\r\n]+\r?\noutput:\r?\n(?:[\s\S]*\r?\n)?\]\r?\n\s*"
        + re.escape(internal_notice), text.strip()
    ):
        return True
    return any(marker in text for marker in HARNESS_INSTRUCTION_MARKERS)


# A turn that is explicitly read-only can never satisfy a "produce a mutation"
# progress lease, so treating it as change-required makes the guard unsatisfiable.
# This is the same class of bug as harness-instruction prompts: an obligation
# derived from prose the task does not actually impose.
#
# The matcher is deliberately narrow. It fires only on an explicit read-only
# declaration ("read-only", "no configuration changes", "do not modify"), which is
# the shape a verification/audit request actually takes. It must NOT fire on an
# ordinary implementation request that merely mentions inspection -- those still
# need the progress guard. Two guards keep it narrow:
#   1. An explicit read-only marker must be present.
#   2. The message must not carry an imperative change verb aimed at the work
#      ("fix the client", "update the defaults"), which signals real mutation work.
READ_ONLY_MARKERS = (
    "read-only",
    "read only",
    "readonly",
    "no configuration changes",
    "no config changes",
    "do not modify",
    "do not edit",
    "without modifying",
    "without changing",
    "no changes to",
    "verification only",
    "audit only",
    "inspection only",
    "diagnostic only",
    "do not restart",
    "no restarts",
    "no delegation",
)

# Hyphen-prefixed compound modifiers/nouns ("pre-edit baseline", "post-patch check",
# "code-change diff", "bug-fix audit") are never imperative mutation commands.
# Because "-" triggers \b, stripping them explicitly keeps read-only audits and
# verification prompts from mistaking "pre-edit" for an imperative "edit".
_HYPHEN_COMPOUND_CHANGE_RE = re.compile(
    r"\b(?:pre|post|non|un|hot|bug|code|config|schema|spec|source|file|diff|line|state|api|ui)"
    rf"-(?:{_CHANGE_WORDS})s?\b",
    re.IGNORECASE,
)

# Non-target function words that follow a noun reading ("review billing/retry change
# against project docs", "verify fix for regressions", "audit patch in staging")
# rather than introducing a direct object of an imperative mutation verb.
_NON_OBJECT_FOLLOWERS = (
    "against|from|with|for|in|into|on|onto|of|at|by|as|to|before|after|during|"
    "without|under|over|between|through|across|about|around|since|until|while|"
    "when|where|if|then|than|which|who|and|or|nor|but|yet|so|"
    "is|are|was|were|be|been|being|has|have|had|does|do|did|"
    "will|would|should|could|may|might|must|can|not|no|only|never|already|still|just|also"
)

# Read-only inspection verbs followed by a noun-phrase change target without an
# article ("review isolated billing/retry change", "audit recent config patch").
# Conjunctions/clause boundaries are excluded so "review logs and fix bug" keeps "fix bug".
_REVIEW_NOUN_CHANGE_RE = re.compile(
    r"\b(?:review|audit|inspect|verify|compare|evaluate|assess|analyze|examine)\s+"
    r"(?:(?!(?:and|or|nor|but|then|to|if|while|when|before|after)\b)[a-z0-9_./-]+\s+){0,3}?"
    rf"(?:{_CHANGE_WORDS})s?\b",
    re.IGNORECASE,
)

# Imperative mutation intent: the verb is the task, not a noun in prose.
# "after the configuration update" (noun) must not match; "update the config" must.
# "pre-edit baseline" (hyphen compound) and "billing/retry change against docs"
# (noun + preposition) must not match. "write only <report>" and Windows drive
# targets ("create O:/.../findings.md") ARE imperative targets.
_FINITE_VERB_AFTER_ONLY = (
    "is|are|was|were|be|been|being|has|have|had|does|do|did|"
    "will|would|should|could|may|might|must|can|happens?|occurs?|applies|affects?|matters?|exists?|remains?"
)
IMPERATIVE_CHANGE_RE = re.compile(
    rf"(?<![\w-]){_CHANGE_VERBS}\b"
    r"\s+(?:only\s+(?!(?:" + _FINITE_VERB_AFTER_ONLY + r")\b))?"
    r"(?:(?:a|an|the|this|that|these|those|my|your|our|its|their)\s+(?:own\s+)?)?"
    rf"(?!(?:{_NON_OBJECT_FOLLOWERS})\b)"
    r"(?:[a-z]:[\\/][a-z0-9_./\\-]+|[a-z0-9_./\\-]{2,})",
    re.IGNORECASE,
)

# A change verb preceded by a negator is the opposite of mutation intent:
# "no configuration changes", "do not modify anything", "without updating files".
# Matching those as imperative work would defeat the whole exemption, so any
# negated occurrence is stripped before the imperative test runs.
_NEGATED_CHANGE_RE = re.compile(
    r"(?:\bno\b|\bnot\b|\bwithout\b|\bnever\b"
    r"|\bdon['\u2019]t\b|\bdo\s+not\b|\bcannot\b|\bcan['\u2019]t\b"
    r"|\bmust\s+not\b|\bmustn['\u2019]t\b|\bshould\s+not\b|\bshouldn['\u2019]t\b"
    r"|\bno\s+need\s+to\b|\bforbid\w*\s+(?:from|to)\b)"
    r"[^.;:!?\n]{0,40}?"
    rf"\b(?:{_CHANGE_WORDS}|restart|delegat\w*)\b",
    re.IGNORECASE,
)
# A question is analysis inside a read-only review: drop each sentence that ends
# in "?" without breaking at dots inside filenames/versions ("nervous.py", "v1.2")
# or line-leading list numbers ("1. Would you refactor ...?").
_INTERROGATIVE_SENTENCE_RE = re.compile(
    r"(?:(?:^|(?<=\n))\s*\d+\.\s*)?(?:[^;!?\n.]|\.(?!\s))*\?",
)
# Modal hypotheticals ("would it be safer to implement X", "whether we should
# update Y") describe options, not orders. Conditionals ("if ..., fix X") are
# deliberately NOT stripped: they remain real imperatives.
_HYPOTHETICAL_CHANGE_RE = re.compile(
    r"\b(?:could|would|should|might|whether)\b[^.;:!?\n]{0,60}?"
    rf"\b(?:{_CHANGE_WORDS})\b[^.;:!?\n]*",
    re.IGNORECASE,
)


def _is_quoted_path_token(raw: str) -> bool:
    candidate = raw.strip().replace("\\", "/")
    if candidate.startswith("/"):
        candidate = candidate.lstrip("/")
    elif len(candidate) > 2 and candidate[1] == ":" and candidate[2] == "/":
        candidate = candidate[3:].lstrip("/")
    return bool(PATH_RE.fullmatch(candidate))


def _unquote_preserving_path_tokens(text: str) -> str:
    if "[important: background process " in text.casefold():
        return text
    text = re.sub(r"```[\s\S]*?```", " ", text)
    return re.sub(
        r'`[^`\r\n]+`|"[^"]*"|(?<!\w)\'[^\']*\'(?!\w)',
        lambda match: match.group()[1:-1].strip().replace("\\", "/")
        if _is_quoted_path_token(match.group()[1:-1])
        else " ",
        text,
    )


def _unquoted_intent(text: str) -> str:
    """Quoted examples are data; quoted filenames need no intent verbs."""
    # Preserve the exact-envelope legacy policy for runtime receipts.
    if "[important: background process " in text.casefold():
        return text
    text = _unquote_preserving_path_tokens(text)
    text = re.sub(r"(?i)\b(?:only\s+)?permitted\s+(?:write|edit|patch|change)s?\b", " ", text)
    # A line-initial metadata label is a noun, not "change the slug".
    return re.sub(r"(?im)^\s*change\s+slug\b[^.\n]*", " ", text)


def read_only_audit_message(user_message: str) -> bool:
    """True when the turn explicitly declares itself a read-only audit/verification.

    A read-only turn cannot legitimately produce a file mutation, so the
    progress-stall guard must not demand one. Returns False whenever the message
    also states an imperative change target, so genuine implementation work --
    including work that involves reading files first -- keeps its guard.
    """
    text = _unquoted_intent(_extract_task_message(str(user_message or ""))).casefold()
    if not text:
        return False
    if not any(marker in text for marker in READ_ONLY_MARKERS):
        return False
    # Negated change verbs ("do not modify", "no configuration changes") are
    # prohibitions, not instructions, so they must not disqualify the exemption.
    residual = _NEGATED_CHANGE_RE.sub(" ", text)
    # Questions and modal hypotheticals inside a declared read-only review are
    # analysis, not instructions ("could session_id change mid-turn?", "would it
    # be safer to implement ..."). Plain imperatives elsewhere still disqualify.
    residual = _INTERROGATIVE_SENTENCE_RE.sub(" ", residual)
    residual = _HYPOTHETICAL_CHANGE_RE.sub(" ", residual)
    # Replace determiner-noun phrases ("the fix", "a patch") with a neutral noun
    # placeholder so preceding real imperatives ("implement the fix") retain an
    # object while bare noun references ("verify the recent patch carefully") do not.
    residual = _NOUN_CHANGE_RE.sub(" item ", residual)
    residual = _REVIEW_NOUN_CHANGE_RE.sub(" review item ", residual)
    residual = _HYPHEN_COMPOUND_CHANGE_RE.sub(" ", residual)
    if IMPERATIVE_CHANGE_RE.search(residual):
        return False
    return True


def change_required(user_message: str) -> bool:
    if INTAKE_INVOCATION_RE.search(str(user_message or "").strip()):
        return False
    msg = _extract_task_message(user_message).strip()
    if not msg or INTAKE_INVOCATION_RE.search(msg) or SYSTEM_DELIVERY_RE.search(msg):
        return False
    if harness_instructions_message(msg) or read_only_audit_message(msg):
        return False
    msg = _unquoted_intent(msg).strip()
    if not msg:
        return False
    # Strip negated change phrases ("do not fix", "never implement"), hyphenated
    # compound modifiers ("pre-edit baseline"), and determiner-noun readings
    # ("the update", "a fix") before testing for a change verb, so prose that
    # merely mentions an update is not mistaken for an instruction to make one.
    msg = NEGATED_CHANGE_RE.sub(" ", msg)
    msg = _HYPHEN_COMPOUND_CHANGE_RE.sub(" ", msg)
    msg = _NOUN_CHANGE_RE.sub(" ", msg)
    return bool(CHANGE_REQUIRED_RE.search(NEGATED_CHANGE_RE.sub(" ", msg)))


def verification_required(user_message: str) -> bool:
    msg = _extract_task_message(user_message).strip()
    if not msg or SYSTEM_DELIVERY_RE.search(msg) or harness_instructions_message(msg):
        return False
    return bool(VERIFY_REQUIRED_RE.search(msg))


def is_harness_path(path: str) -> bool:
    """Harness-internal paths are never legitimate change targets for a task."""
    normalized = _normalize_path(path).casefold().lstrip("/")
    if not normalized:
        return False
    if normalized.startswith(HARNESS_PATH_PREFIXES):
        return True
    pure = PurePosixPath(normalized)
    parts = pure.parts
    if pure.name in HARNESS_PATH_NAMES:
        return True
    if pure.name in HARNESS_INSTRUCTIONS_NAMES and "instructions" in parts[:-1]:
        return True
    return any(part in HARNESS_PATH_SEGMENTS for part in parts[:-1])


def looks_like_api_field(path: str) -> bool:
    """True for JSON/API field tokens the path regex mistakes for a filename."""
    normalized = _normalize_path(path)
    if not normalized or "/" in normalized:
        return False
    return any(CAMEL_CASE_SEGMENT_RE.match(part) for part in normalized.split("."))


IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".bmp"})
_REPORT_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".rst", ".json", ".sarif", ".html"})
_REPORT_DIR_SEGMENTS = frozenset({"reviews", "review", "audits", "audit", "reports"})
_NON_REVIEW_SPEC_FILENAMES = frozenset({
    "proposal.md", "design.md", "tasks.md", "spec.md", "specification.md",
    "readme.md", "changelog.md", "agents.md", "claude.md", "soul.md", "skill.md",
})
_REPORT_STEM_RE = re.compile(
    r"(?:^|[-_.])(?:findings|review|reviews|audit|audits|qa|verdict|report|reports)(?:$|[-_.]|v\d+\b)",
    re.IGNORECASE,
)
_PERMITTED_OUTPUT_CLAUSE_RE = re.compile(
    r"\b(?:only\s+)?permitted\s+(?:write|edit|patch|change)s?\b"
    r"|\b(?:report|output|findings|deliverable)\s+(?:path|file|target|location)\b",
    re.IGNORECASE,
)
_CODE_IMPLEMENTATION_VERB_RE = re.compile(
    r"\b(?:fix|implement|repair|refactor)\b",
    re.IGNORECASE,
)
_REPORT_REFERENT_RE = re.compile(
    r"\b(?:report|findings|review|audit|verdict|there)\b",
    re.IGNORECASE,
)
_CLAUSE_BASE_SPLIT_RE = re.compile(
    r"[;!?\n]|\b(?:then|but|instead)\b"
    r"|,\s*(?=(?:and\s+)?(?:read|inspect|verify|check|run|execute|" + _CHANGE_WORDS + r")\b)",
    re.IGNORECASE,
)
_UNQUOTED_AND_VERB_SPLIT_RE = re.compile(
    r"\band\s+(?=(?:then\s+|only\s+)?(?:read|inspect|verify|check|run|execute|" + _CHANGE_WORDS + r")\b)",
    re.IGNORECASE,
)


def _split_path_clauses(text: str) -> list[str]:
    """Split clauses for target extraction without tearing quoted strings or negated coordinations."""
    out: list[str] = []
    for raw_clause in _CLAUSE_BASE_SPLIT_RE.split(text):
        has_quotes = any(q in raw_clause for q in ('"', "'", "`"))
        if (
            not has_quotes
            and not NEGATED_CHANGE_RE.search(raw_clause)
            and not _NEGATED_CHANGE_RE.search(raw_clause)
        ):
            out.extend(_UNQUOTED_AND_VERB_SPLIT_RE.split(raw_clause))
        else:
            out.append(raw_clause)
    return out


def _worktree_relative_tail(norm: str) -> str:
    parts = PurePosixPath(norm).parts
    for idx, part in enumerate(parts):
        if part.casefold() == ".worktrees" and idx + 2 < len(parts) and parts[idx + 1]:
            return "/".join(parts[idx + 2 :])
    return norm


def is_review_report_path(path: str) -> bool:
    """True for review/audit/QA report deliverables, never code or planning specs."""
    norm = _normalize_path(path)
    if not norm or is_harness_path(norm) or looks_like_api_field(norm):
        return False
    tail = _worktree_relative_tail(norm)
    if _looks_like_scratch(tail):
        return False
    pure = PurePosixPath(tail.casefold())
    if pure.suffix not in _REPORT_EXTENSIONS or pure.name in _NON_REVIEW_SPEC_FILENAMES:
        return False
    dir_parts = {part for part in pure.parts[:-1] if part and not part.endswith(":")}
    if dir_parts & _REPORT_DIR_SEGMENTS:
        return True
    return bool(_REPORT_STEM_RE.search(pure.stem))


def review_test_execution_required(user_message: str) -> bool:
    """True only when a review/QA prompt explicitly commands running a test suite."""
    msg = _extract_task_message(user_message).strip()
    if not msg or SYSTEM_DELIVERY_RE.search(msg) or harness_instructions_message(msg):
        return False
    unquoted = _unquoted_intent(msg)
    unquoted = re.sub(r"(?<=\w)\.(?=\s|$)", ";", unquoted)
    for clause in _split_path_clauses(unquoted):
        piece = NEGATED_CHANGE_RE.sub(" ", clause).strip()
        if not piece or "?" in piece:
            continue
        if re.search(r"\b(?:may|can|could|might|optional(?:ly)?|if\s+needed)\b", piece, re.IGNORECASE):
            continue
        if re.search(
            r"\b(?:run|execute)\s+(?:[a-z0-9_./\\-]+\s+){0,3}?"
            r"(?:pytest|unittest|vitest|jest|cargo\s+test|go\s+test|npm\s+test|pnpm\s+test|yarn\s+test|"
            r"test\s+suite|(?:verification\s+|regression\s+|unit\s+)?tests)\b",
            piece,
            re.IGNORECASE,
        ):
            return True
    return False


def report_only_review_message(user_message: str) -> bool:
    """True when an explicit read-only review/QA assignment authorizes writing only review report(s).

    Unlike a pure ``read_only_audit_message`` (which allows zero mutations), a
    ``report_only_review_message`` still requires its pinned review report deliverable
    at completion while exempting read/search/test inspection from the coding stall
    timer and fencing pre-tool mutations strictly to the authorized report path(s).
    """
    raw_input = str(user_message or "").strip()
    if not raw_input or INTAKE_INVOCATION_RE.search(raw_input):
        return False
    raw_msg = _extract_task_message(user_message).strip()
    if not raw_msg or INTAKE_INVOCATION_RE.search(raw_msg) or SYSTEM_DELIVERY_RE.search(raw_msg):
        return False
    if harness_instructions_message(raw_msg):
        return False
    if not change_required(user_message):
        return False
    pre_unquoted = _unquote_preserving_path_tokens(raw_msg)
    folded = pre_unquoted.casefold()
    has_read_only_boundary = (
        any(marker in folded for marker in READ_ONLY_MARKERS)
        or bool(_PERMITTED_OUTPUT_CLAUSE_RE.search(pre_unquoted))
        or bool(re.search(r"\b(?:write|create|generate)\s+only\b", folded))
    )
    if not has_read_only_boundary:
        return False
    targets = requested_paths(user_message)
    if not targets or not all(is_review_report_path(target) for target in targets):
        return False
    cleaned = _unquoted_intent(raw_msg)
    cleaned = re.sub(r"(?<=\w)\.(?=\s|$)", ";", cleaned)
    edit_clauses = [clause for clause in _split_path_clauses(cleaned) if change_required(clause)]
    if not edit_clauses:
        return False
    for clause in edit_clauses:
        stripped = _NOUN_CHANGE_RE.sub(
            " ",
            _HYPHEN_COMPOUND_CHANGE_RE.sub(" ", NEGATED_CHANGE_RE.sub(" ", clause)),
        )
        if _CODE_IMPLEMENTATION_VERB_RE.search(stripped):
            return False
        clause_paths = [_normalize_path(m.group(1)) for m in PATH_RE.finditer(clause)]
        clause_paths = [p for p in clause_paths if p and not re.fullmatch(r"v?\d+(?:\.\d+)+", p, re.IGNORECASE)]
        if clause_paths:
            if not all(is_review_report_path(p) for p in clause_paths):
                return False
        elif not _REPORT_REFERENT_RE.search(clause):
            return False
    return True


_EXPLICIT_FILE_LEAD_RE = re.compile(
    r"(?:file|path|filename|target|named)\s+[`\\\"']?$",
    re.IGNORECASE,
)
_VERSIONED_IDENTIFIER_BASENAME_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9._-]*?(?:[-_v]|(?<=[A-Za-z]))\d+(?:\.\d+)+(?:[-_]?\d*(?:\.\d+)?[bBmMkK])?"
)


def _has_explicit_file_lead(cleaned: str, start: int, raw_norm_slashes: str) -> bool:
    lead = cleaned[max(0, start - 40):start]
    return bool(
        raw_norm_slashes.startswith("./")
        or lead.endswith("./")
        or _EXPLICIT_FILE_LEAD_RE.search(lead)
    )


def requested_paths(user_message: str, *, produced_only: bool = False) -> tuple[str, ...]:
    cleaned = _strip_skill_wrapper(user_message)
    continuation = False
    if _BRIDGE_PROJECTION_ENABLED.get():
        cleaned, continuation = _bridge_progress(cleaned)
    seen: list[str] = []
    if not cleaned.strip() or SYSTEM_DELIVERY_RE.search(cleaned.strip()) or harness_instructions_message(cleaned):
        return ()
    # Uploaded instruction documents are inputs, not output edit targets.
    # Strip only transport-envelope lines; keep explicit paths in the task body.
    attachment_header = r"(?m)^\[The user sent a text document: [^\x0d\x0a]*\]\x0d?$"
    if re.search(attachment_header, cleaned):
        cleaned = re.sub(attachment_header, "", cleaned)
        cleaned = re.sub(r"(?m)^\[Content of [^\x0d\x0a]*\]:\x0d?$", "", cleaned)
    cleaned = re.sub(r"\[(?:The user attached an image|Examine it with the vision_analyze tool)[^\]]*\]", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"@?url:[^\s]+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"@?file:[^\s]+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"https?://[^\s`]+", "", cleaned, flags=re.IGNORECASE)
    # Preserve explicit permitted-output path declarations ("Only permitted write: <path>")
    # before _unquoted_intent strips the noun phrase so change_required stays False on bare labels.
    pre_clauses_text = re.sub(r"(?<=\w)\.(?=\s|$)", ";", _unquote_preserving_path_tokens(cleaned))
    pre_clauses = _split_path_clauses(pre_clauses_text)
    # Sentence punctuation is not part of a filename. Keep dots inside
    # extensions, relative paths and dotted directory names intact.
    cleaned = _unquoted_intent(cleaned)
    cleaned = re.sub(r"(?<=\w)\.(?=\s|$)", ";", cleaned)
    clauses = _split_path_clauses(cleaned)
    permitted_flags = [
        idx < len(pre_clauses) and bool(_PERMITTED_OUTPUT_CLAUSE_RE.search(pre_clauses[idx]))
        for idx in range(len(clauses))
    ]
    if produced_only:
        clauses = [
            clause
            for idx, clause in enumerate(clauses)
            if permitted_flags[idx]
            or re.search(r"\b(?:create|write|generate)\b", NEGATED_CHANGE_RE.sub(" ", clause), re.I)
        ]
        permitted_flags = [True] * len(clauses)
        cleaned = " ".join(clauses)
    if CHANGE_REQUIRED_RE.search(cleaned) or any(permitted_flags):
        edits = [
            clause
            for idx, clause in enumerate(clauses)
            if change_required(clause) or permitted_flags[idx]
        ]
        # A continuation can name an earlier document AND request later work
        # without naming its files. Keep the mutation guard, not a stale path lock.
        if (
            continuation
            and not produced_only
            and not any(permitted_flags)
            and any(not PATH_RE.search(clause) for clause in edits)
        ):
            return ()
        cleaned = " ".join(edits)
    for match in PATH_RE.finditer(cleaned):
        raw = match.group(1)
        if re.fullmatch(r"v?\d+(?:\.\d+)+", raw, flags=re.IGNORECASE):
            continue
        raw_norm_slashes = raw.replace("\\", "/")
        # Numeric ranges such as Python 3.10-3.14 are not requested files.
        # Retain explicit files, including ./3.10-3.14 or "file 3.10-3.14".
        if re.fullmatch(r"\d+(?:\.\d+)+-\d+(?:\.\d+)+", raw):
            if not _has_explicit_file_lead(cleaned, match.start(1), raw_norm_slashes):
                continue
        # Slash-qualified or hyphenated versioned model/release tokens (e.g.
        # openrouter/google/veo-3.1, anthropic/claude-3.7, qwen/qwen2.5-1.5b)
        # end in multi-part numeric version/parameter tokens rather than file extensions.
        raw_basename = raw_norm_slashes.rsplit("/", 1)[-1]
        if _VERSIONED_IDENTIFIER_BASENAME_RE.fullmatch(raw_basename):
            if not _has_explicit_file_lead(cleaned, match.start(1), raw_norm_slashes):
                continue
        path = _normalize_path(raw)
        # Assignments often abbreviate file lists as gate.py/risk.py. Treat
        # all-filename source lists as separate targets, not an impossible
        # nested path. Actual directories (including v0.4.0) stay intact.
        parts = path.split("/")
        source_name = r"[A-Za-z0-9_-]+\.(?:py|js|ts|tsx|jsx|rs|go|java|c|cpp|h)"
        candidates = parts if len(parts) > 1 and all(re.fullmatch(source_name, p) for p in parts) else [path]
        for candidate in candidates:
            if (
                candidate
                and not any(candidate.lower().endswith(ext) for ext in IMAGE_EXTENSIONS)
                and not is_harness_path(candidate)
                and not looks_like_api_field(candidate)
                and candidate not in seen
            ):
                seen.append(candidate)
    return tuple(seen[:32])


def _strip_subshell_parens(command: str) -> str:
    """Replace unquoted subshell grouping ``( ... )`` parens with spaces while preserving ``$(...)`` and quotes."""
    if "(" not in command:
        return command
    out: list[str] = []
    stack: list[bool] = []
    in_single = False
    in_double = False
    escaped = False
    prev_non_space = ""
    for ch in command:
        if escaped:
            out.append(ch)
            escaped = False
            if not ch.isspace():
                prev_non_space = ch
            continue
        if ch == "\\" and not in_single:
            out.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            out.append(ch)
            prev_non_space = ch
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            out.append(ch)
            prev_non_space = ch
            continue
        if in_single or in_double:
            out.append(ch)
            if not ch.isspace():
                prev_non_space = ch
            continue
        if ch == "(":
            prev_char = out[-1] if out else ""
            is_subshell = (
                prev_char in {"", " ", "\t", "\r", "\n", ";", "&", "|", "("}
                and prev_non_space in {"", ";", "&", "|", "("}
            )
            stack.append(is_subshell)
            out.append(" " if is_subshell else ch)
            prev_non_space = "(" if is_subshell else ch
            continue
        if ch == ")":
            is_subshell = stack.pop() if stack else False
            out.append(" " if is_subshell else ch)
            if not is_subshell:
                prev_non_space = ch
            continue
        out.append(ch)
        if not ch.isspace():
            prev_non_space = ch
    return "".join(out)


def _normalize_windows_shell_paths(command: str) -> str:
    """Convert unquoted Windows drive and ``.\\`` relative backslashes before POSIX ``shlex``."""
    command = re.sub(
        r"(?<![\w/])[A-Za-z]:\\[^\s'\";&|]+",
        lambda m: re.sub(r"\\(?=[\w.@-])", "/", m.group()),
        command,
    )
    return re.sub(
        r"(?:^|(?<=[\s=]))\.\\[^\s'\";&|]+",
        lambda m: re.sub(r"\\(?=[\w.@-])", "/", m.group()),
        command,
    )


def _shell_segments(command: str) -> list[str]:
    """Split command string into shell segments using shlex for proper quote and escape handling."""
    # Unwrap unquoted subshell grouping `( ... )` before splitting so leading/trailing
    # parens never mask mutations (`(rm -rf foo && pytest)`) or runner names (`(pytest -q)`).
    command = _strip_subshell_parens(command)
    # Split actual shell separators, never separators embedded in quoted code.
    # Preserve drive-qualified and relative Windows path separators before POSIX shlex consumes them.
    # Never rewrite escaped whitespace, shell operators or quotes.
    command = _normalize_windows_shell_paths(command)
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|\n")
    lexer.whitespace = " \t\r\n"
    lexer.whitespace_split = True
    segments, current = [], []
    try:
        for token in lexer:
            if re.fullmatch(r"(?:&&|\|\||;|\n)+", token):
                if current:
                    segments.append(shlex.join(current).lower())
                    current = []
            else:
                current.append(token)
    except ValueError:
        return []
    if current:
        segments.append(shlex.join(current).lower())
    return segments


def _node_test_command(args: list[str]) -> bool:
    """Require a real runner, not a script argument, option value or interactive mode."""
    non_runs = {"--eval", "-e", "--print", "-p", "--check", "--interactive", "-i",
                "--version", "-v", "--help", "-h", "--watch", "-w", "--ui"}
    if any(arg.partition("=")[0] in non_runs for arg in args):
        return False
    pos = 0
    while pos < len(args):
        arg = args[pos]
        if arg == "--test":
            return "-c" not in args[pos + 1:]
        if arg in {"--import", "--conditions", "--require", "-r"}:
            pos += 2
        elif (arg in {"--no-warnings", "--enable-source-maps", "--no-deprecation"}
              or arg.startswith(("--experimental-", "--conditions=", "--import=", "--require="))):
            pos += 1
        else:
            break
    if pos >= len(args):
        return False
    script = PurePosixPath(args[pos].replace("\\", "/")).name
    if script in {"jest.js", "jest"}:
        return _jest_runs(args[pos + 1:])
    if script != "vitest.mjs":
        return False
    options = iter(args[pos + 1:])
    run = False
    for arg in options:
        if arg == "--":
            break
        if arg in {"--config", "-c", "--root", "--project", "--environment", "--reporter", "--pool"}:
            if next(options, None) is None:
                return False
        elif arg in {"list", "watch", "bench", "dev", "related", "--run=false"}:
            return False
        elif arg in {"run", "--run", "--run=true"}:
            run = True
        elif not run and not (arg in {"--coverage", "--no-cache", "--silent"} or "=" in arg):
            return False
    return run


def _jest_runs(args: list[str]) -> bool:
    """Jest executes suites by default; reject watch, listing and introspection modes."""
    non_runs = {"--watch", "--watchall", "--listtests", "--showconfig", "--help", "-h",
                "--version", "-v", "--init", "--clearcache"}
    return not any(arg.partition("=")[0] in non_runs for arg in args)


_POWERSHELL_EXES = frozenset({"pwsh", "pwsh.exe", "powershell", "powershell.exe"})
_POWERSHELL_FLAGS = frozenset({"-noprofile", "-nologo", "-noninteractive", "-nop", "-noni"})


def _powershell_wrapped_test(args: list[str]) -> bool:
    """``pwsh -NoProfile -Command "<one test command>"`` is a test run; scripts/-File are not."""
    index = 0
    while index < len(args) and args[index] in _POWERSHELL_FLAGS:
        index += 1
    if index >= len(args) - 1 or args[index] not in {"-command", "-c"}:
        return False
    inner = " ".join(args[index + 1:]).strip()
    if not inner or len(_shell_segments(inner)) != 1:
        return False
    return tool_kind("terminal", {"command": inner}) == "test"


def _test_runner_command(segment: str) -> bool:
    """Recognize runner argv behind explicitly parsed resource-control wrappers."""
    try:
        argv = shlex.split(segment)
    except ValueError:
        return False
    while argv and PurePosixPath(argv[0]).name in {"timeout", "taskset", "nice"}:
        wrapper = PurePosixPath(argv[0]).name
        if wrapper == "nice":
            if len(argv) < 4 or argv[1] != "-n" or not re.fullmatch(r"[+-]?[0-9]+", argv[2]):
                return False
            argv = argv[3:]
        elif wrapper == "taskset":
            cpu_list = r"[0-9]+(?:-[0-9]+(?::[1-9][0-9]*)?)?(?:,[0-9]+(?:-[0-9]+(?::[1-9][0-9]*)?)?)*"
            if len(argv) < 4 or argv[1] not in {"-c", "--cpu-list"} or not re.fullmatch(cpu_list, argv[2]):
                return False
            argv = argv[3:]
        else:
            index = 1
            while index < len(argv) and argv[index].startswith("-"):
                option = argv[index]
                if option in {"-k", "--kill-after", "-s", "--signal"}:
                    index += 2
                elif option.startswith(("--signal=", "--kill-after=")):
                    index += 1
                elif option in {"--preserve-status", "--foreground", "--verbose"}:
                    index += 1
                elif option == "--":
                    index += 1
                    break
                else:
                    return False
            if index >= len(argv) or not re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", argv[index]):
                return False
            argv = argv[index + 1:]
    if not argv:
        return False
    executable = PurePosixPath(argv[0].replace("\\", "/")).name
    if executable in {"node", "node.exe"}:
        return _node_test_command(argv[1:])
    if executable in {"tsx", "tsx.cmd", "tsx.exe"}:
        return "--test" in argv[1:2] and _node_test_command(argv[1:])
    if executable in {"vitest", "vitest.cmd", "vitest.exe"}:
        return _node_test_command(["vitest.mjs", *argv[1:]])
    if executable in {"jest", "jest.cmd", "jest.exe"}:
        return _jest_runs(argv[1:])
    if executable in _POWERSHELL_EXES:
        return _powershell_wrapped_test(argv[1:])
    if executable in {"pytest", "pytest.exe"}:
        return True
    if not re.fullmatch(r"python(?:\d+(?:\.\d+)*)?(?:\.exe)?", executable):
        return False
    args = argv[1:]
    while args and args[0] in {"-b", "-u", "-i", "-e", "-s", "-o", "-oo", "-q"}:
        args = args[1:]
    if len(args) >= 2 and args[0] == "-m":
        return args[1] in {"pytest", "unittest"}
    return bool(args and not args[0].startswith("-")
                and re.fullmatch(r"(?:test_\w+|\w+_test)\.py", PurePosixPath(args[0]).name))


_ENV_ASSIGN_RE = re.compile(r"^(?:env\s+)?(?:[a-z_][a-z0-9_]*=\S*\s+)+")
_PYTHON_PATH_RE = re.compile(r"^\S*/(?:bin/|scripts/)?(python3?(?:\.\d+)?|pytest|py\.test)(?:\.exe)?(?=\s|$)")


# Only known value-taking options may consume the next word. Treating every
# long flag as value-taking would turn `uv run --offline echo pytest` into pytest.
_UV_OPTIONS = (
    r"(?:\s+(?:--(?:with|with-editable|with-requirements|project|directory|python|package|extra|group|from)"
    r"(?:[= ]\S+)|--[a-z-]+(?:=\S+)?|-[a-zA-Z]+))*"
)
_LAUNCHER_RE = re.compile(
    rf"^(?:uv\s+run{_UV_OPTIONS}|uvx{_UV_OPTIONS}"
    r"|(?:poetry|pipenv|pdm|hatch|rye)\s+run"
    r"|conda\s+run(?:\s+(?:-n|--name|-p|--prefix)\s+\S+)*"
    r")\s+"
)
# Only an actual shell -c wrapper is unwrapped, not arbitrary argument strings.
_SHELL_WRAP_RE = re.compile(r"^(?:bash|sh|zsh|dash)\s+-c\s+(['\"])(.*?)\1\s*$")
# Explicit test *scripts* only: a path prefix (./test, scripts/run_tests.py), a
# run-tests name, or a script extension (test.sh). Bare POSIX ``test``/``check``
# predicates (``test "$rc" = 1``) never count as a suite.
_TEST_SCRIPT_RE = re.compile(
    r"^(?:(?:bash|sh)\s+)?(?:"
    r"(?:\./|\S+/)(?:run[_-]?tests?|tests?|check)(?:\.(?:sh|bash|py))?"
    r"|run[_-]?tests?(?:\.(?:sh|bash|py))?"
    r"|(?:tests?|check)\.(?:sh|bash|py)"
    r")(?:\s|$)"
)
_WINDOWS_PYTEST_RE = re.compile(
    r"(?:^|\s)[a-z]:\\[^\s'\"\n]+\\(?:pytest|py\.test)\.exe(?:\s|$)",
    re.IGNORECASE,
)


def _strip_command_prefix(segment: str) -> str:
    """Normalize assignments, environment launchers and interpreter paths."""
    segment = _ENV_ASSIGN_RE.sub("", segment)
    segment = _LAUNCHER_RE.sub("", segment)
    wrapped = _SHELL_WRAP_RE.fullmatch(segment)
    if wrapped:
        return _strip_command_prefix(wrapped.group(2).strip())
    segment = _PYTHON_PATH_RE.sub(lambda m: m.group(1), segment)
    return segment


def tool_kind(tool_name: str, args: dict[str, Any] | None = None) -> str:
    selected = str(tool_name or "").strip().lower()
    if ":" in selected:
        selected = selected.split(":")[-1]
    for kind, aliases in TOOL_ALIASES.items():
        if selected in aliases:
            return kind
    if selected == "execute_code":
        return _execute_code_static(args).primary_kind
    if selected != "terminal":
        return ""
    command = str((args or {}).get("command") or "")
    # shlex treats backslashes as escapes on POSIX; recognize the fully
    # qualified Windows pytest executable before splitting it.
    if _WINDOWS_PYTEST_RE.search(command):
        return "test"
    if _hermes_cli_mutation_paths(command):
        return "mutation"
    for segment in _shell_segments(command):
        segment = _strip_command_prefix(segment)
        if _release_segment(segment):
            return "mutation"
        if any(segment == p.strip() or segment.startswith(p) for p in TERMINAL_MUTATION_PREFIXES):
            return "mutation"
        if ">" in segment and not any(op in segment for op in (">=", "2>", "&>")):
            return "mutation"
        # POSIX `test` evaluates a condition, not a suite. Keep ./test scripts.
        if segment == "test" or segment.startswith("test "):
            continue
        if (_test_runner_command(segment)
                or any(segment == p or segment.startswith(p + " ") for p in TERMINAL_TEST_PREFIXES)
                or _TEST_SCRIPT_RE.match(segment)):
            return "test"

    return ""


_BOOT_SKILL_TOOLS = frozenset({
    "skill_view", "skills_list", "tool_describe", "tool_search",
})
_BOOT_RULE_FILENAMES = frozenset({
    "agents.md", "claude.md", "soul.md", "skill.md",
    "lessons-digest.md", "startup-rules.md", "safety.md",
})


def is_boot_or_skill_overhead(tool_name: str, args: dict[str, Any] | None = None) -> bool:
    """True for mandatory session-boot rule reads or skill/tool metadata lookups."""
    selected = str(tool_name or "").strip().lower()
    if ":" in selected:
        selected = selected.split(":")[-1]
    if selected in _BOOT_SKILL_TOOLS:
        return True
    if tool_kind(tool_name, args) != "read":
        return False
    raw_path = ""
    if isinstance(args, dict):
        for key in ("path", "file_path", "target_path", "filename"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                raw_path = val.strip()
                break
    if not raw_path:
        return False
    norm = raw_path.replace("\\", "/").lower()
    basename = PurePosixPath(norm).name
    if basename in _BOOT_RULE_FILENAMES:
        return True
    if norm.endswith(".md") and ("/rules/" in norm or norm.startswith("rules/")):
        return True
    return False


def test_result_masked(command: str) -> bool:
    """Never accept a successful shell exit obtained by masking test failure."""
    raw = str(command or "").lower()
    if re.search(r"\|\|\s*(?:true\b|:(?=\s|$)|exit\s+0(?:\s|$))", raw):
        return True
    return bool(re.search(r";\s*(?:true|exit\s+0)\s*$", raw))


# ---------------------------------------------------------------------------
# Dual-stage execute_code classification (Slice 2 / Module B)
# ---------------------------------------------------------------------------
# Stage 1 (``classify_pre_call``) is advisory: it inspects a script statically
# so the progress guard can *admit* an execute_code call that plausibly writes
# a target file. It never awards progress credit. Stage 2 (``classify_post_call``)
# is authoritative: credit comes only from execution evidence -- a changed
# on-disk SHA-256 for a target path, or a test runner that really exited 0 with
# a non-empty passing summary. A ``_hermes_execution_receipt`` corroborates the
# test branch; mutation credit always requires the digest delta.


@dataclass(frozen=True)
class ToolSemantics:
    """Immutable multi-effect classification of one tool call."""

    is_mutation: bool = False
    is_test: bool = False
    is_read: bool = False
    is_search: bool = False
    is_release_action: bool = False
    dynamic_mutation_intent: bool = False
    mutated_paths: tuple[str, ...] = ()
    test_passed: bool = False
    exit_code: int | None = None
    tool_name: str = ""

    @property
    def primary_kind(self) -> str:
        if self.is_mutation or self.is_release_action:
            return "mutation"
        if self.is_test:
            return "test"
        if self.is_read:
            return "read"
        if self.is_search:
            return "search"
        return ""


def dynamic_admission_allowed(unverified_dynamic_attempts: int) -> bool:
    """Stage 1 admits a dynamic write only while the unverified budget remains."""
    return int(unverified_dynamic_attempts or 0) < MAX_UNVERIFIED_DYNAMIC_PASSES


def _release_segment(segment: str) -> bool:
    return any(segment == p or segment.startswith(p + " ") for p in TERMINAL_RELEASE_PREFIXES)


def is_release_action(tool_name: str, args: dict[str, Any] | None = None) -> bool:
    selected = str(tool_name or "").strip().lower().split(":")[-1]
    if selected != "terminal":
        return False
    return any(_release_segment(_strip_command_prefix(seg))
               for seg in _shell_segments(str((args or {}).get("command") or "")))


_STATIC_WRITE_HELPERS = frozenset({
    "write_file", "patch", "apply_patch", "edit_file", "replace_file", "create_file",
})
_PATH_WRITE_METHODS = frozenset({
    "write_text", "write_bytes", "touch", "unlink", "rename", "replace", "mkdir", "rmdir",
})
_STDLIB_FS_MUTATION_MODULES = frozenset({"os", "shutil"})
_STDLIB_FS_MUTATION_FUNCS = frozenset({
    "remove", "unlink", "rmdir", "removedirs", "mkdir", "makedirs",
    "rename", "renames", "replace", "copy", "copy2", "copyfile",
    "copytree", "move", "rmtree", "truncate",
})
_TWO_ARG_DEST_FS_FUNCS = frozenset({
    "rename", "renames", "replace", "copy", "copy2", "copyfile", "copytree", "move",
})
_SHELL_EXTRA_MUTATION_PREFIXES = (
    "rm", "rmdir", "mkdir", "unlink", "shred", "truncate", "dd",
)
_READ_HELPERS = frozenset({"read_file", "read_text", "read_bytes", "read"})
_SEARCH_HELPERS = frozenset({"search_files", "grep", "glob", "rglob", "find"})
_SHELL_RUNNERS = frozenset({
    "terminal", "run", "call", "check_call", "check_output", "system", "popen", "Popen",
})
_AST_MAX_DEPTH = 8
_AST_MAX_CANDIDATES = 16
_AST_MAX_RESOLVED_CMDS = 24
_AST_MAX_STRING_LEN = 4096


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _literal_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _literal_int(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value
    return None


def _first_literal_path(node: ast.Call) -> str | None:
    if node.args:
        value = _literal_str(node.args[0])
        if value is not None:
            return value
        # Path("a.py").write_text(...): receiver carries the literal.
        if isinstance(node.func, ast.Attribute):
            return _first_literal_path(node.func.value) if isinstance(node.func.value, ast.Call) else None
    for kw in node.keywords:
        if kw.arg in {"path", "file", "file_path"}:
            return _literal_str(kw.value)
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Call):
        return _first_literal_path(node.func.value)
    return None


def _second_literal_dest_path(node: ast.Call) -> str | None:
    if len(node.args) > 1:
        return _literal_str(node.args[1])
    for kw in node.keywords:
        if kw.arg in {"dst", "dest", "destination", "target"}:
            return _literal_str(kw.value)
    return None


def _open_mode_writes(node: ast.Call) -> bool:
    mode = _literal_str(node.args[1]) if len(node.args) > 1 else None
    if mode is None:
        for kw in node.keywords:
            if kw.arg == "mode":
                mode = _literal_str(kw.value)
    return bool(mode) and any(flag in mode for flag in ("w", "a", "x", "+"))


def _open_has_nonliteral_mode(node: ast.Call) -> bool:
    if any(isinstance(arg, ast.Starred) for arg in node.args):
        return True
    if len(node.args) > 1 and _literal_str(node.args[1]) is None:
        return True
    for kw in node.keywords:
        if kw.arg is None:
            return True
        if kw.arg == "mode" and _literal_str(kw.value) is None:
            return True
    return False


def _shell_pipeline_stages(command: str) -> list[list[str]] | None:
    """Split ``command`` into pipeline/chain stages (including ``|``) with original case preserved."""
    command = _strip_subshell_parens(command)
    command = _normalize_windows_shell_paths(command)
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|\n")
    lexer.whitespace = " \t\r\n"
    lexer.whitespace_split = True
    stages: list[list[str]] = []
    current: list[str] = []
    try:
        for token in lexer:
            if token == "&" and current and current[-1].endswith((">", "<")):
                current.append(token)
            elif re.fullmatch(r"(?:&&|\|\||[;|&]|\n)+", token):
                if current:
                    stages.append(current)
                    current = []
            else:
                current.append(token)
    except ValueError:
        return None
    if current:
        stages.append(current)
    return stages


def _unwrap_stage_argv(argv: list[str]) -> list[str]:
    """Strip leading env assignments, resource-control wrappers, and package launchers from ``argv``."""
    idx = 0
    while idx < len(argv):
        head = PurePosixPath(argv[idx].replace("\\", "/")).name.lower()
        if idx == 0 and head == "env":
            idx += 1
            while idx < len(argv):
                tok = argv[idx]
                if tok in {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}:
                    idx += 2
                elif tok.startswith("-") and tok != "--":
                    idx += 1
                elif tok == "--":
                    idx += 1
                    break
                elif re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok):
                    idx += 1
                else:
                    break
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", argv[idx]):
            idx += 1
            continue
        if head == "nice" and idx + 3 <= len(argv) and argv[idx + 1] == "-n":
            idx += 3
            continue
        if head == "taskset" and idx + 3 <= len(argv) and argv[idx + 1] in {"-c", "--cpu-list"}:
            idx += 3
            continue
        if head == "timeout":
            j = idx + 1
            while j < len(argv) and argv[j].startswith("-"):
                if argv[j] in {"-k", "--kill-after", "-s", "--signal"}:
                    j += 2
                elif argv[j] == "--":
                    j += 1
                    break
                else:
                    j += 1
            if j < len(argv):
                idx = j + 1
                continue
        if head in {"poetry", "pipenv", "pdm", "hatch", "rye"} and idx + 1 < len(argv) and argv[idx + 1].lower() == "run":
            idx += 2
            continue
        if head == "conda" and idx + 1 < len(argv) and argv[idx + 1].lower() == "run":
            j = idx + 2
            while j < len(argv) and argv[j] in {"-n", "--name", "-p", "--prefix"}:
                j += 2
            idx = j
            continue
        if head in {"uv", "uvx"}:
            j = idx + 1
            if head == "uv":
                if j >= len(argv) or argv[j].lower() != "run":
                    break
                j += 1
            while j < len(argv) and argv[j].startswith("-"):
                if argv[j] in {
                    "--with", "--with-editable", "--with-requirements", "--project",
                    "--directory", "--python", "--package", "--extra", "--group", "--from",
                }:
                    j += 2
                elif argv[j] == "--":
                    j += 1
                    break
                else:
                    j += 1
            idx = j
            continue
        break
    return argv[idx:]


def _shell_command_invokes_inline_code(command: str, _depth: int = 0) -> bool:
    """True when any stage of ``command`` invokes an inline code interpreter (``python -c``, ``pwsh -c``, ``node -e``, ...)."""
    if not command.strip() or _depth > 4:
        return False
    stages = _shell_pipeline_stages(command)
    if stages is None:
        return True
    for raw_argv in stages:
        argv = _unwrap_stage_argv(raw_argv)
        if not argv:
            continue
        exe = PurePosixPath(argv[0].replace("\\", "/")).name.lower()
        rest = argv[1:]
        if exe in {"bash", "sh", "zsh", "dash", "ksh"}:
            i = 0
            while i < len(rest):
                arg = rest[i]
                if arg == "--" or not arg.startswith("-"):
                    break
                if arg == "-c" or (not arg.startswith("--") and "c" in arg[1:]):
                    inner = rest[i + 1] if i + 1 < len(rest) else ""
                    if _shell_command_invokes_inline_code(inner, _depth + 1):
                        return True
                    break
                i += 1
            continue
        if exe in {"cmd", "cmd.exe"}:
            for i, arg in enumerate(rest):
                if arg.lower() in {"/c", "/k"}:
                    if _shell_command_invokes_inline_code(" ".join(rest[i + 1:]), _depth + 1):
                        return True
                    break
            continue
        if re.fullmatch(r"(?:python(?:\d+(?:\.\d+)*)?|py)(?:\.exe)?", exe):
            i = 0
            stop_python = False
            while i < len(rest) and not stop_python:
                arg = rest[i]
                if arg in {"--", "-m"} or not arg.startswith("-"):
                    break
                if arg == "-c" or arg.startswith("-c"):
                    return True
                if arg in {"-W", "-X", "--check-hash-based-pycs"}:
                    i += 2
                    continue
                if arg.startswith(("-W", "-X", "--check-hash-based-pycs=")):
                    i += 1
                    continue
                if not arg.startswith("--"):
                    for ch in arg[1:]:
                        if ch == "c":
                            return True
                        if ch == "m":
                            stop_python = True
                            break
                        if ch in {"W", "X"}:
                            break
                i += 1
            continue
        if exe in _POWERSHELL_EXES:
            i = 0
            while i < len(rest):
                low = rest[i].lower().split(":", 1)[0]
                if low in {"-file", "-f", "--"} or not low.startswith("-"):
                    break
                if low in {"-c", "-command", "-ec", "-enc", "-encodedcommand"} or low.startswith(("-comm", "-encodedc")):
                    return True
                if low in {
                    "-executionpolicy", "-ep", "-ex", "-configurationname", "-config",
                    "-inputformat", "-if", "-outputformat", "-of", "-windowstyle", "-w",
                    "-workingdirectory", "-wd", "-settingsfile", "-custompipename",
                } and ":" not in rest[i]:
                    i += 2
                    continue
                i += 1
            continue
        if exe in {"node", "node.exe"}:
            i = 0
            while i < len(rest):
                arg = rest[i]
                if arg == "--" or not arg.startswith("-"):
                    break
                if (
                    arg in {"-e", "--eval", "-p", "--print"}
                    or arg.startswith(("--eval=", "--print="))
                    or (not arg.startswith("--") and arg.startswith(("-e", "-p")))
                ):
                    return True
                if arg in {
                    "-r", "--require", "--import", "--loader", "--experimental-loader",
                    "-C", "--conditions", "--input-type", "--env-file",
                }:
                    i += 2
                    continue
                i += 1
            continue
        if exe in {"ruby", "ruby.exe"}:
            i = 0
            while i < len(rest):
                arg = rest[i]
                if arg == "--" or not arg.startswith("-"):
                    break
                if arg == "-e" or (
                    not arg.startswith("--")
                    and not arg.startswith(("-I", "-r", "-C", "-E", "-F", "-K"))
                    and "e" in arg[1:]
                ):
                    return True
                if arg in {"-I", "-r", "-C", "-E", "-F", "-K"}:
                    i += 2
                    continue
                i += 1
            continue
        if exe in {"perl", "perl.exe"}:
            i = 0
            while i < len(rest):
                arg = rest[i]
                if arg == "--" or not arg.startswith("-"):
                    break
                if arg in {"-e", "-E"} or (
                    not arg.startswith("--")
                    and not arg.startswith(("-I", "-M", "-m", "-x", "-C"))
                    and ("e" in arg[1:] or "E" in arg[1:])
                ):
                    return True
                if arg in {"-I", "-M", "-m", "-x", "-C"}:
                    i += 2
                    continue
                i += 1
            continue
    return False


def _hermes_cli_mutation_paths(command: str) -> tuple[str, ...]:
    return _hermes_cli_mutation_paths_impl(
        command,
        split_stages_fn=_shell_pipeline_stages,
        unwrap_argv_fn=_unwrap_stage_argv,
        normalize_path_fn=_normalize_path,
    )


def _skill_manage_mutation_paths(args: dict[str, Any] | None) -> tuple[str, ...]:
    return _skill_manage_mutation_paths_impl(args, normalize_path_fn=_normalize_path)


def is_hermes_self_management_mutation(tool_name: str, args: dict[str, Any] | None = None) -> bool:
    """True only for dedicated Hermes CLI config/plugin/MCP/skill mutations or ``skill_manage``."""
    selected = str(tool_name or "").strip().lower().split(":")[-1]
    if selected == "skill_manage":
        return bool(_skill_manage_mutation_paths(args))
    if selected == "terminal":
        return bool(_hermes_cli_mutation_paths(str((args or {}).get("command") or "")))
    if selected == "execute_code":
        code = str((args or {}).get("code") or "")
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            return False
        return any(bool(_hermes_cli_mutation_paths(cmd)) for cmd in _resolve_shell_commands(tree))
    return False


def _shell_command_mutates(command: str, _depth: int = 0) -> bool:
    """True when any segment or pipeline stage of ``command`` performs a write, deletion, or release action."""
    if _depth > 4:
        return False
    if is_release_action("terminal", {"command": command}):
        return True
    if _hermes_cli_mutation_paths(command):
        return True
    candidates = list(_shell_segments(command))
    stages = _shell_pipeline_stages(command)
    if stages:
        for raw_argv in stages:
            argv = _unwrap_stage_argv(raw_argv)
            if not argv:
                continue
            exe = PurePosixPath(argv[0].replace("\\", "/")).name.lower()
            rest = argv[1:]
            if exe in {"bash", "sh", "zsh", "dash", "ksh"}:
                for i, arg in enumerate(rest):
                    if arg == "--" or not arg.startswith("-"):
                        break
                    if arg == "-c" or (not arg.startswith("--") and "c" in arg[1:]):
                        if i + 1 < len(rest) and _shell_command_mutates(rest[i + 1], _depth + 1):
                            return True
                        break
            stage_str = shlex.join(argv).lower()
            if stage_str not in candidates:
                candidates.append(stage_str)
    for raw_seg in candidates:
        seg = _strip_command_prefix(raw_seg)
        if _release_segment(seg):
            return True
        if any(seg == p.strip() or seg.startswith(p) for p in TERMINAL_MUTATION_PREFIXES):
            return True
        if any(seg == p or seg.startswith(p + " ") for p in _SHELL_EXTRA_MUTATION_PREFIXES):
            return True
        if ">" in seg and not any(op in seg for op in (">=", "2>", "&>")):
            return True
    return False


_AstVal = str | tuple[Any, ...]


def _dedup_vals(items: list[_AstVal], limit: int = _AST_MAX_CANDIDATES) -> tuple[_AstVal, ...]:
    out: list[_AstVal] = []
    for item in items:
        if item not in out:
            out.append(item)
            if len(out) >= limit:
                break
    return tuple(out)


def _bind_ast_target(target: ast.AST, value: _AstVal, bindings: dict[str, list[_AstVal]]) -> None:
    if isinstance(target, ast.Name):
        if target.id != "_":
            bucket = bindings.setdefault(target.id, [])
            if value not in bucket and len(bucket) < _AST_MAX_CANDIDATES:
                bucket.append(value)
        return
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, tuple) and len(target.elts) == len(value):
        for t_elt, v_elt in zip(target.elts, value):
            if v_elt is not None:
                _bind_ast_target(t_elt, v_elt, bindings)


def _eval_ast_values(
    node: ast.AST | None,
    env: dict[str, tuple[_AstVal, ...]],
    depth: int = 0,
) -> tuple[_AstVal, ...]:
    """Bounded, cycle-safe static evaluator for strings and nested tuple/list containers."""
    if node is None or depth > _AST_MAX_DEPTH:
        return ()
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return (node.value,) if len(node.value) <= _AST_MAX_STRING_LEN else ()
    if isinstance(node, ast.Name):
        return env.get(node.id, ())
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left_vals = _eval_ast_values(node.left, env, depth + 1)
        if not left_vals:
            return ()
        right_vals = _eval_ast_values(node.right, env, depth + 1)
        if not right_vals:
            return ()
        joined: list[_AstVal] = []
        for l_val in left_vals:
            for r_val in right_vals:
                if isinstance(l_val, str) and isinstance(r_val, str):
                    if len(l_val) + len(r_val) <= _AST_MAX_STRING_LEN:
                        joined.append(l_val + r_val)
                elif isinstance(l_val, tuple) and isinstance(r_val, tuple):
                    if len(l_val) + len(r_val) <= _AST_MAX_CANDIDATES:
                        joined.append(l_val + r_val)
                if len(joined) >= _AST_MAX_CANDIDATES:
                    return _dedup_vals(joined)
        return _dedup_vals(joined)
    if isinstance(node, ast.JoinedStr):
        parts_list: list[list[str]] = []
        has_known = False
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                if part.value.strip():
                    has_known = True
                parts_list.append([part.value])
            elif isinstance(part, ast.FormattedValue):
                resolved = [v for v in _eval_ast_values(part.value, env, depth + 1) if isinstance(v, str)]
                if resolved:
                    if any(s.strip() for s in resolved):
                        has_known = True
                    parts_list.append(resolved[:4])
                else:
                    parts_list.append([""])
            else:
                parts_list.append([""])
        if not has_known:
            return ()
        acc = [""]
        for choices in parts_list:
            nxt: list[str] = []
            for prefix in acc:
                for piece in choices:
                    if len(prefix) + len(piece) <= _AST_MAX_STRING_LEN:
                        nxt.append(prefix + piece)
                    if len(nxt) >= _AST_MAX_CANDIDATES:
                        break
                if len(nxt) >= _AST_MAX_CANDIDATES:
                    break
            acc = nxt or [""]
        return _dedup_vals([s for s in acc if s.strip()])
    if isinstance(node, (ast.Tuple, ast.List)):
        if len(node.elts) > _AST_MAX_CANDIDATES:
            return ()
        elem_options: list[list[Any]] = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                starred_seqs = [v for v in _eval_ast_values(elt.value, env, depth + 1) if isinstance(v, tuple)]
                if starred_seqs:
                    for item in starred_seqs[0]:
                        elem_options.append([item])
                else:
                    elem_options.append([None])
                continue
            vals = _eval_ast_values(elt, env, depth + 1)
            elem_options.append(list(vals[:4]) if vals else [None])
        tuples: list[tuple[Any, ...]] = [()]
        for opts in elem_options[:_AST_MAX_CANDIDATES]:
            nxt_tuples: list[tuple[Any, ...]] = []
            for base in tuples:
                for opt in opts:
                    nxt_tuples.append((*base, opt))
                    if len(nxt_tuples) >= _AST_MAX_CANDIDATES:
                        break
                if len(nxt_tuples) >= _AST_MAX_CANDIDATES:
                    break
            tuples = nxt_tuples
        return _dedup_vals(list(tuples))
    if isinstance(node, ast.Subscript):
        idx = _literal_int(node.slice)
        if idx is None:
            return ()
        containers = _eval_ast_values(node.value, env, depth + 1)
        extracted: list[_AstVal] = []
        for cont in containers:
            if isinstance(cont, tuple) and -len(cont) <= idx < len(cont):
                item = cont[idx]
                if item is not None:
                    extracted.append(item)
        return _dedup_vals(extracted)
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)) and len(node.generators) == 1:
        gen = node.generators[0]
        iter_vals = _eval_ast_values(gen.iter, env, depth + 1)
        built: list[Any] = []
        for cont in iter_vals:
            if not isinstance(cont, tuple):
                continue
            for elem in cont[:_AST_MAX_CANDIDATES]:
                if elem is None:
                    continue
                b: dict[str, list[_AstVal]] = {}
                _bind_ast_target(gen.target, elem, b)
                sub_env = {**env, **{k: tuple(vs) for k, vs in b.items()}}
                elt_vals = _eval_ast_values(node.elt, sub_env, depth + 1)
                built.append(elt_vals[0] if elt_vals else None)
                if len(built) >= _AST_MAX_CANDIDATES:
                    break
        return (tuple(built),) if built else ()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and not node.keywords:
        if node.func.attr == "join" and len(node.args) == 1:
            seps = [v for v in _eval_ast_values(node.func.value, env, depth + 1) if isinstance(v, str)]
            seqs = [v for v in _eval_ast_values(node.args[0], env, depth + 1) if isinstance(v, tuple)]
            joined_strs: list[_AstVal] = []
            for sep in seps:
                for seq in seqs:
                    if seq and isinstance(seq[0], str):
                        tokens = [p if isinstance(p, str) else "__dynamic_arg__" for p in seq]
                        s = sep.join(tokens)
                        if len(s) <= _AST_MAX_STRING_LEN:
                            joined_strs.append(s)
            return _dedup_vals(joined_strs)
        if node.func.attr == "replace" and len(node.args) in (2, 3):
            srcs = [v for v in _eval_ast_values(node.func.value, env, depth + 1) if isinstance(v, str)]
            olds = [v for v in _eval_ast_values(node.args[0], env, depth + 1) if isinstance(v, str)]
            news = [v for v in _eval_ast_values(node.args[1], env, depth + 1) if isinstance(v, str)]
            cnt = _literal_int(node.args[2]) if len(node.args) == 3 else None
            if len(node.args) == 3 and cnt is None:
                return ()
            replaced: list[_AstVal] = []
            for src in srcs:
                for old in olds:
                    for new in news:
                        res = src.replace(old, new) if cnt is None else src.replace(old, new, cnt)
                        if len(res) <= _AST_MAX_STRING_LEN:
                            replaced.append(res)
            return _dedup_vals(replaced)
    return ()


def _val_to_command_strings(val: _AstVal) -> list[str]:
    if isinstance(val, str):
        return [val] if val.strip() else []
    if isinstance(val, tuple) and val and isinstance(val[0], str):
        parts: list[str] = []
        for item in val:
            if isinstance(item, str):
                parts.append(shlex.quote(item))
            elif item is None:
                parts.append("__dynamic_arg__")
            else:
                return []
        joined = " ".join(parts).strip()
        return [joined] if joined else []
    return []


def _runner_cmd_expr(call: ast.Call) -> ast.AST | None:
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg in {"command", "cmd", "args"}:
            return kw.value
    return None


def _resolve_shell_commands(tree: ast.Module) -> list[str]:
    """Collect statically resolved command strings passed to ``_SHELL_RUNNERS`` across ``tree``."""
    commands: list[str] = []

    def _record_val(val: _AstVal) -> None:
        for cmd in _val_to_command_strings(val):
            if cmd not in commands and len(commands) < _AST_MAX_RESOLVED_CMDS:
                commands.append(cmd)

    def _record_expr(expr: ast.AST | None, cur_env: dict[str, tuple[_AstVal, ...]]) -> None:
        if expr is None or len(commands) >= _AST_MAX_RESOLVED_CMDS:
            return
        for val in _eval_ast_values(expr, cur_env):
            _record_val(val)

    def _iter_elements(iter_expr: ast.AST, cur_env: dict[str, tuple[_AstVal, ...]]) -> list[_AstVal]:
        elems: list[_AstVal] = []
        for cont in _eval_ast_values(iter_expr, cur_env):
            if isinstance(cont, tuple):
                for item in cont:
                    if item is not None and item not in elems and len(elems) < _AST_MAX_CANDIDATES:
                        elems.append(item)
        return elems

    def _walk_expr(expr: ast.AST | None, cur_env: dict[str, tuple[_AstVal, ...]], depth: int = 0) -> None:
        if expr is None or depth > _AST_MAX_DEPTH * 2 or len(commands) >= _AST_MAX_RESOLVED_CMDS:
            return
        if isinstance(expr, ast.Call):
            cname = _call_name(expr)
            if cname == "map" and len(expr.args) >= 2:
                _walk_expr(expr.func, cur_env, depth + 1)
                for extra_arg in expr.args[1:]:
                    _walk_expr(extra_arg, cur_env, depth + 1)
                for kw in expr.keywords:
                    _walk_expr(kw.value, cur_env, depth + 1)
                fn_arg = expr.args[0]
                elems = _iter_elements(expr.args[1], cur_env)
                if isinstance(fn_arg, ast.Lambda) and len(fn_arg.args.args) == 1:
                    p_name = fn_arg.args.args[0].arg
                    if elems:
                        for elem in elems[:_AST_MAX_CANDIDATES]:
                            sub_env = {**cur_env, p_name: (elem,)}
                            _walk_expr(fn_arg.body, sub_env, depth + 1)
                    else:
                        _walk_expr(fn_arg.body, cur_env, depth + 1)
                    return
                runner_name = fn_arg.id if isinstance(fn_arg, ast.Name) else (
                    fn_arg.attr if isinstance(fn_arg, ast.Attribute) else ""
                )
                if runner_name in _SHELL_RUNNERS:
                    for elem in elems:
                        _record_val(elem)
                    return
            if cname == "submit" and len(expr.args) >= 2:
                fn_arg = expr.args[0]
                runner_name = fn_arg.id if isinstance(fn_arg, ast.Name) else (
                    fn_arg.attr if isinstance(fn_arg, ast.Attribute) else ""
                )
                if runner_name in _SHELL_RUNNERS:
                    _record_expr(expr.args[1], cur_env)
            if cname in _SHELL_RUNNERS:
                _record_expr(_runner_cmd_expr(expr), cur_env)
            for child in ast.iter_child_nodes(expr):
                _walk_expr(child, cur_env, depth + 1)
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            envs = [cur_env]
            for gen in expr.generators:
                for e in envs:
                    _walk_expr(gen.iter, e, depth + 1)
                next_envs: list[dict[str, tuple[_AstVal, ...]]] = []
                for e in envs:
                    elems = _iter_elements(gen.iter, e)
                    if elems:
                        for elem in elems[:8]:
                            b: dict[str, list[_AstVal]] = {}
                            _bind_ast_target(gen.target, elem, b)
                            next_envs.append({**e, **{k: tuple(vs) for k, vs in b.items()}})
                            if len(next_envs) >= 8:
                                break
                    else:
                        next_envs.append(e)
                    if len(next_envs) >= 8:
                        break
                envs = next_envs or [cur_env]
                for iff in gen.ifs:
                    for e in envs:
                        _walk_expr(iff, e, depth + 1)
            for e in envs:
                if isinstance(expr, ast.DictComp):
                    _walk_expr(expr.key, e, depth + 1)
                    _walk_expr(expr.value, e, depth + 1)
                else:
                    _walk_expr(expr.elt, e, depth + 1)
            return
        for child in ast.iter_child_nodes(expr):
            _walk_expr(child, cur_env, depth + 1)

    def _merge_bindings(
        cur_env: dict[str, tuple[_AstVal, ...]], bindings: dict[str, list[_AstVal]]
    ) -> None:
        for k, new_vals in bindings.items():
            existing = list(cur_env.get(k, ()))
            cur_env[k] = _dedup_vals(existing + new_vals)

    def _walk_stmts(stmts: list[ast.stmt], cur_env: dict[str, tuple[_AstVal, ...]], depth: int = 0) -> None:
        if depth > _AST_MAX_DEPTH or len(commands) >= _AST_MAX_RESOLVED_CMDS:
            return
        for stmt in stmts:
            if len(commands) >= _AST_MAX_RESOLVED_CMDS:
                return
            if isinstance(stmt, ast.Assign):
                _walk_expr(stmt.value, cur_env, depth + 1)
                vals = _eval_ast_values(stmt.value, cur_env)
                if vals:
                    b: dict[str, list[_AstVal]] = {}
                    for target in stmt.targets:
                        for val in vals:
                            _bind_ast_target(target, val, b)
                    _merge_bindings(cur_env, b)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                _walk_expr(stmt.value, cur_env, depth + 1)
                vals = _eval_ast_values(stmt.value, cur_env)
                if vals:
                    b = {}
                    for val in vals:
                        _bind_ast_target(stmt.target, val, b)
                    _merge_bindings(cur_env, b)
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add) and isinstance(stmt.target, ast.Name):
                _walk_expr(stmt.value, cur_env, depth + 1)
                synthetic = ast.BinOp(left=ast.Name(id=stmt.target.id, ctx=ast.Load()), op=ast.Add(), right=stmt.value)
                vals = _eval_ast_values(synthetic, cur_env)
                if vals:
                    _merge_bindings(cur_env, {stmt.target.id: list(vals)})
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _walk_expr(stmt.iter, cur_env, depth + 1)
                elems = _iter_elements(stmt.iter, cur_env)
                loop_env = dict(cur_env)
                if elems:
                    b = {}
                    for elem in elems:
                        _bind_ast_target(stmt.target, elem, b)
                    _merge_bindings(loop_env, b)
                _walk_stmts(stmt.body, loop_env, depth + 1)
                _walk_stmts(stmt.orelse, cur_env, depth + 1)
                cur_env.update(loop_env)
            elif isinstance(stmt, ast.If):
                _walk_expr(stmt.test, cur_env, depth + 1)
                body_env = dict(cur_env)
                else_env = dict(cur_env)
                _walk_stmts(stmt.body, body_env, depth + 1)
                _walk_stmts(stmt.orelse, else_env, depth + 1)
                for k in set(body_env) | set(else_env):
                    cur_env[k] = _dedup_vals(list(cur_env.get(k, ())) + list(body_env.get(k, ())) + list(else_env.get(k, ())))
            elif isinstance(stmt, ast.While):
                _walk_expr(stmt.test, cur_env, depth + 1)
                _walk_stmts(stmt.body, cur_env, depth + 1)
                _walk_stmts(stmt.orelse, cur_env, depth + 1)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _walk_expr(item.context_expr, cur_env, depth + 1)
                _walk_stmts(stmt.body, cur_env, depth + 1)
            elif isinstance(stmt, ast.Try):
                _walk_stmts(stmt.body, cur_env, depth + 1)
                for handler in stmt.handlers:
                    _walk_stmts(handler.body, cur_env, depth + 1)
                _walk_stmts(stmt.orelse, cur_env, depth + 1)
                _walk_stmts(stmt.finalbody, cur_env, depth + 1)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_env = dict(cur_env)
                for arg in stmt.args.args:
                    fn_env.pop(arg.arg, None)
                _walk_stmts(stmt.body, fn_env, depth + 1)
            else:
                for child in ast.iter_child_nodes(stmt):
                    if isinstance(child, ast.expr):
                        _walk_expr(child, cur_env, depth + 1)

    _walk_stmts(tree.body, {})
    return commands


_DYNAMIC_EXEC_OR_IMPORT_CALLS = frozenset({
    "exec", "eval", "compile", "__import__", "import_module", "execfile",
})


def _analyze_execute_code_static(args: dict[str, Any] | None) -> tuple[ToolSemantics, bool]:
    """Return ``(stage1_semantics, clean_test_runner)`` from static AST inspection."""
    code = str((args or {}).get("code") or "")
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return ToolSemantics(tool_name="execute_code"), False
    is_mutation = is_read = is_search = dynamic = False
    saw_shell_test = saw_python_test_runner = shell_mutation = False
    paths: list[str] = []

    fs_mod_aliases = set(_STDLIB_FS_MUTATION_MODULES)
    builtins_mod_aliases = {"builtins", "__builtins__"}
    open_aliases = {"open"}
    write_helper_aliases = set(_STATIC_WRITE_HELPERS)
    dynamic_call_aliases = set(_DYNAMIC_EXEC_OR_IMPORT_CALLS)
    getattr_aliases = {"getattr"}
    imported_fs_funcs: set[str] = set()
    test_mod_aliases = {"pytest", "unittest"}
    imported_test_mains: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod == "importlib":
                    dynamic = True
                elif root_mod in _STDLIB_FS_MUTATION_MODULES:
                    fs_mod_aliases.add(alias.asname or root_mod)
                elif root_mod == "builtins":
                    builtins_mod_aliases.add(alias.asname or root_mod)
                elif root_mod in {"pytest", "unittest"}:
                    test_mod_aliases.add(alias.asname or root_mod)
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".", 1)[0]
            if root_mod == "importlib":
                dynamic = True
            if root_mod in _STDLIB_FS_MUTATION_MODULES:
                for alias in node.names:
                    if alias.name in _STDLIB_FS_MUTATION_FUNCS or alias.name == "write":
                        imported_fs_funcs.add(alias.asname or alias.name)
            elif root_mod in {"pytest", "unittest"}:
                for alias in node.names:
                    if alias.name == "main":
                        imported_test_mains.add(alias.asname or alias.name)
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "open" and root_mod in {"builtins", "io", "codecs"}:
                    open_aliases.add(bound)
                elif alias.name in _STATIC_WRITE_HELPERS:
                    write_helper_aliases.add(bound)
                elif alias.name in _DYNAMIC_EXEC_OR_IMPORT_CALLS:
                    dynamic_call_aliases.add(bound)
                elif alias.name == "getattr":
                    getattr_aliases.add(bound)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
            src_id = node.value.id
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if src_id in fs_mod_aliases:
                        fs_mod_aliases.add(target.id)
                    if src_id in builtins_mod_aliases:
                        builtins_mod_aliases.add(target.id)

    direct_call_func_ids = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    attr_receiver_ids = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    aliased_danger_names = (
        open_aliases
        | write_helper_aliases
        | imported_fs_funcs
        | dynamic_call_aliases
        | getattr_aliases
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and id(node) not in direct_call_func_ids:
            if node.id in aliased_danger_names:
                dynamic = True
            elif node.id in (fs_mod_aliases | builtins_mod_aliases) and id(node) not in attr_receiver_ids:
                dynamic = True
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and id(node) not in direct_call_func_ids:
            if node.attr in ((_PATH_WRITE_METHODS - {"replace"}) | write_helper_aliases | (_STDLIB_FS_MUTATION_FUNCS - {"replace"})):
                dynamic = True
            elif (
                isinstance(node.value, ast.Name)
                and node.value.id in (fs_mod_aliases | builtins_mod_aliases | {"io", "codecs", "importlib", "pathlib"})
                and node.attr in {"open", "replace", "write", "writelines", "exec", "eval", "compile", "__import__", "import_module"}
            ):
                dynamic = True

    def _add_literal_path(value: str | None) -> None:
        if value is None:
            return
        path = _normalize_path(value)
        if path and path not in paths:
            paths.append(path)

    def _note_path(value: str | None) -> None:
        nonlocal dynamic
        if value is None:
            dynamic = True
            return
        _add_literal_path(value)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name in getattr_aliases:
            if len(node.args) < 2 or any(isinstance(a, ast.Starred) for a in node.args[:2]):
                dynamic = True
                continue
            attr = _literal_str(node.args[1])
            if attr is None or (
                attr in _PATH_WRITE_METHODS
                or attr in write_helper_aliases
                or attr in _STDLIB_FS_MUTATION_FUNCS
                or attr in open_aliases
                or attr in dynamic_call_aliases
                or attr in getattr_aliases
                or attr in _SHELL_RUNNERS
                or attr in {"write", "writelines"}
            ):
                dynamic = True
            continue
        if (
            (isinstance(node.func, ast.Name) and node.func.id in dynamic_call_aliases)
            or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in {"exec", "eval", "__import__", "import_module", "exec_module", "load_module"}
            )
            or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "compile"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in builtins_mod_aliases
            )
        ):
            dynamic = True
            continue
        is_stdlib_fs_call = (
            (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in fs_mod_aliases
                and (name in _STDLIB_FS_MUTATION_FUNCS or name == "write")
            )
            or (
                isinstance(node.func, ast.Name)
                and (name in _STDLIB_FS_MUTATION_FUNCS or name in imported_fs_funcs)
            )
        )
        if name in write_helper_aliases:
            is_mutation = True
            _note_path(_first_literal_path(node))
        elif name in open_aliases:
            if _open_mode_writes(node):
                is_mutation = True
                _note_path(_first_literal_path(node))
            elif _open_has_nonliteral_mode(node):
                dynamic = True
                _add_literal_path(_first_literal_path(node))
            else:
                is_read = True
        elif is_stdlib_fs_call:
            is_mutation = True
            if name == "write":
                dynamic = True
            elif name in _TWO_ARG_DEST_FS_FUNCS:
                if name in {"rename", "renames", "replace", "move"}:
                    _add_literal_path(_first_literal_path(node))
                _note_path(_second_literal_dest_path(node))
            else:
                _note_path(_first_literal_path(node))
        elif name in _PATH_WRITE_METHODS and isinstance(node.func, ast.Attribute):
            # Distinguish Path.replace(target) (1 arg) from str.replace(old, new[, count]) (>= 2 args).
            if name == "replace" and (len(node.args) != 1 or node.keywords):
                pass
            else:
                is_mutation = True
                receiver = node.func.value
                _note_path(_first_literal_path(receiver) if isinstance(receiver, ast.Call) else None)
        elif name in _READ_HELPERS:
            is_read = True
        elif name in _SEARCH_HELPERS:
            is_search = True

        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "main"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in test_mod_aliases
        ) or (isinstance(node.func, ast.Name) and node.func.id in imported_test_mains):
            saw_python_test_runner = True

    for cand in _resolve_shell_commands(tree):
        inline_code = _shell_command_invokes_inline_code(cand)
        if inline_code:
            dynamic = True
        cli_mut_paths = _hermes_cli_mutation_paths(cand)
        if cli_mut_paths:
            is_mutation = True
            for cp in cli_mut_paths:
                _add_literal_path(cp)
        for seg in _shell_segments(cand):
            norm_seg = _strip_command_prefix(seg)
            if not _hermes_cli_mutation_paths(seg) and (
                _release_segment(norm_seg)
                or any(norm_seg == p.strip() or norm_seg.startswith(p) for p in TERMINAL_MUTATION_PREFIXES)
                or any(norm_seg == p or norm_seg.startswith(p + " ") for p in _SHELL_EXTRA_MUTATION_PREFIXES)
                or (">" in norm_seg and not any(op in norm_seg for op in (">=", "2>", "&>")))
            ):
                shell_mutation = True
            elif not inline_code and tool_kind("terminal", {"command": seg}) == "test" and not test_result_masked(seg):
                saw_shell_test = True

    clean_test_runner = (
        (saw_shell_test or saw_python_test_runner)
        and not dynamic
        and not shell_mutation
    )
    is_test = (
        (saw_shell_test or saw_python_test_runner)
        and not dynamic
        and not shell_mutation
        and not is_mutation
    )
    return (
        ToolSemantics(
            is_mutation=is_mutation,
            is_test=is_test,
            is_read=is_read and not is_mutation and not dynamic,
            is_search=is_search,
            dynamic_mutation_intent=dynamic and not is_mutation,
            mutated_paths=tuple(paths[:32]),
            tool_name="execute_code",
        ),
        clean_test_runner,
    )


def _execute_code_static(args: dict[str, Any] | None) -> ToolSemantics:
    """Stage 1: static AST inspection of an execute_code script."""
    return _analyze_execute_code_static(args)[0]


def classify_pre_call(tool_name: str, args: dict[str, Any] | None = None) -> ToolSemantics:
    """Stage 1 advisory semantics for any tool; never carries execution evidence."""
    selected = str(tool_name or "").strip().lower().split(":")[-1]
    if selected == "execute_code":
        return _execute_code_static(args)
    if selected == "terminal" and is_release_action(tool_name, args):
        return ToolSemantics(is_release_action=True, tool_name=selected)
    kind = tool_kind(tool_name, args)
    return ToolSemantics(
        is_mutation=kind == "mutation",
        is_test=kind == "test",
        is_read=kind == "read",
        is_search=kind == "search",
        mutated_paths=mutation_paths(tool_name, args) if kind == "mutation" else (),
        tool_name=selected,
    )


def file_digests(paths: tuple[str, ...] | list[str]) -> dict[str, str]:
    """SHA-256 of each path (empty string when absent/unreadable), keyed by normalized path."""
    out: dict[str, str] = {}
    for raw in paths:
        path = _normalize_path(raw)
        if not path:
            continue
        try:
            out[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            out[path] = ""
    return out


def _result_envelope(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return result
    if isinstance(result, (str, bytes, bytearray)):
        try:
            parsed = json.loads(result)
        except (ValueError, TypeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _receipt_test_evidence(envelope: dict[str, Any]) -> tuple[bool, bool, int | None]:
    """(saw_test, passed, exit_code) from a ``_hermes_execution_receipt`` inner-tool log."""
    receipt = envelope.get("_hermes_execution_receipt")
    if not isinstance(receipt, dict):
        return False, False, None
    saw = passed = False
    code: int | None = None
    for entry in receipt.get("tool_calls") or ():
        if not isinstance(entry, dict):
            continue
        command = str(entry.get("command") or "")
        if tool_kind("terminal", {"command": command}) != "test" or test_result_masked(command):
            continue
        saw = True
        code = entry.get("exit_code") if isinstance(entry.get("exit_code"), int) else code
        passed = test_succeeded("ok", {"exit_code": entry.get("exit_code", 1), "output": entry.get("output", "")})
    return saw, passed, code


def classify_post_call(
    tool_name: str,
    args: dict[str, Any] | None,
    result: Any = "",
    *legacy_pos: Any,
    status: str = "",
    error_message: str = "",
    pre_digests: dict[str, str] | None = None,
    requested: tuple[str, ...] = (),
) -> ToolSemantics:
    """Stage 2 authoritative semantics from execution evidence.

    ``pre_digests`` are the SHA-256 digests captured before the call for the
    candidate paths (Stage 1 ``mutated_paths`` plus ``requested``). A path earns
    mutation credit only when its digest changed on disk.

    Also accepts the 4/5-positional ``(tool_name, args, status, result[, error_message])``
    calling convention matching ``environment_failure``.
    """
    if legacy_pos:
        if len(legacy_pos) > 2:
            raise TypeError(
                f"classify_post_call() takes from 2 to 5 positional arguments but {3 + len(legacy_pos)} were given"
            )
        status = str(result or "")
        result = legacy_pos[0]
        if len(legacy_pos) == 2 and not error_message:
            error_message = str(legacy_pos[1] or "")
    selected = str(tool_name or "").strip().lower().split(":")[-1]
    if selected != "execute_code":
        pre = classify_pre_call(tool_name, args)
        passed = pre.is_test and test_succeeded(status, result, error_message) and not test_result_masked(
            str((args or {}).get("command") or ""))
        envelope = _result_envelope(result)
        code = envelope.get("exit_code") if isinstance(envelope.get("exit_code"), int) else None
        return ToolSemantics(
            is_mutation=pre.is_mutation, is_test=pre.is_test, is_read=pre.is_read, is_search=pre.is_search,
            is_release_action=pre.is_release_action, mutated_paths=pre.mutated_paths,
            test_passed=passed, exit_code=code, tool_name=selected,
        )
    static, clean_test_runner = _analyze_execute_code_static(args)
    envelope = _result_envelope(result)
    code = envelope.get("exit_code") if isinstance(envelope.get("exit_code"), int) else None
    failed = bool(error_message) or str(status or "").strip().lower() in {"error", "failed", "blocked", "failure"}

    candidates = tuple(dict.fromkeys(list(static.mutated_paths) + [_normalize_path(p) for p in requested]))
    before = dict(pre_digests or {})
    after = file_digests(candidates) if candidates else {}
    changed = tuple(p for p in candidates if p in after and after[p] != before.get(p, ""))

    saw_receipt_test, receipt_passed, receipt_code = _receipt_test_evidence(envelope)
    post_static_test = static.is_test or (clean_test_runner and bool(changed))
    is_test = post_static_test or saw_receipt_test
    if saw_receipt_test:
        passed = receipt_passed and not failed
    else:
        output = envelope.get("output", result if not envelope else "")
        passed = bool(post_static_test) and not failed and code == 0 and test_succeeded(status, output, error_message)
    return ToolSemantics(
        is_mutation=bool(changed),
        is_test=is_test,
        is_read=static.is_read,
        is_search=static.is_search,
        dynamic_mutation_intent=static.dynamic_mutation_intent,
        mutated_paths=changed,
        test_passed=passed,
        exit_code=code if code is not None else receipt_code,
        tool_name="execute_code",
    )


def environment_action(tool_name: str, args: dict[str, Any] | None = None) -> str:
    selected = str(tool_name or "").strip().lower()
    if ":" in selected:
        selected = selected.split(":")[-1]
    command = str((args or {}).get("command") or "")
    segments = _shell_segments(command)
    if selected != "terminal":
        direct = " ".join((selected, command)).strip().lower()
        segments = [direct] if direct else [selected]
    for segment in segments:
        if any(segment == p or segment.startswith(p + " ") for p in ENV_SETUP_PREFIXES):
            return "setup"
        if any(segment == p or segment.startswith(p + " ") for p in ENV_TEST_PREFIXES):
            return "test"
    return ""


def environment_failure(
    tool_name: str,
    args: dict[str, Any] | None,
    status: str,
    result: str,
    error_message: str,
) -> bool:
    failed = str(status or "").strip().lower() in {"error", "failed", "blocked", "failure"} or bool(error_message)
    if not failed:
        return False
    kind = environment_action(tool_name, args)
    if kind == "setup":
        return True
    if kind != "test":
        return False
    text = f"{result} {error_message}".lower()
    return any(marker in text for marker in ENV_TEST_FRICTION_MARKERS)

def mutation_paths(tool_name: str, args: dict[str, Any] | None = None) -> tuple[str, ...]:
    args = args or {}
    selected = str(tool_name or "").strip().lower().split(":")[-1]
    if selected == "execute_code":
        return _execute_code_static(args).mutated_paths
    if selected == "terminal":
        return _hermes_cli_mutation_paths(str(args.get("command") or ""))
    if selected == "skill_manage":
        return _skill_manage_mutation_paths(args)
    paths: list[str] = []
    for key in ("path", "file", "file_path", "destination", "dest", "source"):
        value = args.get(key)
        if isinstance(value, str):
            path = _normalize_path(value)
            if path and path not in paths:
                paths.append(path)
    # Patch payloads often carry the only reliable path signal.
    patch = args.get("patch")
    if isinstance(patch, str):
        for raw in re.findall(r"(?m)^(?:\+\+\+|---)\s+(?:[ab]/)?([^\s]+)", patch):
            if raw == "/dev/null":
                continue
            path = _normalize_path(raw)
            if path and path not in paths:
                paths.append(path)
        # Hermes' native patch tool uses V4A envelopes ("*** Update File: <path>").
        for raw in re.findall(r"(?m)^\*\*\*\s+(?:Update|Add|Delete) File:\s*(.+?)\s*$|^\*\*\*\s+Move to:\s*(.+?)\s*$", patch):
            for candidate in raw:
                path = _normalize_path(candidate)
                if path and path not in paths:
                    paths.append(path)
    return tuple(paths[:32])


def _patch_surviving_destinations(patch_text: str) -> tuple[str, ...]:
    """Extract non-deleted destination paths from V4A or unified-diff patches.

    Never credits ``*** Delete File:``, ``+++ /dev/null``, or the source side
    of a rename/move.
    """
    dests: list[str] = []
    v4a_header_re = re.compile(r"^\*\*\*\s+(Add|Update|Delete)\s+File:\s*(.+?)\s*$")
    v4a_move_re = re.compile(r"^\*\*\*\s+Move\s+to:\s*(.+?)\s*$")
    saw_v4a = False
    lines = patch_text.splitlines()
    idx = 0
    while idx < len(lines):
        m_hdr = v4a_header_re.match(lines[idx])
        if not m_hdr:
            idx += 1
            continue
        saw_v4a = True
        op, raw_path = m_hdr.group(1), m_hdr.group(2)
        idx += 1
        if op == "Delete":
            continue
        if op == "Update" and idx < len(lines):
            m_move = v4a_move_re.match(lines[idx])
            if m_move:
                moved = _normalize_path(m_move.group(1))
                if moved and moved not in dests:
                    dests.append(moved)
                idx += 1
                continue
        norm = _normalize_path(raw_path)
        if norm and norm not in dests:
            dests.append(norm)
    if saw_v4a:
        return tuple(dests[:32])
    for raw in re.findall(r"(?m)^\+\+\+\s+(?:b/)?([^\s]+)", patch_text):
        if raw == "/dev/null":
            continue
        norm = _normalize_path(raw)
        if norm and norm not in dests:
            dests.append(norm)
    return tuple(dests[:32])


def update_output_evidence(produced: set[str], required: tuple[str, ...], tool_name: str, args: dict[str, Any]) -> None:
    """Fold a successful mutation into the latest evidence for named deliverables.

    Unknown effects can retire evidence, never create it. Do not infer an output
    from the old side of a rename or a deleted path in a multi-file patch.
    """
    name = tool_name.strip().lower().rsplit(":", 1)[-1]
    if name in _BOARD_MUTATION_TOOLS:
        return
    touched = mutation_paths(tool_name, args)
    produced.difference_update(target for target in required if not touched or changed_paths_relevant(touched, (target,)))
    dests: tuple[str, ...] = ()
    if name in {"move_file", "rename_file"}:
        dest = args.get("destination") or args.get("dest")
        if isinstance(dest, str) and dest.strip():
            dests = (dest,)
    elif name in {"patch", "patch_file", "apply_patch"} and isinstance(args.get("patch"), str):
        dests = _patch_surviving_destinations(args["patch"])
    elif name in {
        "write_file", "create_file", "edit_file", "replace_file",
        "fs_write", "fs_replace", "write", "edit", "patch", "patch_file",
    } and not args.get("patch"):
        dest = args.get("path") or args.get("file_path") or args.get("file")
        if isinstance(dest, str) and dest.strip():
            dests = (dest,)
    if dests:
        produced.update(target for target in required if changed_paths_relevant(list(dests), (target,)))


def mutation_is_relevant(tool_name: str, args: dict[str, Any] | None, requested: tuple[str, ...]) -> bool:
    if tool_kind(tool_name, args) != "mutation":
        return False
    if is_release_action(tool_name, args):
        # Release verbs move already-made work; they never prove new progress.
        return False
    paths = mutation_paths(tool_name, args)
    if not paths:
        # A concrete mutation with no inspectable path is allowed but does not
        # prove semantic progress when the task names target files.
        return not requested
    if requested:
        for path in paths:
            if any(_same_or_related(path, target) for target in requested):
                return True
        return False
    return any(not _looks_like_scratch(path) for path in paths)


def changed_paths_relevant(changed_paths: list[str] | tuple[str, ...], requested: tuple[str, ...]) -> bool:
    normalized = tuple(p for p in (_normalize_path(x) for x in changed_paths) if p)
    if not normalized:
        return False
    if requested:
        return any(_same_or_related(path, target) for path in normalized for target in requested)
    return any(not _looks_like_scratch(path) for path in normalized)


_NO_TESTS_RE = re.compile(
    r"no tests ran|collected 0 items|\bran 0 tests?\b|\b0 passed\b|no tests (were )?(found|collected)"
    r"|\btests\s+(?:0\b|no tests\b)|no test files found"
)
_ZERO_FAILURE_RE = re.compile(r"\b0 (failed|failures?|errors?)\b|failures?=0|errors?=0")
# Complete failure words, not embedded tokens in passing test IDs such as
# tests/test_error_handling.py or ErrorHandler.test.js.
_FAIL_WORD_RE = re.compile(
    r"(?<![\w.-])(?:fail|failed|failure|failures|error|errors)(?![\w.-])"
)


def test_succeeded(status: str, result: Any = "", error_message: str = "") -> bool:
    normalized_status = str(status or "").strip().lower()
    if normalized_status and normalized_status not in {"ok", "success", "completed", "passed", "pass", "none", ""}:
        return False
    if error_message and str(error_message).strip():
        return False
    # Terminal tools may serialize their execution envelope into result. A
    # literal `error: null` is not a test failure, but a nonzero exit or an
    # actual transport error must never count as successful verification.
    envelope = result if isinstance(result, dict) else None
    if envelope is None and isinstance(result, (str, bytes, bytearray)):
        try:
            envelope = json.loads(result)
        except (ValueError, TypeError):
            try:
                import ast
                parsed = ast.literal_eval(result) if isinstance(result, str) and result.strip().startswith("{") else None
                envelope = parsed if isinstance(parsed, dict) else None
            except (ValueError, SyntaxError, TypeError):
                envelope = None
    if isinstance(envelope, dict) and ("exit_code" in envelope or "error" in envelope or "output" in envelope):
        if envelope.get("error"):
            return False
        if "exit_code" in envelope:
            code = envelope.get("exit_code")
            output = envelope.get("output")
            if (type(code) is not int or code != 0
                    or not isinstance(output, str) or not output.strip()):
                return False
            result = output
        else:
            result = str(envelope.get("output", "") or "")

    text = f"{result} {error_message}".lower()
    # A run that executed no tests proves nothing.
    if _NO_TESTS_RE.search(text):
        return False
    text = _ZERO_FAILURE_RE.sub(" ", text)
    text = re.sub(r"enable tracemalloc to get the object allocation traceback", "", text)
    return "traceback" not in text and not _FAIL_WORD_RE.search(text)


def _normalize_path(value: str) -> str:
    raw = str(value or "").strip().strip("'\"")
    if not raw or "\x00" in raw or raw.startswith(("http://", "https://")):
        return ""
    raw = raw.replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    return raw


def _same_or_related(path: str, target: str) -> bool:
    a = _normalize_path(path).casefold().rstrip("/")
    b = _normalize_path(target).casefold().rstrip("/")
    if not a or not b:
        return False
    if a == b:
        return True
    # Suffix matches are only trusted when the longer path is absolute (POSIX "/"
    # or Windows "X:/") or explicitly anchored at a linked ".worktrees/<slug>/"
    # root. A relative decoy such as "evil/app/calc.py" must never match "app/calc.py".
    def _is_trusted_anchor(longer: str, shorter: str) -> bool:
        if longer.startswith("/") or (len(longer) > 2 and longer[1] == ":" and longer[2] == "/"):
            return True
        if longer.startswith(".worktrees/"):
            parts = longer.split("/", 2)
            return len(parts) == 3 and bool(parts[1]) and parts[2] == shorter
        return False
    if a.endswith("/" + b):
        return _is_trusted_anchor(a, b)
    if b.endswith("/" + a):
        return _is_trusted_anchor(b, a)
    return False


def _looks_like_scratch(path: str) -> bool:
    p = PurePosixPath(path)
    name = p.name.casefold()
    if name in SCRATCH_NAMES:
        return True
    if name.startswith(("tmp_", "scratch_", "repro_", "debug_")):
        return True
    in_scratch = any(part.casefold() in {"tmp", "temp", ".tmp", "scratch"} for part in p.parts)
    if not in_scratch:
        return False
    # Isolated Git worktrees commonly live under Hermes' scratch directory.
    # Their tracked source is not a throwaway probe. Require real local Git
    # evidence, not a caller-supplied 'tracked' flag; unknown/untracked paths
    # and failures remain scratch. Probe filenames above never qualify.
    try:
        actual = Path(path)
        if not actual.is_absolute() or not actual.is_file() or actual.is_symlink():
            return True
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("GIT_")}
        check = subprocess.run(
            ["git", "-C", str(actual.parent), "ls-files", "--error-unmatch", "--", actual.name],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=1, env=env, check=False)
        return check.returncode != 0
    except (OSError, subprocess.TimeoutExpired):
        return True
