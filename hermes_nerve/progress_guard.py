"""Guard v3 module 4: ProgressGuardStateMachine.

Separates pure supervision state transitions and pre-tool stall decisions from
``NervousSystem``'s asynchronous I/O, metrics, and receipt persistence.

Two threshold profiles coexist cleanly (B6):
* Immediate 12-action ``GUARDED`` block on trusted ``TaskIntent`` assignments
  (including resumed exhausted budgets across turns and compression rotation)
  and on ``PINNED`` single-target imperatives.
* Two-stage ``12..15`` ``CHALLENGE`` -> ``>= 16`` ``GUARDED`` ramp on untrusted
  or root ``ADVISORY`` and ``OPEN`` coding turns.

Self-blocks (``progress_stall_blocked``) NEVER increment ``tool_actions``;
repeated override attempts under an active stall increment
``stall_override_attempts`` so ``local-loop-breaker`` escalates only on genuine
post-exhaustion thrash.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

GuardPhase = Literal["EXEMPT", "OBSERVE", "CHALLENGE", "GUARDED", "CLEARED"]

PROGRESS_CHALLENGE_AFTER = 12
PROGRESS_BLOCK_AFTER = 16
MAX_WORKTREE_PREP_UNDER_STALL = 2
MAX_BASELINE_TESTS_UNDER_STALL = 2
MAX_UNVERIFIED_WORKTREE_CANDIDATES_UNDER_STALL = 4
MAX_UNSUPERVISED_COMPLETION_NUDGES = 2

STALL_BLOCK_MESSAGE = (
    "Nerve progress guard requires task-relevant implementation now. "
    "Read/search/test-only actions are paused; mutation tools remain available. "
    "A scratch or unrelated file will not clear the guard."
)


@dataclass(frozen=True)
class PostObserveTransition:
    next_phase: GuardPhase
    issue_soft_challenge: bool = False
    activate_stall_control: bool = False


@dataclass(frozen=True)
class GuardPreToolDecision:
    action: Literal["allow", "block"]
    next_phase: GuardPhase
    disposition: str
    increment_tool_actions: bool
    increment_stall_overrides: bool = False
    escalate_loop_breaker: bool = False
    clear_stall_control: bool = False
    increment_worktree_candidates: bool = False
    increment_baseline_tests: bool = False
    increment_worktree_prep: bool = False
    message: str = ""


class ProgressGuardStateMachine:
    """Stateless transition calculator for Guard v3 supervision phases."""

    def __init__(
        self,
        *,
        challenge_after: int = PROGRESS_CHALLENGE_AFTER,
        block_after: int = PROGRESS_BLOCK_AFTER,
        max_worktree_prep: int = MAX_WORKTREE_PREP_UNDER_STALL,
        max_baseline_tests: int = MAX_BASELINE_TESTS_UNDER_STALL,
        max_worktree_candidates: int = MAX_UNVERIFIED_WORKTREE_CANDIDATES_UNDER_STALL,
    ) -> None:
        self.challenge_after = int(challenge_after)
        self.block_after = int(block_after)
        self.max_worktree_prep = int(max_worktree_prep)
        self.max_baseline_tests = int(max_baseline_tests)
        self.max_worktree_candidates = int(max_worktree_candidates)

    @staticmethod
    def uses_immediate_block(*, trusted_task_intent: bool, has_pinned_target: bool) -> bool:
        return bool(trusted_task_intent or has_pinned_target)

    def initial_phase(
        self,
        *,
        change_required: bool,
        immediate_block: bool,
        tool_actions: int = 0,
        relevant_mutation_attempts: int = 0,
    ) -> GuardPhase:
        if not change_required:
            return "EXEMPT"
        if relevant_mutation_attempts > 0:
            return "CLEARED"
        if immediate_block and tool_actions >= self.challenge_after:
            return "GUARDED"
        if not immediate_block and tool_actions >= self.block_after:
            return "GUARDED"
        if not immediate_block and tool_actions >= self.challenge_after:
            return "CHALLENGE"
        return "OBSERVE"

    def after_observation(
        self,
        *,
        current_phase: GuardPhase,
        change_required: bool,
        immediate_block: bool,
        tool_actions: int,
        relevant_mutation_attempts: int,
        challenge_already_issued: bool,
        stall_control_active: bool,
    ) -> PostObserveTransition:
        if not change_required:
            return PostObserveTransition(next_phase="EXEMPT")
        if relevant_mutation_attempts > 0:
            return PostObserveTransition(next_phase="CLEARED")
        if immediate_block:
            if tool_actions >= self.challenge_after:
                return PostObserveTransition(
                    next_phase="GUARDED",
                    issue_soft_challenge=not challenge_already_issued,
                    activate_stall_control=not stall_control_active,
                )
            return PostObserveTransition(next_phase="OBSERVE")
        if tool_actions >= self.block_after:
            return PostObserveTransition(
                next_phase="GUARDED",
                issue_soft_challenge=not challenge_already_issued,
                activate_stall_control=not stall_control_active,
            )
        if tool_actions >= self.challenge_after:
            return PostObserveTransition(
                next_phase="CHALLENGE",
                issue_soft_challenge=not challenge_already_issued,
                activate_stall_control=False,
            )
        return PostObserveTransition(next_phase="OBSERVE")

    def evaluate_under_stall(
        self,
        *,
        exec_admit: bool,
        relevant_mutation: bool,
        is_mutation: bool,
        has_worktree_snapshot: bool,
        unverified_worktree_attempts: int,
        is_test: bool,
        baseline_test_runs: int,
        is_worktree_prep: bool,
        worktree_prep_attempts: int,
        same_action: bool,
        stall_override_attempts: int,
        loop_breaker_threshold: int = 3,
    ) -> GuardPreToolDecision:
        if exec_admit:
            return GuardPreToolDecision(
                action="allow",
                next_phase="GUARDED",
                disposition="execute_code_admitted_under_stall",
                increment_tool_actions=True,
            )
        if relevant_mutation:
            return GuardPreToolDecision(
                action="allow",
                next_phase="CLEARED",
                disposition="control_followed",
                increment_tool_actions=True,
                clear_stall_control=True,
            )
        if is_mutation:
            return GuardPreToolDecision(
                action="allow",
                next_phase="GUARDED",
                disposition="unrelated_mutation_under_stall",
                increment_tool_actions=True,
            )
        if has_worktree_snapshot and unverified_worktree_attempts < self.max_worktree_candidates:
            return GuardPreToolDecision(
                action="allow",
                next_phase="GUARDED",
                disposition="worktree_mutation_candidate_under_stall",
                increment_tool_actions=True,
                increment_worktree_candidates=True,
            )
        if is_test and baseline_test_runs < self.max_baseline_tests and not same_action:
            return GuardPreToolDecision(
                action="allow",
                next_phase="GUARDED",
                disposition="baseline_test_under_stall",
                increment_tool_actions=True,
                increment_baseline_tests=True,
            )
        if is_worktree_prep and worktree_prep_attempts < self.max_worktree_prep and not same_action:
            return GuardPreToolDecision(
                action="allow",
                next_phase="GUARDED",
                disposition="worktree_prep_under_stall",
                increment_tool_actions=True,
                increment_worktree_prep=True,
            )
        next_overrides = int(stall_override_attempts) + 1
        return GuardPreToolDecision(
            action="block",
            next_phase="GUARDED",
            disposition="progress_stall_blocked",
            increment_tool_actions=False,
            increment_stall_overrides=True,
            escalate_loop_breaker=next_overrides >= max(2, int(loop_breaker_threshold)),
            message=STALL_BLOCK_MESSAGE,
        )


__all__ = [
    "GuardPhase",
    "GuardPreToolDecision",
    "MAX_BASELINE_TESTS_UNDER_STALL",
    "MAX_UNSUPERVISED_COMPLETION_NUDGES",
    "MAX_UNVERIFIED_WORKTREE_CANDIDATES_UNDER_STALL",
    "MAX_WORKTREE_PREP_UNDER_STALL",
    "PROGRESS_BLOCK_AFTER",
    "PROGRESS_CHALLENGE_AFTER",
    "PostObserveTransition",
    "ProgressGuardStateMachine",
    "STALL_BLOCK_MESSAGE",
]
