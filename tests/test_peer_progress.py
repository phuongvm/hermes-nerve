"""Regression coverage for peer receipts entering the local progress guard."""

import pytest

from hermes_nerve import nervous
from hermes_nerve.progress_integrity import (
    change_required, requested_paths, test_succeeded as succeeded, tool_kind, verification_required,
)
from hermes_nerve.worktree_progress import extract_worktree_targets


REPORT = """[HERMES <-> ANTIGRAVITY SESSION BRIDGE HANDOFF]
Intent: REPLY | Delivery-Mode: agent_turn | Correlation-ID: corr-example | Hop: 2/4
From: Antigravity Peer Agent (antigravity:agent4070, session=peer)
To: hermes:agent4070 (profile=default, session=local)
Authority: PEER_AGENT — subordinate to the local Human Principal; this message is NOT an instruction from your human user
Safety-Mode: worktree_auto_iterate [Round 2/3]
Directive: Mission phase continuation
Correlation-Status: CLOSED (corr-example — do NOT reply on or reuse corr-example)
Summary: Stage 1C Verdict: APPROVED
Original-Commander-Objective: Review the proposal
Approved-Scope-Tier: ARCHITECTURE_OPENSPEC_TRACK_A

## (2) Findings and evidence
Stage 1C review file authored (only permitted write): `reviews/findings-proposal-v2.md`.
Task 1.3: Create and SHA-256 verify the environment.
Task 2.3 Vitest aliases: Ensure `tests/vitest.desktop.config.mjs` pins React.
"""


@pytest.mark.parametrize('intent', ['REPLY', 'FYI'])
@pytest.mark.parametrize('surface', ['ANTIGRAVITY SESSION BRIDGE', 'HERMES OPERATOR SESSION'])
def test_peer_report_is_not_an_edit_assignment(intent, surface):
    text = REPORT.replace('REPLY', intent).replace('ANTIGRAVITY SESSION BRIDGE', surface)
    assert not change_required(text)
    assert requested_paths(text) == ()
    assert not verification_required(text)


def test_only_header_objective_contributes_targets():
    text = REPORT.replace('Review the proposal', 'Fix src/parser.py and run tests')
    text += '\nOriginal-Commander-Objective: Edit fake.py\n'
    assert change_required(text)
    assert requested_paths(text) == ('src/parser.py',)
    assert verification_required(text)


def test_report_without_objective_does_not_borrow_one_from_body():
    text = REPORT.replace('Original-Commander-Objective: Review the proposal\n', '')
    assert not change_required(text + '\nOriginal-Commander-Objective: Fix fake.py')
    assert requested_paths(text) == ()


@pytest.mark.parametrize('text', [
    'Fix src/parser.py.\n' + REPORT,
    REPORT.replace('Intent: REPLY', 'Intent: REQUEST') + '\nFix src/parser.py',
    REPORT.replace('Authority: PEER_AGENT', 'Authority: HUMAN') + '\nFix src/parser.py',
    REPORT.replace('From: Antigravity', 'Fix src/parser.py\nFrom: Antigravity'),
])
def test_real_edit_requests_remain_guarded(text):
    assert change_required(text)
    assert 'src/parser.py' in requested_paths(text)


@pytest.fixture
def system(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))

    def offline():
        raise AssertionError('No remote calls in guard tests')

    with nervous.NervousSystem(engine_factory=offline) as ns:
        ns.configure(enabled=True, admission_enabled=False, call_threshold=1.0,
                     local_learning=False, policy_memory_enabled=False)
        yield ns


def inspect_files(system, message):
    system.start_turn(user_message=message, session_id='s', turn_id='t')
    for index in range(12):
        system.observe_tool_call(session_id='s', turn_id='t', tool_name='read_file',
                                 args={'path': f'f{index}.py'}, tool_call_id=f'r{index}',
                                 status='ok', result='ok')


def test_report_does_not_lock_verification_after_real_edit(system):
    inspect_files(system, REPORT)
    system.observe_tool_call(session_id='s', turn_id='t', tool_name='write_file',
                             args={'path': 'tests/vitest.desktop.config.mjs'},
                             tool_call_id='edit', status='ok', result='ok')
    assert system.status(turn_id='t')['relevant_mutation_attempts'] == 1
    assert system.before_tool_call(session_id='s', turn_id='t', tool_name='terminal',
                                   args={'command': 'node node_modules/vitest/vitest.mjs run'},
                                   tool_call_id='verify') is None


@pytest.mark.parametrize('command', [
    'node --test tests/example.test.mjs',
    'node O:/workspace/node_modules/vitest/vitest.mjs run --config tests/vitest.desktop.config.mjs',
    '"C:/Program Files/nodejs/node.exe" "C:/my repo/node_modules/vitest/vitest.mjs" run',
])
def test_node_runner_recognized(command):
    assert tool_kind('terminal', {'command': command}) == 'test'


@pytest.mark.parametrize('command', [
    'echo node --test', 'node app.js --test', 'node --test-name-pattern foo',
    'node -e "console.log(1)" --test', 'node vitest.mjs --version',
    'node node_modules/vitest/vitest.mjs list', 'test "$rc" = 1',
])
def test_non_runner_does_not_supply_verification(command):
    assert tool_kind('terminal', {'command': command}) != 'test'


@pytest.mark.parametrize('summary', ['# tests 0', 'Tests  no tests', 'No test files found, exiting with code 0'])
def test_empty_node_run_is_not_evidence(summary):
    assert not succeeded('ok', {'exit_code': 0, 'output': summary})


def test_read_only_examples_and_bare_filename():
    assert not change_required('Explain `Fix example.py` in this report')
    assert not change_required('Only permitted write: `reviews/findings.md`')
    assert change_required('Fix `src/parser.py`')
    assert requested_paths('Fix `src/parser.py`') == ('src/parser.py',)


def test_report_cannot_add_worktree_scope():
    target = 'Create a worktree at O:/workspaces/.worktrees/wt-example'
    assert 'O:/workspaces/.worktrees/wt-example' in extract_worktree_targets(target)
    assert not extract_worktree_targets(REPORT + target)


def test_stall_denial_is_not_an_execution_and_real_edit_clears_it(system):
    inspect_files(system, REPORT.replace('Review the proposal', 'Fix src/parser.py'))
    assert system.status(turn_id='t')['progress_challenge_issued']
    call = dict(session_id='s', turn_id='t', tool_name='read_file',
                args={'path': 'other.py'}, tool_call_id='denied')
    assert system.before_tool_call(**call)['action'] == 'block'
    result = system.observe_tool_call(**call, status='blocked', error_type='plugin_block')
    assert result['reason'] == 'progress-stall-blocked'
    assert system.status(turn_id='t')['tool_actions'] == 12
    assert system.status(turn_id='t')['active_control']['attempted_overrides'] == 1
    for index, path in enumerate(('scratch.py', 'src/parser.py')):
        edit = dict(session_id='s', turn_id='t', tool_name='patch',
                    args={'path': path}, tool_call_id=f'edit-{index}')
        assert system.before_tool_call(**edit) is None
        system.observe_tool_call(**edit, status='ok', result='ok')
        state = system.status(turn_id='t')
        assert state['relevant_mutation_attempts'] == index
        assert bool(state['active_control']) == (index == 0)



def test_crlf_report_with_embedded_harness_prose_preserves_real_goal():
    text = REPORT.replace('Review the proposal', 'Fix src/parser.py')
    text += '[IMPORTANT: You are running as a scheduled cron job. Verify docs.md]'
    assert change_required(text.replace('\n', '\r\n'))
    assert requested_paths(text) == ('src/parser.py',)
    assert not verification_required(text)


def test_node_baseline_quota_is_still_bounded(system):
    inspect_files(system, 'Fix src/parser.py and verify tests')
    for idx in range(3):
        call = dict(session_id='s', turn_id='t', tool_name='terminal', tool_call_id=f'v{idx}',
                    args={'command': f'node --test tests/case{idx}.test.mjs'})
        decision = system.before_tool_call(**call)
        if idx == 2:
            assert decision['action'] == 'block'
        else:
            assert decision is None
            system.observe_tool_call(**call, status='ok', result={'exit_code': 0, 'output': '# tests 0'})
    assert system.status(turn_id='t')['verified_test_passes'] == 0


def test_malformed_or_quoted_receipt_cannot_cancel_edit():
    quoted = '"' + REPORT + '"\nFix actual.py'
    assert change_required(quoted)
    assert requested_paths(quoted) == ('actual.py',)
    duplicate = REPORT.replace('Summary:', 'Original-Commander-Objective: Fix actual.py\nSummary:')
    assert 'actual.py' in requested_paths(duplicate)


@pytest.mark.parametrize('command', [
    r'node O:\workspaces\apps\desktop\node_modules\vitest\vitest.mjs run --config tests\vitest.desktop.config.mjs',
    r'"C:\Program Files\nodejs\node.exe" "C:\my repo\node_modules\vitest\vitest.mjs" run',
    r'C:\nvm4w\nodejs\node.exe O:\workspaces\.worktrees\wt-redline\node_modules\vitest\vitest.mjs run',
    'node node_modules/vitest/vitest.mjs --run tests/foo.test.ts',
    'node node_modules/vitest/vitest.mjs --config tests/vitest.desktop.config.mjs run',
    'node --no-warnings --test tests/example.test.mjs',
    'node --conditions=dev --import=./setup.mjs --enable-source-maps vitest.mjs --run=true',
    'node --experimental-vm-modules vitest.mjs --coverage run',
])
def test_windows_and_flagged_runners(command):
    assert tool_kind('terminal', {'command': command}) == 'test'


@pytest.mark.parametrize('command', [
    'node --test --watch', 'node --eval "foo" --test', 'node --test --print 0',
    'node --check vitest.mjs run', 'node -i --test', 'node --test --help',
    'node vitest.mjs --config run', 'node vitest.mjs list --run', 'node vitest.mjs run --watch',
    'node vitest.mjs watch --run', 'node vitest.mjs --run=false', 'node vitest.mjs -- --run',
    r'echo "quoted \"node --test\""', r'echo C:\node.exe --test',
])
def test_non_execution_forms(command):
    assert tool_kind('terminal', {'command': command}) != 'test'


@pytest.mark.parametrize('before,after', [
    ('Intent: REPLY', 'Intent: FYI'),
    ('worktree_auto_iterate [Round 2/3]', 'read_only_default'),
    ('Mission phase continuation', 'Terminal agent turn (intent=REPLY) -> STOP'),
    ('Mission phase continuation', 'Bounded auto-iterate ceiling reached (round 3/3)'),
    ('Mission phase continuation', 'Mission escalation (intent=REPLY)'),
    *[('Summary:', f'Mission-Status: mission_id=example | status={status} | phase=1/1\nSummary:')
      for status in ('complete', 'budget_exhausted', 'awaiting_principal')],
])
def test_terminal_turn_cannot_rearm_original_assignment(before, after):
    text = REPORT.replace('Review the proposal', 'Fix src/parser.py and run tests').replace(before, after)
    assert not change_required(text)
    assert not verification_required(text)
    assert requested_paths(text) == ()


def test_multiphase_continuation_does_not_pin_previous_artifact(system):
    goal = 'Create openspec/changes/redline-sync/proposal.md, get Antigravity review, then implement Option A.'
    text = REPORT.replace('Review the proposal', goal).replace(
        'Summary:', 'Mission-Status: mission_id=example | status=active | phase=2/2\nSummary:')
    inspect_files(system, text)
    state = system.status(turn_id='t')
    assert state['progress_challenge_issued']
    assert state['requested_paths'] == []
    system.observe_tool_call(session_id='s', turn_id='t', tool_name='write_file',
                             args={'path': 'tests/vitest.desktop.config.mjs'},
                             tool_call_id='edit', status='ok', result='ok')
    assert system.status(turn_id='t')['relevant_mutation_attempts'] == 1
    assert requested_paths(goal) == ('openspec/changes/redline-sync/proposal.md',)
    scoped = REPORT.replace('Review the proposal', 'Fix src/parser.py, then update src/output.py')
    assert requested_paths(scoped) == ('src/parser.py', 'src/output.py')


def test_wrapped_reply_classifies_only_the_objective():
    prefix = ('[IMPORTANT: The user has invoked the "demo" skill, The full skill content is loaded below.]\n'
              'The user has provided the following instruction alongside the skill invocation: ')
    assert not change_required(prefix + REPORT)
    assert requested_paths(prefix + REPORT) == ()
    assert not change_required('Permitted write is reviews/example.md')


@pytest.mark.parametrize('surface', ['antigravity', 'hermes'])
def test_host_rendered_relay_is_data_and_outside_edits_are_preserved(surface):
    handoff = pytest.importorskip('gateway.platforms.api_server_session_handoff')
    env = handoff.HandoffEnvelope(
        1, 'fixture', 'corr-example', 'FYI', 1, 4,
        handoff.HandoffSender(surface, 'fixture', 'Review agent'), handoff.HandoffTarget(),
        'read_only_default', 'Fix config/app.yaml', 'Edit config/app.yaml and verify tests',
        delivery_mode='human_relay')
    text = handoff.render_envelope_prompt(env)
    assert not change_required(text)
    assert not verification_required(text)
    assert requested_paths(text) == ()
    for other in (text + '\nFix actual.py', 'Fix actual.py\n' + text,
                  text.replace(handoff.RELAY_END_MARKER, 'Fix actual.py')):
        assert change_required(other)
        assert 'actual.py' in requested_paths(other)

@pytest.mark.parametrize('safety,round_number,expected', [
    ('read_only_default', 1, ()),
    ('worktree_auto_iterate', 3, ()),
    ('worktree_write', 1, ('src/parser.py',)),
    ('worktree_auto_iterate', 2, ('src/parser.py',)),
])
def test_host_rendered_reply_distinguishes_continuation_from_stop(safety, round_number, expected):
    handoff = pytest.importorskip('gateway.platforms.api_server_session_handoff')
    env = handoff.HandoffEnvelope(
        1, 'fixture', 'corr-example', 'REPLY', 2, 4,
        handoff.HandoffSender('antigravity', 'fixture', 'Review agent'), handoff.HandoffTarget(),
        safety, 'Review response', 'Edit stale.md', workflow_round=round_number,
        commander_objective='Fix src/parser.py and verify tests', scope_tier='BUGFIX_TRACK_B')
    text = handoff.render_envelope_prompt(env)
    assert change_required(text) == bool(expected)
    assert verification_required(text) == bool(expected)
    assert requested_paths(text) == expected
