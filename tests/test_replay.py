"""Record and replay normalized agent results without a live provider."""

import json
import os
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from aha3d.engine.decision import STRING, DecisionError, OutputGuardError, Thread, strict_object
from aha3d.engine.replay_provider import ReplayMismatchError, ReplaySession, ReplayThread
from aha3d.io import read, write
from tools.record_replay_fixture import record_fixture

SCHEMA = strict_object(dict(script_path=STRING))
ANSWER = dict(script_path='generated/chair.py')
USAGE = dict(input_tokens=4, output_tokens=3, total_tokens=7, calls=1, accounting_available=True)
RESULT = dict(type='result', stop_reason='end_turn', text=json.dumps(ANSWER), usage=USAGE)


class Replay(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.run = self.root / 'run'
        self.fixture = self.root / 'fixture'
        self.workspace = self.root / 'workspace'
        self.workspace.mkdir()
        script = self.run / ANSWER['script_path']
        script.parent.mkdir(parents=True)
        script.write_text('# build a chair\n')

    def record(self, terminal=RESULT):
        folder = self.run / 'geometry' / '01_build'
        write(folder / 'schema.json', SCHEMA)
        write(folder / 'answer.json', ANSWER)
        (folder / 'prompt_01.md').write_text('Create a chair')
        (folder / 'turn_01.jsonl').write_text(json.dumps(terminal) + '\n')
        call = dict(
            name='build',
            status='validated',
            effort='low',
            attempts=[dict(timing=dict(total_s=4), context_tokens=800, context_compactions=1)],
        )
        write(
            folder.parent / 'thread.json',
            dict(transport='acp', harness='test', model='model', effort='high', calls=[call]),
        )
        record_fixture(self.run, self.fixture, include_scripts=True)

    def session(self, **options):
        session = ReplaySession(self.fixture, 'geometry', **options)
        self.addCleanup(session.close)
        return session

    def turn(self, session, prompt='Create a chair', **options):
        params = dict(
            schema=SCHEMA,
            model='model',
            effort='low',
            timeout=5,
            log=self.root / 'replay.jsonl',
            attempt={},
            guard=Mock(feed=lambda text: None),
        )
        return session.turn(prompt, [], **(params | options))

    def test_strict_match_rejects_drift_without_consuming_the_attempt(self):
        self.record()
        sleeps, cursors, attempt = [], [], {}
        session = self.session(
            workspace=self.workspace,
            clock=lambda: 0,
            sleeper=sleeps.append,
            latency_scale=0.5,
            on_cursor_advance=cursors.append,
        )
        with self.assertRaises(ReplayMismatchError) as failure:
            self.turn(session, 'Changed')
        self.assertEqual(failure.exception.details['mismatched_fields'], ['prompt_sha256'])
        self.assertEqual(cursors, [])
        self.assertEqual(self.turn(session, attempt=attempt), RESULT['text'])
        self.assertEqual(cursors, [1])
        self.assertEqual(sleeps, [2])
        self.assertEqual(attempt['usage'], USAGE)
        self.assertTrue(attempt['completed'])
        self.assertEqual(attempt['context_tokens'], 800)
        self.assertEqual(attempt['context_compactions'], 1)
        self.assertEqual(read(self.root / 'replay.jsonl'), RESULT)
        self.assertEqual((self.workspace / ANSWER['script_path']).read_text(), '# build a chair\n')
        with self.assertRaisesRegex(ReplayMismatchError, 'unexpected_extra_call'):
            self.turn(session)

    def test_structural_match_still_checks_model_and_honors_timeout(self):
        self.record()
        sleeps = []
        session = self.session(
            match_mode='structural', clock=lambda: 0, sleeper=sleeps.append, latency_scale=1
        )
        with self.assertRaisesRegex(ReplayMismatchError, 'model'):
            self.turn(session, 'Changed', model='other')
        with self.assertRaisesRegex(DecisionError, 'timed out'):
            self.turn(session, 'Changed', timeout=2)
        self.assertEqual(sleeps, [2])

    def test_rejects_partial_output(self):
        self.record(dict(type='agent_message_chunk', text=RESULT['text']))
        with self.assertRaisesRegex(DecisionError, 'no completed decision'):
            self.turn(self.session())

    def test_answer_guard_applies_to_completed_output(self):
        self.record()
        guard = Mock()
        guard.feed.return_value = 'too long'
        with self.assertRaisesRegex(OutputGuardError, 'too long'):
            self.turn(self.session(), guard=guard)
        guard.feed.assert_called_once_with(RESULT['text'])

    def test_rejects_overlap_and_never_follows_a_workspace_symlink(self):
        self.record()
        with self.assertRaises(ValueError):
            ReplayThread(self.fixture / 'thread', self.fixture, 'geometry', model='model')
        with self.assertRaisesRegex(ValueError, 'inside the fixture'):
            self.turn(self.session(), log=self.fixture / 'replay.jsonl')
        self.assertFalse((self.fixture / 'replay.jsonl').exists())
        (self.workspace / 'generated').symlink_to(self.fixture, target_is_directory=True)
        with self.assertRaises(OSError):
            self.turn(self.session(workspace=self.workspace))
        self.assertFalse((self.fixture / 'chair.py').exists())

    def test_native_recording_still_replays_without_an_agent(self):
        session = Mock(transport_monitor=None)
        session.turn.return_value = [
            dict(method='turn/started', params=dict(turn=dict(id='one'))),
            dict(
                method='item/completed',
                params=dict(turnId='one', item=dict(type='agentMessage', id='answer', text=RESULT['text'])),
            ),
            dict(method='turn/completed', params=dict(turn=dict(id='one', status='completed'))),
        ]
        with (
            patch.object(Thread, 'session', return_value=session),
            patch.object(Thread, '_sync_rollouts'),
            closing(Thread(self.run / 'geometry', model='model', config={'harness': 'native'})) as thread,
        ):
            thread.state['thread'] = 'native-thread'
            self.assertEqual(thread.ask('build', 'Create a chair', SCHEMA), ANSWER)
        record_fixture(self.run, self.fixture)
        with (
            patch.object(Thread, 'session', side_effect=AssertionError('live agent started')),
            closing(ReplayThread(self.root / 'replay', self.fixture, 'geometry', model='model')) as replay,
        ):
            self.assertEqual(replay.ask('build', 'Create a chair', SCHEMA), ANSWER)
            self.assertEqual(replay.state['replay_cursor'], 1)

    def test_record_real_decision_format_and_reopen_at_next_cursor(self):
        def reply(text, images, *, log, attempt, **options):
            Path(log).write_text(json.dumps(RESULT) + '\n')
            attempt.update(usage=USAGE, completed=True)
            return RESULT['text']

        session = Mock(session_id='test', restored=False)
        session.turn.side_effect = reply
        with (
            patch.object(Thread, '_open', return_value=session),
            closing(Thread(self.run / 'geometry', model='model', config={'harness': 'test'})) as thread,
        ):
            thread.ask('build', 'Create a chair', SCHEMA)
            thread.ask('revise', 'Adjust the chair', SCHEMA)
        record_fixture(self.run, self.fixture)

        def reopen():
            return ReplayThread(self.root / 'replay', self.fixture, 'geometry', model='model')

        with patch.object(Thread, '_open', side_effect=AssertionError('live agent started')):
            with closing(reopen()) as first:
                self.assertEqual(first.ask('build', 'Create a chair', SCHEMA), ANSWER)
                descriptors = (first._dir_fd, first._fixture_fd, first.server._fixture_fd)
            for fd in descriptors:
                with self.assertRaises(OSError):
                    os.fstat(fd)
            with closing(reopen()) as second:
                self.assertEqual(second.state['replay_cursor'], 1)
                self.assertEqual(second.ask('build', 'Create a chair', SCHEMA), ANSWER)
                self.assertEqual(second.ask('revise', 'Adjust the chair', SCHEMA), ANSWER)
                self.assertEqual(second.state['replay_cursor'], 2)
