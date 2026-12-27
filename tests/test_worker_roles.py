"""Exercise real worker admission, child lifetimes and merge handoff with local fixtures."""

import subprocess
import sys
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import patch

from aha3d.engine.budget import BudgetStop, TokenBudgetStop
from aha3d.engine.decision import AuthenticationRequired, PermissionDenied
from aha3d.io import file_record, read, write
from aha3d.owned_process import cancel_event
from aha3d.video_input import agent_geometry, coverage_conversation, coverage_dispatch, geometry_resume
from aha3d.video_input import refinement_session as session

# Only the child model and rendering work are replaced. Dispatch still seeds,
# locks, launches, collects and validates separate worker directories.
WORKER = """#!/usr/bin/env python3
import json, sys
from pathlib import Path
out = Path(sys.argv[-2])
state = json.loads((out / 'agent_state.json').read_text())
ids = state['coverage_assignment']
if ids == ['cup'] and not (out / 'retried').exists():
    (out / 'retried').touch()
    sys.exit(1)
result = dict(worker_terminal=True, coverage_group_closed=True, candidate=state['active_candidate'],
              usage={'total_tokens': 11}, handoff=dict(integrity='valid', accounting=dict(episodes_completed=1)),
              coverage_queue=dict(cursor=1, groups=[ids], dispositions={i: {'shape': {'status': 'fixed'}} for i in ids}))
(out / 'geometry_partial.json').write_text(json.dumps(result))
"""


class WorkerRoleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        worker = self.out / 'worker'
        worker.write_text(WORKER)
        worker.chmod(0o700)
        scene = self.out / 'scene.blend'
        scene.write_bytes(b'fixture')
        self.parent = str(self.out / 'candidate.json')
        write(
            self.parent,
            dict(
                candidate_id='base',
                source={},
                objects=[dict(id='chair'), dict(id='cup')],
                scene=str(scene),
                camera=str(scene),
                scene_file=file_record(scene),
                camera_file=file_record(scene),
            ),
        )
        self.batch = [(0, ['chair']), (1, ['cup'])]
        queue = dict(
            groups=[ids for _, ids in self.batch], cursor=0, dispositions={}, furniture_units=[['chair']]
        )
        self.host = dict(coverage_queues={self.parent: queue}, source_inventory={}, object_audit={})
        session.register(self.host, self.parent, status='valid')
        self.config = dict(
            runtime=dict(python=str(worker)),
            geometry_agent_mode='shared',
            harness='main',
            model='original',
            workers=dict(harness='local', model=None, reasoning_effort='high'),
            small_object_reasoning_effort='low',
            token_budget=4000,
            _token_ledger=str(self.out / 'ledger'),
        )

    def dispatch(self):
        return coverage_dispatch.dispatch(self.config, self.host, self.parent, self.batch, self.out, self.out)

    def test_parallel_routing_and_reuse(self):
        barrier = Barrier(2)
        spawn = subprocess.Popen

        def together(*args, **kwargs):
            barrier.wait(timeout=4)
            return spawn(*args, **kwargs)

        with patch.object(subprocess, 'Popen', side_effect=together):
            first = self.dispatch()
        self.assertEqual([r['status'] for r in first], ['closed', 'failed'])
        for index, effort in enumerate(['high', 'low']):
            config = read(self.out / f'group_{index}/worker_config.json')
            self.assertEqual(
                (config['harness'], config['model'], config['reasoning_effort']), ('local', None, effort)
            )
            self.assertEqual(config['geometry_agent_mode'], 'separate')
            self.assertEqual(config['_token_ledger'], self.config['_token_ledger'])
        with patch.object(subprocess, 'Popen', wraps=spawn) as launch:
            second = self.dispatch()
            self.assertEqual(launch.call_count, 1)
        self.assertEqual(second[0], first[0])
        request, _ = coverage_dispatch.merge_request(self.parent, second, SimpleNamespace(binding={}))
        self.assertEqual(request['edit_scope']['targets'], ['chair', 'cup'])
        path = self.out / 'group_0/geometry_partial.json'
        result = read(path)
        result['handoff']['integrity'] = 'invalid'
        write(path, result)
        with patch.object(subprocess, 'Popen', side_effect=AssertionError('repeated completed work')):
            self.assertNotEqual(self.dispatch()[0]['status'], 'closed')

    def test_stops_survive_restart(self):
        self.batch = self.batch[:1]
        for cls in (PermissionDenied, AuthenticationRequired, TokenBudgetStop, BudgetStop, CancelledError):
            status = getattr(cls, 'resource_stop', 'cancelled')
            with (
                self.subTest(status=status),
                patch.object(subprocess, 'Popen', side_effect=AssertionError('restarted')),
            ):
                write(
                    self.out / 'group_0/geometry_partial.json',
                    dict(worker_terminal=True, resource_stop=status),
                )
                with self.assertRaises(cls):
                    self.dispatch()
                write(self.out / 'attempt_01/thread.json', dict(calls=[dict(name='check', status=status)]))
                with self.assertRaisesRegex(ValueError, status):
                    geometry_resume.decision_directory(self.out, 'check')

    def test_active_worker_is_cancelled(self):
        event = Event()
        self.batch = self.batch[:1]
        children = []
        spawn = subprocess.Popen

        def block(command, **kwargs):
            child = spawn([sys.executable, '-c', 'import time; time.sleep(20)'], **kwargs)
            children.append(child)
            event.set()
            return child

        token = cancel_event.set(event)
        try:
            with patch.object(subprocess, 'Popen', side_effect=block), self.assertRaises(CancelledError):
                self.dispatch()
        finally:
            cancel_event.reset(token)
        self.assertLess(children[0].returncode, 0)

    def test_resume_merge_reviewer_with_pending_evidence(self):
        state = dict(
            control_policy=session.POLICY,
            next_turn=5,
            decision_prefix='test',
            candidates=[],
            findings=[],
            display_queue=[dict(receipt='r', remaining=['second'])],
            delivered_receipts={'r': dict(images=['first'])},
        )
        config = dict(
            self.config,
            frames='frames',
            cameras='cameras',
            geometry_deadline_unix=1,
            merge=dict(harness='merge', model='reviewer', reasoning_effort='low'),
        )
        coverage_conversation.rotate(state, None, 4, 'merge', config)
        coverage_conversation.rotate(state, None, 4, 'episode', config)
        self.assertEqual(state['display_queue'][0]['remaining'], ['first', 'second'])
        self.assertEqual(state['delivered_receipts'], {})
        write(self.out / 'agent_state.json', state)
        # The expired deadline permits reopening the exact conversation but no paid turns.
        with patch.object(agent_geometry, 'load_inputs', return_value=SimpleNamespace(binding={})):
            agent_geometry.run(config, self.out, self.out)
        resumed = read(self.out / 'coverage_decisions/merge_00004/thread.json')
        self.assertEqual(
            (resumed['harness'], resumed['model'], resumed['effort']), ('merge', 'reviewer', 'low')
        )
        self.assertEqual(resumed['calls'], [])
