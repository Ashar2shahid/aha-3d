"""Exercise stage ownership and recovery without a model or a GPU."""

import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from aha3d.engine import harness
from aha3d.engine.budget import BudgetStop
from aha3d.io import read
from aha3d.video_input import direct_appearance, minimum_mode

USAGE = dict(
    calls=1,
    input_tokens=42,
    cached_input_tokens=5,
    output_tokens=8,
    total_tokens=50,
    accounting_available=True,
    accounting_status='measured',
)


class AgentJobs(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.root / 'out'
        self.source = self.root / 'source.blend'
        self.source.write_bytes(b'original')
        self.config = dict(
            harness='test-agent',
            model=None,
            reasoning_effort='high',
            runtime=dict(python='python', blender='blender', device='cpu'),
            frames='frames.json',
            cameras='cameras.json',
            task_instructions='Match the rug.',
        )
        self.data = SimpleNamespace(binding={}, frames_path='frames.json', cameras_path='cameras.json')
        self.job = self.enterContext(patch.object(harness, 'run_job', side_effect=self.save_scene))

    @staticmethod
    def save_scene(config, prompt, *, cwd, env, log, report, writable, timeout):
        log.write_text('{}\n')
        report.write_text('Finished')
        name = 'scene.blend' if writable == 'full' else 'authored.blend'
        (cwd / name).write_bytes(b'new scene')
        return USAGE.copy()

    def minimum(self, **options):
        config = dict(self.config, timeout_seconds=120, **options)
        with (
            patch.object(minimum_mode, 'load_inputs', return_value=self.data),
            patch.object(
                minimum_mode, 'prepare_starter_scene', return_value=('starter.blend', 'camera.json')
            ),
        ):
            return minimum_mode.run(config, self.out, self.root)

    @patch.object(minimum_mode, 'verify_scene', return_value={'meshes': 2})
    def test_rounds_share_budget_and_preserve_verified_input(self, verify):
        result = self.minimum(rounds=2, token_budget=120)
        self.assertEqual(result, self.minimum(rounds=2, token_budget=120))
        first, second = self.job.call_args_list
        self.assertEqual([first.args[0]['token_budget'], second.args[0]['token_budget']], [120, 70])
        self.assertEqual(first.kwargs['writable'], 'full')
        self.assertIn('AHA3D_DEADLINE_UNIX', first.kwargs['env'])
        self.assertGreater(first.kwargs['timeout'], 0)
        self.assertIn('Match the rug.', first.args[1])
        previous = result['rounds'][0]
        self.assertIn(previous['scene'], second.args[1])
        self.assertIn(previous['report'], second.args[1])
        self.assertEqual(Path(previous['scene']).stat().st_mode & 0o222, 0)
        self.assertEqual(result['usage']['total_tokens'], 100)
        self.assertEqual(verify.call_count, 2)

    @patch.object(minimum_mode, 'verify_scene', return_value={})
    def test_no_second_job_when_budget_exhausted_even_on_restart(self, verify):
        for _ in range(2):
            with self.assertRaises(BudgetStop):
                self.minimum(rounds=2, token_budget=50)
        self.assertEqual(self.job.call_count, 1)
        self.assertEqual(verify.call_count, 1)

    @patch.object(minimum_mode, 'verify_scene', return_value={})
    def test_unknown_token_usage_does_not_grant_a_second_round(self, verify):
        def unmetered(*args, **kwargs):
            usage = self.save_scene(*args, **kwargs)
            usage.update(total_tokens=None, accounting_available=False, accounting_status='unknown')
            return usage

        self.job.side_effect = unmetered
        with self.assertRaises(BudgetStop):
            self.minimum(rounds=2, token_budget=100)
        self.job.assert_called_once()

    @patch.object(minimum_mode, 'verify_scene', side_effect=[{}, ValueError('invalid camera'), {}])
    def test_failed_verification_only_repeats_unverified_round(self, verify):
        with self.assertRaisesRegex(ValueError, 'invalid camera'):
            self.minimum(rounds=2)
        self.assertFalse((self.out / 'round1/result.json').exists())
        self.minimum(rounds=2)
        self.assertEqual(
            [call.kwargs['cwd'].name for call in self.job.call_args_list], ['work_round0', 'work', 'work']
        )
        self.assertEqual(verify.call_count, 3)
        self.assertTrue(next(self.out.glob('round1.failed-*/work/scene.blend')).exists())

    def appearance(self):
        config = dict(self.config, source_scene=str(self.source), joint_fit='off', review_views=1)
        return direct_appearance.run(config, self.out, self.data)

    @patch.object(direct_appearance, 'review_and_fit')
    def test_appearance_reuses_job_and_retries_only_blender_review(self, review):
        scene = self.out / 'author/authored.blend'
        review.side_effect = [TimeoutError(), {'scene': str(scene)}]
        with patch.object(direct_appearance.runtime, 'gpu_slot', return_value=nullcontext(2)):
            with self.assertRaises(TimeoutError):
                self.appearance()
        self.assertFalse((self.out / 'materials_result.json').exists())
        result = self.appearance()
        self.assertEqual(result, self.appearance())
        self.job.assert_called_once()
        call = self.job.call_args
        self.assertIn('Match the rug.', call.args[1])
        self.assertEqual(call.kwargs['writable'], 'workspace')
        self.assertEqual(call.kwargs['env']['CUDA_VISIBLE_DEVICES'], '2')
        context = read(call.kwargs['cwd'] / 'context.json')
        self.assertEqual(context['runtime']['gpus'], [2])
        self.assertIsNone(context['gpu_lock'])
        self.assertEqual(result['usage'], USAGE)
        self.assertEqual(review.call_count, 2)
        self.assertEqual(self.source.read_bytes(), b'original')

    def test_interrupted_appearance_cannot_reuse_a_stale_scene(self):
        work = self.out / 'author'
        work.mkdir(parents=True)
        (work / 'authored.blend').write_bytes(b'incomplete')
        self.job.side_effect = None
        self.job.return_value = USAGE  # Agent claimed success but produced nothing.
        with self.assertRaises(FileNotFoundError):
            self.appearance()
        self.assertFalse((self.out / 'author.json').exists())
        saved = next(self.out.glob('author.failed-*/author/authored.blend'))
        self.assertEqual(saved.read_bytes(), b'incomplete')

    def test_appearance_preserves_source_inside_conflicting_workspace(self):
        self.source = self.out / 'author/authored.blend'
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b'input scene')
        with self.assertRaisesRegex(ValueError, 'separate'):
            self.appearance()
        self.assertEqual(self.source.read_bytes(), b'input scene')
        self.job.assert_not_called()

    def test_budgeted_jobs_keep_interrupted_traces_and_stop(self):
        self.config['token_budget'] = 500
        for label, start, name in [
            ('minimum', self.minimum, 'round0/trace.jsonl'),
            ('appearance', self.appearance, 'author.jsonl'),
        ]:
            with self.subTest(stage=label):
                self.out = self.root / label
                trace = self.out / name
                trace.parent.mkdir(parents=True)
                trace.write_text('unknown')
                with self.assertRaisesRegex(BudgetStop, 'unknown'):
                    start()
                self.assertEqual(trace.read_text(), 'unknown')
                self.job.assert_not_called()
