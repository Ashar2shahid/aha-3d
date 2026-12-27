"""Check upstream prep routing with synthetic photographs, a stub Pi3X and scripted agents."""

import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from aha3d import cli
from aha3d import oss_config as cfg
from aha3d.engine import harness
from aha3d.engine.decision import PermissionDenied
from aha3d.io import read, write
from aha3d.video_input import partition, prep

ROOT = Path(__file__).resolve().parents[1]


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.frames = self.root / 'frames'
        self.frames.mkdir()
        for index in range(4):
            Image.new('RGB', (24, 30), 'linen').save(self.frames / f'{index}.jpg')
        self.out = self.root / 'output'
        self.profile = self.root / 'runtime.json'
        write(
            self.profile,
            dict(
                schema_version=1,
                python=sys.executable,
                blender=sys.executable,
                pi3x=dict(python=sys.executable, repo=str(ROOT), checkpoint='fixture'),
                harnesses={'fixture': [sys.executable, 'fixture.py']},
                service_tier='fast',
            ),
        )
        self.runtime = cfg.load_runtime(self.profile, ROOT)
        self.enterContext(patch.object(prep.rt_helpers, 'visible_gpus', return_value=[0]))

    def test_preview_selects_agents_for_the_house_and_each_room(self):
        args = [
            '--root',
            str(ROOT),
            'prep',
            '--source',
            str(self.frames),
            '--multi-room',
            '--out',
            str(self.out),
            '--runtime',
            str(self.profile),
            '--dry-run',
        ]
        for flags, name, program in [
            ([], 'codex', 'codex-acp'),
            (['--native'], 'native', 'codex'),
            (['--harness', 'opencode'], 'opencode', 'opencode'),
        ]:
            output = StringIO()
            with redirect_stdout(output), patch.object(harness, 'run_job') as job:
                self.assertEqual(cli.main(args + flags), 0)
                job.assert_not_called()
            plan = json.loads(output.getvalue())
            self.assertEqual(plan['master_agent']['command'][0], program)
            room = plan['per_room_prep_template']
            self.assertEqual(room['run_config']['harness'], name)
            self.assertEqual(room['on_anomaly_repair']['harness'], name)
            self.assertEqual(plan['master_agent']['model'], None if name == 'opencode' else 'gpt-6.3-astra')
            self.assertFalse(self.out.exists())

    @staticmethod
    def pi3x(command, **kwargs):
        folder = Path(command[command.index('--output') + 1])
        write(folder / 'inputs.json', {})
        write(folder / 'cameras.json', {})
        write(folder / 'diagnostics.json', {'needs_review': True})
        (folder / 'reference_samples.npz').write_bytes(b'original')

    def test_partition_and_anomaly_repair_use_the_selected_agent_and_keep_results(self):
        jobs = []

        def run_agent(config, prompt, *, cwd, **kwargs):
            self.assertEqual(config['harness'], 'fixture')
            self.assertIsNone(config['model'])
            jobs.append(cwd.name)
            if cwd.name == 'master':
                frames = read(cwd / 'frames_index.json')['frames']
                write(
                    cwd.parent / 'house_manifest.json',
                    dict(
                        schema_version=1,
                        total_frames=4,
                        frames=frames,
                        room_frames={'left': [0, 1], 'right': [2, 3]},
                    ),
                )

        with (
            patch.object(prep.subprocess, 'run', self.pi3x),
            patch.object(harness, 'run_job', run_agent),
            redirect_stdout(StringIO()),
        ):
            for _ in range(2):
                partition.partition_and_prepare_house(
                    source=self.frames, out=self.out, root=ROOT, runtime_cfg=self.runtime, harness='fixture'
                )
        self.assertEqual(jobs, ['master', 'pi3x_repair', 'pi3x_repair'])
        for name in ('left', 'right'):
            self.assertEqual(read(self.out / 'rooms' / name / 'run.json')['harness'], 'fixture')

    def test_denied_repair_restores_the_input_and_stops(self):
        def decline(*args, **kwargs):
            (self.out / 'reference_samples.npz').write_bytes(b'partial')
            raise PermissionDenied('Denied')

        with (
            patch.object(prep.subprocess, 'run', self.pi3x),
            patch.object(harness, 'run_job', decline),
            self.assertRaises(PermissionDenied),
            redirect_stderr(StringIO()),
        ):
            prep.prepare_room(
                source=self.frames, out=self.out, root=ROOT, runtime_cfg=self.runtime, harness='fixture'
            )
        self.assertEqual((self.out / 'reference_samples.npz').read_bytes(), b'original')
