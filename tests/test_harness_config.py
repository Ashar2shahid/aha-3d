"""Verify ACP role resolution without launching an agent or Blender."""

import json
import sys
import unittest
from concurrent.futures import CancelledError
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from aha3d import cli
from aha3d import oss_config as cfg

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = dict(schema_version=1, python=sys.executable, blender=sys.executable)
SCENE = dict(schema_version=1, name='test', out='out', input=dict(frames='frames', cameras='cameras'))


class HarnessConfigTests(unittest.TestCase):
    def compile(self, *, runtime=RUNTIME, **settings):
        run, errors, _ = cfg.validate_run_config(dict(SCENE, **settings), ROOT)
        self.assertEqual(errors, [])
        machine, errors, _ = cfg.validate_runtime(runtime, ROOT)
        self.assertEqual(errors, [])
        return cfg.compile_pipeline_config(run, machine, ROOT)

    def test_codex_defaults_and_minimum_model_override(self):
        plan = self.compile()
        geometry = plan['geometry']
        self.assertEqual(geometry['harness'], 'codex')
        self.assertEqual(geometry['model'], 'gpt-6.3-astra')
        self.assertEqual(geometry['shell_stage']['model'], 'gpt-6.3-astra')
        self.assertEqual(plan['appearance']['model'], 'gpt-6.3-astra')
        self.assertEqual(plan['runtime']['harnesses']['codex'], ['codex-acp'])
        minimum = self.compile(minimum=dict(enabled=True, model='custom'))
        self.assertEqual(minimum['minimum']['model'], 'custom')

    def test_native_and_acp_use_distinct_transports_and_budgets(self):
        from aha3d.engine.decision import Thread
        from aha3d.engine.harness import command

        profile = dict(RUNTIME, service_tier='fast')
        for name, transport in [('native', 'app-server'), ('codex', 'acp')]:
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                plan = self.compile(runtime=profile, harness=name)
                config = dict(plan['geometry'], runtime=plan['runtime'])
                thread = Thread(tmp, config=config, model=config['model'])
                self.assertEqual(thread.state['transport'], transport)
                cmd = command(config, Path(tmp) / 'report.md')
                if name == 'native':
                    self.assertIn('service_tier="fast"', cmd)
                    self.assertIn('service_tier="fast"', thread.config())
                    self.assertEqual(cmd[:2], ['codex', 'exec'])
                else:
                    self.assertEqual(cmd, ['codex-acp'])
                thread.close()
        policy = dict(ledger='ledger.json', limit_usd=10)
        plan = self.compile(harness='native', geometry=dict(model_budget=policy))
        self.assertEqual(plan['geometry']['model_budget'], policy)
        mixed = dict(workers=dict(harness='omp'), model_budget=policy)
        _, errors, _ = cfg.validate_run_config(dict(SCENE, harness='native', geometry=mixed), ROOT)
        self.assertIn('model_budget', str(errors))
        for key in ('minimum', 'geometry', 'appearance'):
            _, errors, _ = cfg.validate_run_config(
                dict(SCENE, harness='native', **{key: dict(token_budget=10)}), ROOT
            )
            self.assertIn('token_budget', str(errors))

    def test_model_override_applies_to_shell_on_matching_harness(self):
        scene = dict(SCENE, geometry=dict(shell_stage=dict(enabled=True, model='old')))
        for name in ('codex', 'native'):
            run, errors, _ = cfg.validate_run_config(scene, ROOT, harness_override=name)
            self.assertFalse(errors)
            runtime, _, _ = cfg.validate_runtime(RUNTIME, ROOT)
            plan = cfg.compile_pipeline_config(run, runtime, ROOT, model_override='changed')
            self.assertEqual(plan['geometry']['shell_stage']['model'], 'changed')
            self.assertEqual(run['geometry']['shell_stage']['model'], 'old')

    def test_match_harness_before_inheriting_model(self):
        plan = self.compile(
            harness='omp',
            geometry=dict(
                model='custom',
                workers=dict(harness='opencode'),
                merge=dict(reasoning_effort='low'),
                token_budget=15000,
                geometry_deadline_unix=300,
                shell_stage=dict(enabled=True, harness='claude'),
            ),
            appearance=dict(harness='codex', token_budget=2000),
        )
        geometry = plan['geometry']
        self.assertEqual(geometry['harness'], 'omp')
        self.assertEqual(geometry['shell_stage']['harness'], 'claude')
        self.assertIsNone(geometry['shell_stage']['model'])
        self.assertIsNone(geometry['workers']['model'])
        self.assertEqual(geometry['merge'], dict(harness='omp', model='custom', reasoning_effort='low'))
        self.assertEqual(geometry['token_budget'], 15000)
        self.assertEqual(geometry['geometry_deadline_unix'], 300)
        self.assertEqual(plan['appearance']['token_budget'], 2000)
        self.assertEqual(plan['appearance']['model'], 'gpt-6.3-astra')

    def test_effort_follows_the_worker_unless_small_object_override_is_explicit(self):
        worker = dict(harness='omp', reasoning_effort='max')
        geometry = self.compile(geometry=dict(workers=worker))['geometry']
        self.assertEqual(geometry['small_object_reasoning_effort'], 'max')
        override = self.compile(geometry=dict(workers=worker, small_object_reasoning_effort='auto'))
        self.assertEqual(override['geometry']['small_object_reasoning_effort'], 'auto')

    def test_override_preserves_role_harnesses(self):
        geometry = dict(geometry_agent_mode='shared', workers=dict(harness='claude'))
        run, errors, _ = cfg.validate_run_config(dict(SCENE, geometry=geometry), ROOT, harness_override='omp')
        self.assertEqual(errors, [])
        machine, _, _ = cfg.validate_runtime(RUNTIME, ROOT)
        plan = cfg.compile_pipeline_config(run, machine, ROOT, stage='geometry', model_override='specific')
        geometry = plan['geometry']
        self.assertEqual(geometry['harness'], 'omp')
        self.assertEqual(geometry['shell_stage']['model'], 'specific')
        self.assertEqual(geometry['workers']['harness'], 'claude')
        self.assertIsNone(geometry['workers']['model'])
        self.assertIsNone(run['geometry']['shell_stage']['model'])

    def test_custom_command_and_unknown_name(self):
        command = [sys.executable, '/path with spaces/agent.py', '--stdio']
        plan = self.compile(
            runtime=dict(RUNTIME, harnesses={'local': command}),
            minimum=dict(enabled=True, harness='local', token_budget=500),
        )
        self.assertEqual(plan['runtime']['harnesses']['local'], command)
        self.assertEqual(plan['minimum']['token_budget'], 500)
        self.assertIsNone(plan['minimum']['model'])
        with self.assertRaisesRegex(ValueError, 'unregistered'):
            self.compile(geometry=dict(workers=dict(harness='unregistered')))

    def test_model_override_follows_inventory_without_leaking_into_another_agent(self):
        scene = dict(SCENE, harness='omp', appearance=dict(harness='claude', model='opus'))
        run, errors, _ = cfg.validate_run_config(scene, ROOT)
        self.assertFalse(errors)
        runtime, _, _ = cfg.validate_runtime(RUNTIME, ROOT)
        plan = cfg.compile_pipeline_config(run, runtime, ROOT, model_override='provider/vision')
        self.assertEqual(plan['geometry']['shell_stage']['model'], 'provider/vision')
        self.assertEqual(plan['appearance']['model'], 'opus')

    def test_bad_settings(self):
        for argv in ('omp acp', [], [''], ['agent', 1]):
            with self.subTest(argv=argv):
                _, errors, _ = cfg.validate_runtime(dict(RUNTIME, harnesses={'local': argv}), ROOT)
                self.assertIn('runtime.harnesses.local', str(errors))
        for stage in ('minimum', 'geometry', 'appearance'):
            for value in (True, -1, 0, 1.5):
                with self.subTest(stage=stage, budget=value):
                    raw = dict(SCENE, **{stage: dict(token_budget=value)})
                    _, errors, _ = cfg.validate_run_config(raw, ROOT)
                    self.assertIn(f'{stage}.token_budget', str(errors))
        for geometry, expected in (
            (dict(model_budget={'limit_usd': 1}), 'token_budget'),
            (dict(merge=dict(unsupported=1)), 'unsupported'),
            (dict(workers='omp'), 'workers'),
            (dict(harness=''), 'geometry.harness'),
        ):
            _, errors, _ = cfg.validate_run_config(dict(SCENE, geometry=geometry), ROOT)
            self.assertIn(expected, str(errors))

    def test_effort_validation_follows_the_selected_agent(self):
        geometry = dict(small_object_reasoning_effort='max', workers=dict(harness='omp'))
        self.assertEqual(
            self.compile(harness='native', geometry=geometry)['geometry']['small_object_reasoning_effort'],
            'max',
        )
        geometry['workers']['harness'] = 'native'
        _, errors, _ = cfg.validate_run_config(dict(SCENE, harness='omp', geometry=geometry), ROOT)
        self.assertIn('small_object_reasoning_effort', str(errors))

    def test_shared_conversation(self):
        geometry = dict(geometry_agent_mode='shared', model='specific')
        plan = self.compile(harness='omp', geometry=geometry)
        self.assertEqual(plan['geometry']['shell_stage']['model'], 'specific')
        for override in (dict(harness='claude'), dict(model='other')):
            raw = dict(geometry, shell_stage=dict(enabled=True, **override))
            _, errors, _ = cfg.validate_run_config(dict(SCENE, geometry=raw), ROOT)
            self.assertIn('shared mode', str(errors))

    def test_cli_modes_and_cancellation(self):
        parser = cli.build_parser()
        for command in (
            ['prep', '--source', 'in', '--out', 'out'],
            ['check-config'],
            ['run', '--config', 'scene'],
        ):
            with self.subTest(command=command):
                self.assertEqual(parser.parse_args([*command, '--native']).harness, 'native')
                self.assertEqual(parser.parse_args([*command, '--harness', 'opencode']).harness, 'opencode')
                with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                    parser.parse_args([*command, '--native', '--harness', 'omp'])
        with patch.object(cli, '_cmd_run', side_effect=CancelledError), redirect_stderr(StringIO()):
            self.assertEqual(cli.main(['run', '--config', 'scene']), 130)

    def test_usage_preserves_native_measured_and_partial_reports(self):
        from aha3d.video_input.coverage_conversation import usage

        native = dict(accounting_available=True, accounting_status='measured', input_tokens=6, calls=1)
        both = usage(native, {'worker': native})
        self.assertEqual(both['accounting_status'], 'measured')
        self.assertEqual(both['input_tokens'], 12)
        self.assertNotIn('total_tokens', both)
        missing = usage(native, {'worker': dict(accounting_available=False, known_calls=1)})
        self.assertFalse(missing['accounting_available'])
        self.assertEqual(missing['known_usage']['calls'], 2)
        acp = dict(accounting_available=True, accounting_status='reported', total_tokens=9, calls=1)
        self.assertEqual(usage(acp, {'worker': acp})['total_tokens'], 18)

    @patch.object(cfg, 'probe_tools', return_value={'gpus': []})
    def test_cli_dry_run_and_diagnostics(self, _):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / 'runtime.json'
            scene = root / 'scene.json'
            cfg.save_json(profile, dict(RUNTIME, harnesses={'local': ['missing-test-acp-executable']}))
            cfg.save_json(
                scene,
                dict(SCENE, runtime=str(profile), harness='local', minimum=dict(enabled=True, rounds=2)),
            )
            for name in ('frames', 'cameras'):
                (root / name).touch()
            output = StringIO()
            with redirect_stdout(output), redirect_stderr(StringIO()):
                self.assertEqual(cli.main(['--root', tmp, 'check-config', '--config', str(scene)]), 0)
            self.assertIn('harness=local', output.getvalue())
            self.assertIn('missing-test-acp-executable', output.getvalue())
            output = StringIO()
            with redirect_stdout(output), redirect_stderr(StringIO()):
                result = cli.main(
                    ['--root', tmp, 'run', '--config', str(scene), '--dry-run', '--harness', 'omp']
                )
            self.assertEqual(result, 0)
            plan = json.loads(output.getvalue())['pipeline_config']
            self.assertEqual(plan['minimum']['harness'], 'omp')
            self.assertIsNone(plan['minimum']['model'])
            self.assertEqual(plan['minimum']['rounds'], 2)
            self.assertFalse((root / 'out').exists())
