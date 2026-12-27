"""Run from the repository root on Linux with the pipeline dependencies.

    python tests/ab_blender.py --blender /path/to/blender

Compares upstream with the native and ACP paths in the working tree. All inputs, scripted
agent processes and CPU Blender outputs are local to a temporary directory.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


def make_views(folder):
    frames, cameras = [], []
    for slot in range(3):
        path = folder / f'view{slot}.png'
        Image.new('RGB', (64, 64), (155, 140, 110)).save(path)
        frames.append(dict(slot=slot, source_frame=slot, timeline_frame=slot + 1, path=str(path)))
        pose = [[1, 0, 0, 0.125 * (slot - 1)], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        cameras.append(
            dict(source_frame=slot, c2w=pose, intrinsics_source=[[64, 0, 32], [0, 64, 32], [0, 0, 1]])
        )
    manifest = dict(source_kind='posed_rgb_sequence', size_wh=[64, 64], frames=frames)
    (folder / 'frames.json').write_text(json.dumps(manifest))
    (folder / 'cameras.json').write_text(json.dumps(dict(calibration_mode='per_frame', frames=cameras)))


def setup_jobs(folder, blender, arm):
    work = folder / arm
    native = arm != 'acp'
    work.mkdir()
    if xvfb := shutil.which('Xvfb'):
        (work / 'Xvfb').symlink_to(xvfb)
    calls = work / 'calls'
    os.environ.update(
        HOME=str(work),
        AB_CALLS=str(calls),
        CUDA_VISIBLE_DEVICES='',
        INDOOR_THREADS='2',
        PATH=f'{work}:/usr/bin:/bin',
        CODEX_HOME=str(work / '.codex'),
    )
    fixture = Path(__file__).resolve().parent / 'fixtures/blender_agent.py'
    runtime = dict(blender=blender, python=sys.executable, device='cpu', threads=2)
    agent = dict(reasoning_effort='high', model='fixture' if native else None)
    if native:
        if arm == 'native':
            agent['harness'] = 'native'
        executable = work / 'codex'
        executable.write_text(fixture.read_text())
        executable.chmod(0o755)
        assert shutil.which('codex') == str(executable)
    else:
        runtime['harnesses'] = {'fixture': [sys.executable, str(fixture)]}
        agent['harness'] = 'fixture'

    return work, runtime, agent


def run_case(root, folder, blender, arm):
    sys.path.insert(0, str(root / 'src'))
    work, runtime, agent = setup_jobs(folder, blender, arm)
    calls = work / 'calls'
    from aha3d.video_input import fixed_pipeline

    assert Path(fixed_pipeline.__file__).is_relative_to(root)
    shared = dict(runtime=runtime, frames=str(folder / 'frames.json'), cameras=str(folder / 'cameras.json'))

    def run(stage, options, *, source=None, reject=False):
        out = work / (stage + ('-invalid' if reject else '-valid'))
        config = dict(shared, **{stage: dict(agent, **options)})
        if source:
            config['source_scene'] = source
        if reject:
            config[stage]['task_instructions'] = 'Reject this fixture'
        return fixed_pipeline.run(config, out, root, stage=stage)[stage]

    minimum = dict(rounds=2)
    built = run('minimum', minimum)
    assert [row['verification']['lights'] for row in built['rounds']] == [0, 1]
    assert built['verification']['meshes'] == 1 and built['verification']['camera_keys'] == 3

    source = Path(built['scene'])
    original = source.read_bytes()
    appearance = dict(joint_fit='selective', review_views=3)
    finished = run('appearance', appearance, source=built['scene'])
    review = finished['review']
    assert review['checks']['non_light_objects'] == 2 and review['checks']['camera_keys'] == 3
    assert review['after_mae'][0] <= review['before_mae'][0]
    reports = [Path(row['report']) for row in built['rounds']]
    reports.append(work / 'appearance-valid/appearance/report.md')
    assert all(path.read_text().strip() == 'Synthetic scene saved.' for path in reports)
    for result, count in [(built, 2), (finished, 1)]:
        assert result['usage']['input_tokens'] == 10 * count
        assert result['usage']['cached_input_tokens'] == 2 * count
        assert result['usage']['output_tokens'] == 3 * count
        assert Path(result['scene']).is_file()

    assert run('minimum', minimum) == built
    assert run('appearance', appearance, source=built['scene']) == finished
    assert calls.read_text().splitlines() == ['build', 'refine', 'appearance']

    try:
        run('appearance', appearance, source=built['scene'], reject=True)
    except subprocess.CalledProcessError:
        log = work / 'appearance-invalid/appearance/review.log'
        assert 'changed geometry or calibration' in log.read_text()
    else:
        raise AssertionError('Accepted changed geometry')
    try:
        run('minimum', dict(rounds=1), reject=True)
    except RuntimeError as error:
        assert 'resolution or timeline changed' in str(error)
    else:
        raise AssertionError('Accepted changed source resolution')

    assert source.read_bytes() == original
    assert calls.read_text().splitlines() == ['build', 'refine', 'appearance', 'bad_geometry', 'bad_camera']
    return dict(
        rounds=[row['verification'] for row in built['rounds']],
        appearance=review['checks'],
        selected=review['selected'],
        before_mae=round(review['before_mae'][0], 5),
        after_mae=round(review['after_mae'][0], 5),
        calls=calls.read_text().splitlines(),
    )


def baseline_sources(folder, ref='e7bb0d4'):
    original = folder / 'source'
    original.mkdir()
    archive = subprocess.check_output(['git', 'archive', ref, 'src', 'tools/reconstruction_scripts'])
    subprocess.run(['tar', '-x', '-C', original], input=archive, check=True)
    return original


def compare(case, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--blender', required=True, type=Path)
    parser.add_argument('--baseline', default='e7bb0d4')
    args = parser.parse_args()
    with TemporaryDirectory(prefix='aha-blender-ab-') as tmp, ProcessPoolExecutor(3) as pool:
        folder = Path(tmp)
        make_views(folder)
        roots = dict(upstream=baseline_sources(folder, args.baseline), native=Path.cwd(), acp=Path.cwd())
        jobs = [
            pool.submit(case, root, folder, str(args.blender.resolve()), arm) for arm, root in roots.items()
        ]
        before, native, acp = (job.result() for job in jobs)
        assert before == native == acp, (before, native, acp)
        print(json.dumps(acp, indent=2))


if __name__ == '__main__':
    compare(run_case, __doc__)
