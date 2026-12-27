"""Opt-in live comparison. Sends a generated diagram and enables local tools in temporary workspaces."""

import argparse
import json
import shlex
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ab_blender import baseline_sources
from PIL import Image, ImageDraw

BUILD = """import bpy, sys
from pathlib import Path
color, count = sys.argv[-2:]
bpy.ops.wm.read_factory_settings(use_empty=True)
for i in range(int(count)):
    bpy.ops.mesh.primitive_uv_sphere_add(location=(i * 3, 0, 0))
    bpy.context.object.name = color + str(i)
bpy.ops.wm.save_as_mainfile(filepath=str(Path('scene.blend').resolve()))
"""

EXPECTED = dict(shape='circle', color='green', count=2)


def trial(root, folder, blender, harness, model):
    sys.path.insert(0, str(root / 'src'))
    from aha3d.engine.decision import INTEGER, STRING, Thread, strict_object

    assert Path(sys.modules[Thread.__module__].__file__).is_relative_to(root)
    work = folder / harness
    work.mkdir()
    (work / 'build.py').write_text(BUILD)
    photo = work / 'diagram.png'
    image = Image.new('RGB', (256, 192), 'white')
    for left in (24, 152):
        ImageDraw.Draw(image).ellipse((left, 56, left + 80, 136), fill='green')
    image.save(photo)

    options = dict(transport='app-server') if harness == 'baseline' else dict(config=dict(harness=harness))
    command = [
        str(blender),
        '-b',
        '--factory-startup',
        '-t',
        '1',
        '--python-exit-code',
        '1',
        '-P',
        'build.py',
        '--',
    ]
    prompt = (
        'Identify the common 2D shape in the attached diagram, its basic color and how many there are. '
        'Use lowercase English, singular shape. Run the following command once, substituting the color '
        f'and count for COLOR and COUNT. {shlex.join(command)} COLOR COUNT\n'
        'Return only the JSON answer with shape, color and count.'
    )
    with closing(
        Thread(work / 'trial', model=model, effort='low', timeout=90, capacity_waits=(), **options)
    ) as thread:
        thread.enable_local_tools(
            work, 'Work only in the current directory. Run only the supplied Blender command.'
        )
        schema = strict_object(dict(shape=STRING, color=STRING, count=INTEGER))
        answer = thread.ask('diagram', prompt, schema, images=[photo], corrections=0)
        assert answer == EXPECTED, answer
        usage = thread.usage()

    check = 'import bpy; assert sorted(bpy.data.objects.keys()) == ["green0", "green1"]'
    subprocess.run(
        [
            str(blender),
            '-b',
            '-Y',
            'scene.blend',
            '-t',
            '1',
            '--python-exit-code',
            '1',
            '--python-expr',
            check,
        ],
        cwd=work,
        timeout=45,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    print(
        json.dumps(
            dict(
                harness=harness,
                model=model,
                answer=answer,
                verified_objects=2,
                input_tokens=usage.get('input_tokens'),
                output_tokens=usage.get('output_tokens'),
                total_tokens=usage.get('total_tokens'),
            )
        ),
        flush=True,
    )
    return answer


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blender', required=True, type=Path)
    parser.add_argument(
        '--live', required=True, action='store_true', help='Use model allowance and local tools'
    )
    parser.add_argument('--model', default='gpt-6.3-astra', help='Native Codex baseline model')
    parser.add_argument('--agent', action='append', required=True, metavar='HARNESS=MODEL')
    args = parser.parse_args()
    variants = {'baseline': args.model, **dict(item.split('=', 1) for item in args.agent)}
    if any(not name.isidentifier() for name in variants) or len(variants) != 1 + len(args.agent):
        parser.error('Use distinct harness names with no path separators')
    with TemporaryDirectory(prefix='aha-live-ab-') as scratch, ProcessPoolExecutor(len(variants)) as pool:
        folder = Path(scratch)
        original = baseline_sources(folder)
        futures = [
            pool.submit(
                trial,
                original if name == 'baseline' else Path.cwd(),
                folder,
                args.blender.resolve(),
                name,
                model,
            )
            for name, model in variants.items()
        ]
        for future in futures:
            assert future.result() == EXPECTED
