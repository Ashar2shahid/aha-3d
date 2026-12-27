#!/usr/bin/env python3
"""Same deterministic Blender edits over v1.1's CLI and the ACP wire protocol."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPORT = 'Synthetic scene saved.'


def edit(stage, target):
    import bpy

    if stage == 'build':
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 2))
        cube = bpy.context.object
        cube['instance_id'] = 'box'
        material = bpy.data.materials.new('paint')
        material.use_nodes = True
        cube.data.materials.append(material)
    elif stage == 'refine':
        bpy.ops.object.light_add(type='POINT', location=(0, 0, 0))
        bpy.context.object.data.energy = 40
    elif stage == 'appearance':
        shader = bpy.data.materials['paint'].node_tree.nodes['Principled BSDF']
        shader.inputs['Base Color'].default_value = (0.4, 0.3, 0.2, 1.0)
    elif stage == 'bad_camera':
        bpy.context.scene.render.resolution_x += 1
    elif stage == 'bad_geometry':
        bpy.data.objects['Cube'].location.x += 1
    bpy.ops.wm.save_as_mainfile(filepath=target)


def respond(prompt, images):
    if 'Finish the appearance' in prompt:
        stage = 'appearance'
        context = Path('context.json')
        source = re.search(r'Open (.+?) in background Blender', prompt)[1]
        target = 'authored.blend'
    else:
        context = Path('../context.json')
        stage = 'build' if 'Round 0.' in prompt else 'refine'
        source = re.search(r'(?:starting from |inputs include )(.+?\.blend)', prompt)[1]
        target = 'scene.blend'
    if 'Reject this fixture' in prompt:
        stage = 'bad_geometry' if stage == 'appearance' else 'bad_camera'

    blender = json.loads(context.read_text())['runtime']['blender']
    with Path(os.environ['AB_CALLS']).open('a') as calls:
        print(stage, file=calls)
    command = [
        blender,
        '-b',
        source,
        '-t',
        '2',
        '--python-exit-code',
        '1',
        '-P',
        __file__,
        '--',
        stage,
        str(Path(target).resolve()),
    ]
    with Path('fixture.log').open('w') as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    return REPORT


def acp(reply):
    from base64 import b64decode

    session = f'fixture-{os.getpid()}'
    for line in sys.stdin:
        request = json.loads(line)
        if 'id' not in request:
            continue
        params = request.get('params', {})
        match request['method']:
            case 'initialize':
                result = dict(protocolVersion=1, agentCapabilities={'promptCapabilities': {'image': True}})
            case 'session/new':
                assert Path(params['cwd']) == Path.cwd()
                result = dict(sessionId=session)
            case 'session/prompt':
                prompt = ''.join(p['text'] for p in params['prompt'] if p['type'] == 'text')
                images = [
                    b64decode(p['data'], validate=True) for p in params['prompt'] if p['type'] == 'image'
                ]
                answer = reply(prompt, images)
                update = dict(sessionUpdate='agent_message_chunk', content=dict(type='text', text=answer))
                print(
                    json.dumps(
                        dict(
                            jsonrpc='2.0',
                            method='session/update',
                            params=dict(sessionId=session, update=update),
                        )
                    ),
                    flush=True,
                )
                usage = dict(totalTokens=13, inputTokens=10, outputTokens=3, cachedReadTokens=2)
                result = dict(stopReason='end_turn', usage=usage)
            case 'session/close':
                result = {}
            case _:
                raise ValueError(request['method'])
        print(json.dumps(dict(jsonrpc='2.0', id=request['id'], result=result)), flush=True)


if __name__ == '__main__':
    if '--' in sys.argv:
        edit(*sys.argv[-2:])
    elif sys.argv[1:2] == ['exec']:
        respond(sys.stdin.read(), [])
        Path(sys.argv[sys.argv.index('--output-last-message') + 1]).write_text(REPORT)
        usage = dict(input_tokens=10, cached_input_tokens=2, output_tokens=3)
        print(json.dumps(dict(type='turn.completed', usage=usage)))
    else:
        acp(respond)
