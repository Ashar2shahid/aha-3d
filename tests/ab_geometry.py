"""Run python tests/ab_geometry.py --blender /path/to/blender from the repo root.

The baseline stubs Codex turns and usage. The candidate uses a scripted ACP
subprocess. Both controllers pause after creating one Blender revision, then
resume through CPU Workbench review, completion and direct appearance.
Requires Xvfb with -displayfd support and software OpenGL.
"""

import json
import sys
from pathlib import Path

from ab_blender import compare, setup_jobs
from fixtures import geometry_agent


def run_case(root, folder, blender, arm):
    sys.path.insert(0, str(root / 'src'))
    from aha3d.engine.decision import Thread
    from aha3d.video_input import fixed_pipeline

    assert Path(fixed_pipeline.__file__).is_relative_to(root)
    out, runtime, agent = setup_jobs(folder, blender, arm)
    log = out / 'calls.jsonl'
    geometry = dict(shell_stage=dict(enabled=False), reasoning_effort='high', coverage_mode='agent')
    if arm != 'acp':

        def turn(self, call, record, text, images):
            self.state['thread'] = self.directory.parent.name
            record['attempts'].append(dict(completed=True))
            return geometry_agent.decision(record['name'], text, [Path(p).read_bytes() for p in images], log)

        Thread._turn = turn
        Thread.usage = lambda self: {}
        geometry['model'] = 'fixture'
        if arm == 'native':
            geometry['harness'] = 'native'
    else:
        for role in ('inventory', 'modeling'):
            runtime['harnesses'][role] = [sys.executable, geometry_agent.__file__, str(log), role]
        geometry.update(harness='modeling', model=None)
        geometry['shell_stage']['harness'] = 'inventory'

    config = dict(
        runtime=runtime,
        frames=str(folder / 'frames.json'),
        cameras=str(folder / 'cameras.json'),
        geometry=geometry,
        appearance=dict(agent, joint_fit='off', review_views=3),
    )
    result = fixed_pipeline.run(config, out, root, stage='geometry')['geometry']
    assert result['status'] == 'partial_G' and result['handoff']['integrity'] == 'valid'
    assert not result['accepted'] and not result['review_complete']
    assert result['mutation_attempts'] == 1 and result['objects'] == [geometry_agent.OBJECT]
    saved_scene = Path(result['scene']).read_bytes()
    inventory = json.loads((out / 'geometry/source_inventory/inventory.json').read_text())
    assert inventory['status'] == 'recorded' and list(inventory['objects']) == ['box']
    summary = json.loads(Path(result['camera']).with_name('scene_summary.json').read_text())
    assert summary['root_ids'] == ['box'] and not any(summary['camera_deviation'].values())

    completed = fixed_pipeline.run(config, out, root, stage='all')
    resumed = completed['geometry']
    assert resumed['status'] == 'completed_G', resumed.get('stop_reason')
    assert resumed['review_complete'] and resumed['review_slots'] == [0, 1, 2]
    assert resumed['refinement_rounds'] == 1 and not resumed['accepted']
    assert resumed['candidate'] == result['candidate'] and resumed['scene'] == result['scene']
    assert resumed['mutation_attempts'] == 1 and resumed['handoff']['integrity'] == 'valid'

    appearance = completed['appearance']
    assert json.loads((out / 'appearance/review.json').read_text())['source'] == resumed['scene']
    assert appearance['scene'] != resumed['scene'] and Path(appearance['scene']).is_file()
    checks = appearance['review']['checks']
    assert checks['camera_keys'] == 3 and checks['non_light_objects'] == 3
    cached = fixed_pipeline.run(config, out, root, stage='all')
    assert cached['geometry']['candidate'] == resumed['candidate'] and cached['appearance'] == appearance
    assert Path(result['scene']).read_bytes() == saved_scene
    assert (out / 'calls').read_text().splitlines() == ['appearance']
    if arm == 'acp':
        decisions = json.loads((out / 'geometry/decisions/thread.json').read_text())['calls']
        # The fixture cannot restore sessions. A fresh one needs the selected revision and saved state.
        assert decisions[0]['session_id'] == decisions[2]['session_id'] != decisions[3]['session_id']
        prompt = (Path(decisions[3]['directory']) / 'prompt_01.md').read_text()
        assert result['candidate'] in prompt and 'agent_state.json' in prompt
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row[0] for row in calls] == [
        'inventory',
        'invalid_operation',
        'read_source_view',
        'create_scene',
        'stop_partial',
        'begin_refinement',
        'render_views',
        'update_coverage',
        'end_refinement',
        'finish',
    ]
    assert [len(row[1]) for row in calls] == [3, 3, 0, 1, 0, 0, 0, 3, 0, 0]
    return dict(
        calls=calls,
        objects=result['objects'],
        status=resumed['status'],
        checks=checks,
        slots=inventory['supplied_slots'],
        bounds=summary['views'][0]['bounds'],
        quality=resumed['quality_status'],
        revisions=resumed['mutation_attempts'],
    )


if __name__ == '__main__':
    compare(run_case, __doc__)
