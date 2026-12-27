"""One script of decisions shared by the native baseline stub and ACP process."""

import json
import re
import sys
from pathlib import Path

OBJECT = dict(id='box', name='Box', semantic_class='box')
SCRIPT = """def build(ctx):
    item = root('box', 'box')
    attach(box('Body', (0, 0, 2), (1, 1, 1), make_material('paint', {})), item)
"""


def decision(name, prompt, images, log):
    if name.endswith('_source_inventory'):
        row = dict(OBJECT, region='center', source_slots=[0, 2], observation='Central box', status='observed')
        payload = json.dumps(dict(objects=[row], uncertainties=[]))
        operation = 'inventory'
        answer = dict(decision_kind=name, payload_json=payload)
    else:
        state = json.loads((Path(log).parent / 'geometry/agent_state.json').read_text())
        candidate = state.get('active_candidate')
        renders = [path for path in state['delivered_receipts'] if '_render_views/' in path]
        disposition = dict(id='box', status='deferred', issue='Unknown support', reason='No fixture floor')
        operation, args = [
            ('read_source_view', dict(frames=[1])),
            ('create_scene', dict(script=SCRIPT, objects=[OBJECT])),
            ('stop_partial', dict(reason='Fixture stops after candidate verification')),
            ('begin_refinement', dict(candidate=candidate, reason='Review the synthetic box')),
            ('render_views', dict(candidate=candidate, slots=[0, 1, 2], samples=1)),
            ('update_coverage', dict(candidate=candidate, dispositions=[disposition], close=True)),
            ('end_refinement', dict(candidate=candidate, reason='Recorded unsupported object')),
            ('finish', dict(candidate=candidate, render_receipts=renders, limitations=['No fixture floor'])),
            ('stop_partial', dict(reason=str(state['observation']))),
        ][int(name.rsplit('_', 1)[1])]
        if operation == 'read_source_view' and 'The program rejected' not in prompt:
            operation = 'invalid_operation'  # Exercise the one-correction path.
        answer = dict(operation=operation, arguments_json=json.dumps(args), observations=[], findings=[])
    with Path(log).open('a') as stream:
        print(json.dumps([operation, [len(image) for image in images]]), file=stream)
    return json.dumps(answer)


if __name__ == '__main__':
    from blender_agent import acp

    def respond(prompt, images):
        name = re.search(r'Decision: (\w+)', prompt)[1]
        assert sys.argv[2] == ('inventory' if name.endswith('_source_inventory') else 'modeling')
        return decision(name, prompt, images, sys.argv[1])

    acp(respond)
