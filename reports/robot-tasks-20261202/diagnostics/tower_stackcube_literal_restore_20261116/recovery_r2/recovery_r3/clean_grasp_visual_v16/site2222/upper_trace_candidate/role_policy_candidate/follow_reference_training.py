"""Follow this single learner on the existing relay; keep the native receipts for replay."""
import json
from pathlib import Path
import sys
import time

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from zz_run import run

def remote(name, output=None):
    response = run('zz', here / (name + '.py'))
    path = here / ((output or name) + '.result.json')
    draft = path.with_suffix('.pending')
    draft.write_text(json.dumps(response, indent=2, ensure_ascii=False), 'utf8')
    draft.replace(path)
    if response['rc']:
        raise RuntimeError(response.get('stderr', '')[-1500:])
    return response['data']

seen = None
previous_iteration = None
while True:
    event = remote('watch_reference_training')
    evaluation = event.get('last_eval') or {}
    step = evaluation.get('step')
    milestone = bool(event.get('steps'))
    state = (event['status'], bool(event.get('initial')), bool(event.get('home')), milestone, step)
    if step and previous_iteration != step:
        same = event['same_episode']
        counts = evaluation['placement']
        if counts['ab_released_stable10'] or counts['both_released_good10'] or evaluation['tower'] or same['grasp3_flags'] or same['stable_lift4cm10_flags']:
            receipt = remote('preserve_reference_weights', 'checkpoint_' + str(step))
            print(json.dumps(receipt), flush=True)
        previous_iteration = step
    if state != seen:
        print(json.dumps(dict(status=event['status'], gpu=event['gpu'], step=event['steps'], adam=event['adam'],
                              home=bool(event['home']), initial=bool(event['initial']), evaluation=evaluation,
                              same_episode=event['same_episode'], exposure=event['stage_counts'])), flush=True)
        seen = state
    if event['status'] in {'failed', 'cancelled', 'completed', 'stopped'}:
        break
    time.sleep(46)
