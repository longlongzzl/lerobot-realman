"""Summarize the completed Stack continuation from saved records only."""
from pathlib import Path
import json
import re
from statistics import median

work = Path('/data-training/zz/claude_robot_rl/out/stack_pick_grasp95_cp211_resume_zz_20261201_r1')
art = work/'artifacts'
final = json.loads((art/'FINAL_EVALUATION.json').read_text())
terminal = json.loads((art/'TRAINING_COMPLETE.json').read_text())
worker = json.loads((work.parent/'dispatcher_ops16'/(work.name+'.result.json')).read_text())
health = [json.loads(line) for line in (work/'health.jsonl').read_text().splitlines() if line]
assert terminal['optimizer_updates']-26906 == sum(r['actual'] for r in health)
assert [r['iteration'] for r in health] == list(range(212,564))
assert final['checkpoint'] == json.loads((art/'resume.pt.json').read_text())
assert terminal['model_steps']==final['retained_model_steps']
keys=('episodes','reached_capture_22mm','asked_to_close_at_capture','bilateral_hold_5','bilateral_grasp_end',
      'held_at_least_1cm','held_at_least_2cm','held_at_least_3cm','bilateral_lift_hold_10',
      'opened','fully_open','reopened_and_held_5')
measure = {}
for mode, totals in final['totals'].items():
    cases=[r for r in final['per_seed'] if r['mode']==mode]
    distances=[x for r in cases for x in r['details']['minimum_pad_distance_m']]
    measure[mode]=dict(counts={k:totals[k] for k in keys},seeds=[r['seed'] for r in cases],
                        median_minimum_pad_distance_mm=1000*median(distances))
    assert totals['reached_capture_22mm'] == sum(x<=.022 for x in distances)
n_finished=0
early=[]
for line in (art/'train.log').read_text().splitlines():
    if line.startswith('STACK_ITER '):
        h=json.loads(line.removeprefix('STACK_ITER '))
        n_finished+=1
        if h['early_stopped']:
            early.append(h['iteration'])
assert n_finished==len(health)
print(json.dumps(dict(checkpoint=final['checkpoint'],result=worker,training=terminal,rounds=len(health),
                      early_stopped_rounds=len(early),early_stopped_round_indices=early,
                      actual_updates=sum(r['actual'] for r in health),planned_updates=sum(r['planned'] for r in health),
                      evaluation=measure)))

