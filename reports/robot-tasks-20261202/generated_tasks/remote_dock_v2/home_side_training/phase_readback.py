"""Record one complete 16-lane evaluation before the vector wrapper resets it."""
import json
import os
from pathlib import Path
import torch
from side_readback import update

def note(env,reach,status):
    if env.num_envs!=16 or os.environ.get('DOCK_PHASE_READBACK')!='1':
        return
    # This learner uses synchronous reset and episode evaluation over the complete horizon.
    step=int(env.elapsed_steps[0].item())
    update(env,step,status)
    if step==0 or not hasattr(env,'_eval_min_distance'):
        env._eval_min_distance=reach.detach().clone()
        env._eval_recorded=False
    env._eval_min_distance=torch.minimum(reach.detach(),env._eval_min_distance)
    if step!=300 or env._eval_recorded:
        return
    env._eval_recorded=True
    assert bool((env.elapsed_steps==step).all())
    history=Path('TRAIN_HEALTH.jsonl')
    logs=history.read_text().splitlines() if history.is_file() else []
    train_step=int(json.loads(logs[-1])['steps']) if logs else 0
    phase=status['phase'].detach().cpu()
    event=dict(train_steps=train_step,episodes=16,control_steps=step,grasp=int((phase>=1).sum()),
               held_lift=int((phase>=2).sum()),insert=int((phase>=3).sum()),
               stable_once=int((phase>=4).sum()),stable_end=int(status['success'].sum()),
               median_closest_mm=float(1000*env._eval_min_distance.median()))
    event.update(side_grip=int(env._side_seen.sum()),side_lift=int(env._side_lift_seen.sum()))
    with Path('EVAL_STAGE_EVENTS.jsonl').open('a') as f:
        f.write(json.dumps(event)+'\n')
