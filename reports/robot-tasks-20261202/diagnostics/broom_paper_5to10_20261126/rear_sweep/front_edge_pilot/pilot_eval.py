"""Frozen, terminal-aware paired assessment at the end of the short PPO trial."""
from pathlib import Path
import hashlib
import json
import random

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / 'TRAINING_PLAN.json').read_text())
evaluation_context = None


def remember(env, args, get_infos):
    global evaluation_context
    evaluation_context = (env, args, get_infos)


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def after_save(agent, iteration, run_name):
    if iteration != PLAN['end_iteration']:
        return
    import eval19
    from ablation_hooks import digest as model_digest
    env, args, get_infos = evaluation_context
    b = env.unwrapped
    agent.eval()
    before = model_digest(agent)
    seed = 965127
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    obs, info = env.reset(seed=seed, options={'reconfigure': True})
    assert b.num_envs == 8
    initial = dict(rgb=[digest(v) for v in obs['rgb_0']], mesh=[digest(v) for v in b.paper_local_vertices],
                   paper=b.paper.pose.raw_pose.tolist(), pan=b.pan.pose.raw_pose.tolist(),
                   brush=b.broom.pose.raw_pose.tolist(), joints=b.agent.robot.get_qpos().tolist(),
                   diameters=b.paper_scales.tolist(), diameter_m=[v['actual_diameter_m'] for v in b._paper_recipes])
    lanes = [dict(lane=i, first_touch=None, stage=None, early_touch=False, push_m=0., done=False) for i in range(8)]
    for step in range(1, 501):
        action = agent.get_action(obs, private_state=get_infos(args.env_id, info), deterministic=True, alpha=1.)
        obs, reward, term, trunc, info = env.step(action)
        x = eval19.SAMPLE
        keys = x['raw_reward_term_keys']
        values = x['raw_reward_term_values'].cpu().numpy()
        for i, lane in enumerate(lanes):
            if lane['done']:
                continue
            t = dict(zip(keys, values[i]))
            if bool(t['rear_raw_touch']) and lane['first_touch'] is None:
                lane['first_touch'] = step
                lane['early_touch'] = lane['stage'] is None
            if bool(t['rear_staged']) and lane['stage'] is None:
                lane['stage'] = step
            lane['push_m'] = max(lane['push_m'], float(t['rear_push_m']))
            success, fail = bool(x['success'][i]), bool(x['fail'][i])
            if success or fail or step==500:
                lane.update(done=True, step=step, success=success, fail=fail)
        if all(l['done'] for l in lanes):
            break
    assert before == model_digest(agent)
    budget=json.loads((ROOT/'BUDGET.json').read_text())
    done=budget['completed']
    assert set(map(int,done)) == set(range(PLAN['parent_iteration']+1,iteration+1))
    checkpoint=ROOT/'runtime/runs'/run_name/f'resume_{iteration}.json'
    cp=json.loads(checkpoint.read_text())
    assert hashlib.sha256(Path(cp['model']).read_bytes()).hexdigest()==cp['model_sha256']
    result=dict(seed=seed,iteration=iteration,parent=PLAN['parent_full_sha256'],edge_waypoint=PLAN['edge_waypoint'],
                steps=8192*len(done),updates=sum(done.values()),checkpoint=cp['model_sha256'],
                initial=initial,lanes=lanes)
    tmp=ROOT/'PILOT_RESULT.tmp'
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(ROOT/'PILOT_RESULT.json')
    print('PILOT_COMPLETED',iteration,flush=True)
    raise SystemExit(0)

