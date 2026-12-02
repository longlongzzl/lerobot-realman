"""Replay saved first episodes and exercise the reward's batched reset/caching contract."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from brush_height_reward import FREE_HEIGHT_M, MAX_HEIGHT_COST, install

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'runtime'))
from mani_skill.utils.structs.pose import Pose


class Replay:
    device = 'cpu'

    def __init__(self, count, tabletop_z):
        self.num_envs = count
        self.elapsed_steps = torch.zeros(count, dtype=torch.long)
        self.layout = {'desk_top_z': tabletop_z}
        self.broom = SimpleNamespace()

    def _initialize_episode(self, env_idx, options):
        self.elapsed_steps[env_idx] = 0

    def compute_dense_reward(self, obs, action, info):
        self.reward_terms = dict(qualified_success=info[0], failed=info[1])

    def score(self, poses, success, failure):
        self.broom.pose = Pose.create(poses)
        return self.compute_dense_reward(None, None, (success, failure))


install(Replay)


def check_lanes():
    env = Replay(3, 0.1)
    ids = torch.arange(3)
    env._initialize_episode(ids, {})
    pose = torch.zeros((3, 7))
    pose[:, 3] = 1
    zeros = torch.zeros(3, dtype=torch.bool)
    def check(height, win, fail, expected):
        pose[:, 2] = torch.tensor(height) + 0.1
        win, fail = torch.tensor(win, dtype=torch.bool), torch.tensor(fail, dtype=torch.bool)
        env.elapsed_steps += 1
        first = env.score(pose, win, fail)
        second = env.score(pose, win, fail)
        assert torch.equal(first, second)
        assert torch.allclose(first, torch.tensor(expected, dtype=torch.float32), atol=1e-4)
    check([0.15,0.325,0.45], zeros.tolist(), zeros.tolist(), [0,-27.5,-55])
    check([0.18,0.12,0.55], [1,0,0], [0,0,1], [50,0,-5])
    env._initialize_episode(torch.tensor([2]), {})
    check([0.60,0.325,0.15], [1,0,0], [0,0,0], [0,0,0])
    check([0.60,0.45,0.15], [0,1,1], [0,0,0], [0,22.5,50])
    # A low revisit and a second approach/push do not forfeit the final success payment.
    env._initialize_episode(ids, {})
    for z in [0.12,0.17,0.08,0.15,0.09]:
        check([z]*3,[0]*3,[0]*3,[0]*3)
    check([0.08]*3,[1]*3,[0]*3,[50]*3)


def replay(path):
    result = json.loads((path/'EVAL_RESULT.json').read_text())
    desk = json.loads((path.parents[1]/'runtime/layout.json').read_text())['desk_top_z']
    rows = []
    for batch in result['results']:
        data = torch.load(path/f"AUDIT_DATA_{batch['seed']}.pt", map_location='cpu', weights_only=False)
        env = Replay(8, desk)
        env._initialize_episode(torch.arange(8), {})
        ends = torch.tensor([e['terminal']['step'] for e in batch['episodes']])
        elapsed = torch.arange(1, int(ends.max())+1)
        totals = torch.zeros(8)
        old = torch.zeros(8)
        discounts = torch.zeros(8)
        height = torch.full((8,), -float('inf'))
        for step, frame in zip(elapsed, data['trace']):
            env.elapsed_steps[:] = step
            valid = step <= ends
            keys, values = frame['reward_term_keys'], frame['reward_term_values']
            score = env.score(frame['broom'], values[:,keys.index('qualified_success')].bool(),
                              values[:,keys.index('failed')].bool())
            terminal = env.reward_terms['terminal_only_reward']
            if 'terminal_only_reward' in keys:
                assert torch.equal(terminal[valid], values[valid, keys.index('terminal_only_reward')])
                assert torch.allclose(terminal[valid]/20,frame['reward'].reshape(-1)[valid])
            height = torch.where(valid, torch.maximum(height, env.reward_terms['bristle_height_m']), height)
            totals += score * valid
            old += terminal * valid
            discounts += (0.99 ** (int(step)-1)) * score * valid
        for i, ep in enumerate(batch['episodes']):
            rows.append(dict(seed=batch['seed'],lane=i,success=ep['success'],peak_m=height[i].item(),
                             terminal_only=old[i].item(),new_raw_return=totals[i].item(),
                             new_discounted_raw_return=discounts[i].item()))
    assert len(rows)==64
    return dict(episodes=len(rows), success=sum(r['success'] for r in rows),
                affected=sum(abs(r['new_raw_return']-r['terminal_only'])>1e-4 for r in rows),
                success_within_height=sum(r['success'] and r['peak_m']<=FREE_HEIGHT_M for r in rows),
                capped=sum(abs(r['terminal_only']-r['new_raw_return']-MAX_HEIGHT_COST)<1e-3 for r in rows),
                rows=rows)


if __name__ == '__main__':
    torch.set_num_threads(1)
    check_lanes()
    group = Path(sys.argv[1])
    scores = {arm: replay(group/f'broom_{arm}_5to10/evaluations/iteration_1974') for arm in ('original','terminal')}
    assert scores['terminal']['capped']==64 and scores['original']['affected']==0
    assert all(abs(r['new_raw_return']+5)<1e-3 for r in scores['terminal']['rows'] if r['success'])
    old = group.parent/'broom_original_10m_753_2222_20261125_r1'
    archive = replay(old/'evaluations/iteration_1974')
    misses = json.loads((old/'MISS_RECOVERY_RESULT.json').read_text())['rows']
    keys = {(r['seed'],r['lane']) for r in misses if r['distinct_resweep']}
    resweeps = [r for r in archive['rows'] if (r['seed'],r['lane']) in keys]
    assert resweeps
    print(json.dumps(dict(lane_tests_passed=True,discount=0.99,raw_to_native_reward_scale=0.05,scores=scores,
                          archived_2to6_resweeps=resweeps)))
