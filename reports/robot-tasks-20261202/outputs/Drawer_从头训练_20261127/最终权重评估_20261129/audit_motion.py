"""Measure physical movement and rescore the frozen policy's pregrasp approach."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from grasp_timing import approach_progress


def main(root):
    seeds = json.loads((root/'RUN_CONTRACT.json').read_text())['seeds']
    rows = json.loads((root/'final_results.json').read_text())
    assert [r['seed'] for r in rows] == seeds
    assert all(r['n'] == 32 and r['any_grasp'] == r['forbidden'] == r['outside'] == 0 for r in rows)
    records = []
    for seed in seeds:
        with np.load(root/f'motion_{seed}.npz') as f:
            records.append({k:f[k] for k in f.files})
    motion = {k:np.concatenate([r[k] for r in records],axis=1) for k in records[0]}
    assert all(a.shape[:2] == (320,96) and np.isfinite(a).all() for a in motion.values())
    pad_distance = 1000*np.linalg.norm(motion['pad']-motion['handle'],axis=-1)
    arm_distance = torch.from_numpy(motion['arm_distance'])
    # The post-step trace starts after the first control. Use the best over that
    # prefix at the window boundary. Including reset can only reduce later credit.
    best = arm_distance[0].clone()
    eligible = torch.ones_like(best,dtype=torch.bool)
    credits = []
    for distance in arm_distance:
        best,credit = approach_progress(best,distance,eligible)
        credits.append(credit.numpy())
    credit = np.stack(credits)
    result = {'episodes':int(pad_distance.shape[1]),'distance_median_mm_after_control':
              {str(t):float(np.median(pad_distance[t-1])) for t in (1,40,80,160,240,320)}}
    for start in (80,160):
        sl = slice(start,None)
        old_reward = motion['reward'][sl]
        wrist = motion['wrist'][sl]
        pad = motion['pad'][sl]
        # Each lane's farthest excursion from its own first position in the window.
        def max_excursion_mm(points):
            return 1000*np.linalg.norm(points-points[:1],axis=-1).max(axis=0)
        def typical_step_mm(lag):
            return float(1000*np.median(np.linalg.norm(wrist[lag:]-wrist[:-lag],axis=-1)))
        result[f'controls_{start+1}_through_320'] = {
            'wrist_max_excursion_median_mm':float(np.median(max_excursion_mm(wrist))),
            'wrist_max_excursion_p90_mm':float(np.percentile(max_excursion_mm(wrist),90)),
            'wrist_step_median_mm_by_lag':{str(n):typical_step_mm(n) for n in (1,2,4)},
            'pad_max_excursion_median_mm':float(np.median(max_excursion_mm(pad))),
            'pad_radial_range_median_mm':float(np.median(np.ptp(pad_distance[sl],axis=0))),
            'old_total_reward_median':float(np.median(old_reward.sum(0))),
            'old_positive_frame_fraction':float((old_reward>0).mean()),
            'revised_approach_credit_median_upper_bound':float(np.median(credit[sl].sum(0))),
            'revised_zero_approach_credit_frame_fraction_lower_bound':float((credit[sl]==0).mean()),
            'old_closing_cost_max':float(motion['closing_cost'][sl].max()),
        }
    (root/'motion_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    main(Path(sys.argv[1]))
