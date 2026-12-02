"""Compare frozen-policy behavior and score the proposed pregrasp correction."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from grasp_timing import approach_progress, retreat_adjustment


def main(root):
    rows = json.loads((root/'paired.json').read_text())
    report = {}
    for name,row in rows.items():
        with np.load(root/f'{name}_trace.npz') as f:
            d = torch.from_numpy(f['arm_distance'])
            trace = f['trace']
        assert d.shape==(321,32) and trace.shape==(320,32,6)
        assert np.isfinite(trace).all() and torch.isfinite(d).all()
        pad,gap,held,extension,bad,contact = trace.transpose(2,0,1)
        assert int(held.any(axis=0).sum())==row['any_grasp']
        stats = {k:row[k] for k in ('any_grasp','clean_grasp','grasped_and_opened','clean_open','home',
                                    'forbidden','cabinet_over_10mm','max_initial_pose_diff','initial_image_mean_abs_diff')}
        stats.update(closest_pad_median_cm=float(100*np.median(pad.min(axis=0))),
                     last40_pad_median_cm=float(100*np.median(pad[-40:])))
        if not held.any() and not bad.any():
            best = d[0]
            active = torch.ones_like(best,dtype=torch.bool)
            adjustments = []
            records = []
            for before,after in zip(d[:-1],d[1:]):
                adjustments.append(retreat_adjustment(best,before,after,active))
                best,credit = approach_progress(best,after,active)
                records.append(credit)
            original = torch.stack(records).sum(0).numpy()
            correction = torch.stack(adjustments).sum(0).numpy()
            stats.update(record_reward_median=float(np.median(original)),
                         signed_retreat_median=float(np.median(correction)),
                         corrected_approach_median=float(np.median(original+correction)))
        report[name] = stats
    script = json.loads((here.parent/'drawer_fresh_geometry_20261130_r1/script_3.json').read_text())
    end = next(i for i,r in enumerate(script) if r['grasp'])
    d = torch.tensor([r['arm_distance'] for r in script[:end]])
    b = torch.cummin(d,0).values
    corrections = retreat_adjustment(b[:-1],d[:-1],d[1:],torch.ones_like(d[:-1],dtype=torch.bool))
    report['successful_script'] = dict(pregrasp_record_reward=sum(r['approach_credit'] for r in script[:end]),
                                     retreat_since_first_control=float(corrections.sum()))
    (root/'review.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__':
    main(Path(sys.argv[1]))
