from pathlib import Path
import json
import numpy as np
from analyze import d,records,measure,describe

result={}
for case in ('reference','across2'):
    f=d/'reward'/(case+'.npz')
    if not f.is_file():continue
    a=records(f)
    if case=='reference':
        prev=records(d/'audit/reference.npz')
    else:
        file=d.parent/'pen_xy_research12h_20261122/tolerance_across2_237011.npz'
        with np.load(file) as src:
            prev={k[len(case)+1:]:src[k] for k in src if k.startswith(case+'_')}
    # Require identical native optical, action, pose and hold observations before
    # interpreting any return differences as changes to the reward calculation.
    fields=['initial_rgb','action','pen','tcp','is_grasped','gripper_closed_fraction','robot_pen_force']
    parity={k:bool(np.array_equal(a[k],prev[k])) for k in fields}
    counts=measure(237011,a)['counts']
    positive=np.any(a['is_grasped'],axis=0)
    r=dict(counts=counts,unchanged=parity,eligible=int(positive.sum()))
    if case=='reference':
        assert all(parity.values()),parity
        base=records(d/'audit/reference_arm.npz')
        disc=.99**np.arange(len(a['reward_next']))
        def adv(x):return disc@(x['reward_next']-base['reward_next'])
        r['per_lane_return_over_ppo_jaw_before']=adv(prev).tolist()
        r['per_lane_return_over_ppo_jaw_after']=adv(a).tolist()
        fh=np.argmax(a['is_grasped'],axis=0)
        rows=[]
        for i,t in enumerate(fh):
            if not positive[i]:continue
            contact=np.flatnonzero(a['robot_pen_force'][:t+1,i]>=.05)[0]
            ref=a['pen'][contact-1,i];pose=a['pen'][t,i]
            q=ref[3:].astype(float);p=pose[3:].astype(float)
            rad=2*np.arccos(np.clip(abs(q@p/np.linalg.norm(p)/np.linalg.norm(q)),0,1))
            rows.append(dict(lane=i,old_clean=bool(prev['native_clean'][t,i]),new_clean=bool(a['native_clean'][t,i]),
                since_reset_peak_angle_deg=float(np.rad2deg(prev['pre_rotation'][t,i])),since_reset_peak_xy_mm=float(1000*prev['pre_xy'][t,i]),
                contact_to_hold_angle_deg=float(np.rad2deg(rad)),contact_to_hold_3d_mm=float(1000*np.linalg.norm(pose[:3]-ref[:3]))))
        r['first_grasps']=rows
    result[case]=r
(d/'correction_validation.json').write_text(json.dumps(result,indent=2,allow_nan=False))
for case,r in result.items():print(case,r['counts'],r['unchanged'])
