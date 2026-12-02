"""Measure motion after the previous procedural handoff at the original 20 Hz sampling rate."""
import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
old=root.parent/'Drawer_V44_HOME_AB_20261126'
report={}
for mode in ('absolute','current_delta'):
    rows=[]
    for seed in (761101,761102):
        h=np.load(old/f'{mode}_natural_{seed}.npz')['history']
        for lane,trace in enumerate(h.transpose(1,0,2)):
            active=np.flatnonzero(trace[:,2])
            if not len(active):continue
            start=active[0];v=trace[start:]
            rows.append(dict(seed=seed,lane=lane,handoff_step=int(start+1),
                             peak_arm_qvel_norm_after=float(v[1:,4].max()),
                             rail_excursion_m=float(abs(v[:,8]-v[0,8]).max()),
                             rail_speed_finite_difference_m_s=float(abs(np.diff(v[:,8])).max()*20),
                             counted_home=bool(v[-1,9]>=10)))
    report[mode]=dict(rows=rows,n=len(rows),over10mm=sum(r['rail_excursion_m']>.01 for r in rows),
                      worst_m=max(r['rail_excursion_m'] for r in rows))
(root/'prior_assisted_motion.json').write_text(json.dumps(report,indent=2))
print({k:(v['over10mm'],v['worst_m']) for k,v in report.items()})

