"""Replay real differential contact traces through the training stage machine."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from dock_assets import OUT
from dock_reward import DockProgress

TMP=OUT.parents[1]/'tmp/remote_dock_v2'

def audit():
    result={}
    names=['demo','plus','minus','no_grasp','no_release','early_release','rim']
    for case in names:
        data=json.loads((TMP/(case+'.json')).read_text())
        stages=DockProgress(1,'cpu'); events={}; gains=[]; stable=0
        for i,a in enumerate(data['trace']):
            R=Rotation.from_quat(a['object_q'],scalar_first=True).as_matrix()
            pads=np.array(a['pads']); jaw=pads[1]-pads[0]
            p=np.array(a['p'])
            grip=p+.034*R[:,0]+.012*R[:,2]
            x=dict(pair=min(a['pair_N'])>.05,one_side=max(a['pair_N'])>.05,
                   bad=a['bump_N']>.1 or a['table_N']>.1,object_table=a['object_table_N'],
                   scale=1.,dock_scale=1.,height=p[2],depth=.001*a['depth_mm'],
                   throat_x=.001*a['tip_local_mm'][0],throat_y=.001*a['tip_local_mm'][1],
                   support=a['support_N'],up=a['upright'],settled=a['speed']<.012 and a['omega']<.25,
                   hand=a['hand_N']>.02,reach=np.linalg.norm(grip-pads.mean(0)),
                   jaw_align=abs(jaw@R[:,1])/np.linalg.norm(jaw))
            x={k:torch.tensor([v]) for k,v in x.items()}
            o=stages.step(torch.tensor([i]),x)
            phase=int(o['phase'].item())
            if phase not in events: events[phase]=a['t']
            gains.append(float(o['stage_reward']))
            stable=int(o['stable_steps'])
        result[case]=dict(phase=phase,first_at_seconds=events,stable_end_s=stable/20,
                          reward_sum=round(sum(gains),3),final_depth_mm=data['trace'][-1]['depth_mm'],
                          final_success=bool(o['success']))
    assert all(result[n]['final_success'] for n in names[:3])
    assert not any(result[n]['final_success'] for n in names[3:])
    assert result['no_grasp']['phase']==0 and result['no_release']['phase']==3
    assert min(result[n]['reward_sum'] for n in names[:3])>max(result[n]['reward_sum'] for n in names[3:])
    (OUT/'contact_reward_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
if __name__=='__main__': audit()
