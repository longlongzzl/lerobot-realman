"""Check the candidate feedback against real rigid-body traces and a receding empty hand."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from dock_assets import OUT
from dock_reward import DockProgress
from home_dense import task_reward

def check():
    tmp=OUT.parents[1]/'tmp/remote_dock_v2'
    cases=['home_0','home_90','home_minus90','no_grasp','no_release','early_release','rim']
    results={}
    for name in cases:
        trace=json.loads((tmp/(name+'.json')).read_text())['trace']
        history=DockProgress(1,'cpu');rewards=[]
        for i,r in enumerate(trace):
            R=Rotation.from_quat(r['object_q'],scalar_first=True).as_matrix()
            pads=np.array(r['pads']);p=np.array(r['p']);jaw=pads[1]-pads[0]
            v=pads.mean(0)-p-R@np.array([.034,0,.012])
            x=dict(reach=np.linalg.norm(v),reach_z=v[2],reach_xy=np.linalg.norm(v[:2]),span=np.linalg.norm(jaw),
                pair=min(r['pair_N'])>.05,one_side=max(r['pair_N'])>.05,bad=r['bump_N']>.1 or r['table_N']>.1,
                height=p[2],object_table=r['object_table_N'],scale=1.,dock_scale=1.,depth=r['depth_mm']/1000,
                throat_x=r['tip_local_mm'][0]/1000,throat_y=r['tip_local_mm'][1]/1000,
                support=r['support_N'],up=r['upright'],settled=r['speed']<.012 and r['omega']<.25,
                hand=r['hand_N']>.02,jaw_align=abs(jaw@R[:,1])/np.linalg.norm(jaw),width_align=abs(R[0,1]))
            x={k:torch.as_tensor([v]) for k,v in x.items()}
            st=history.step(torch.tensor([i]),x)
            reward=float(task_reward(x,st)/17)
            assert np.isfinite(reward)
            rewards.append(reward)
            if i==0 and name=='home_0':
                drift=dict(x,reach=torch.tensor([.664]),reach_xy=torch.tensor([.55]),reach_z=torch.tensor([.37]))
                drift_reward=float(task_reward(drift,st)/17)
                assert reward-drift_reward>.12
                start_reward=reward
        results[name]=dict(phase=int(st['phase']),success=bool(st['success']),end=rewards[-1],mean=np.mean(rewards))
    assert all(results[n]['success'] and results[n]['end']>.99 for n in cases[:3])
    assert not any(results[n]['success'] for n in cases[3:])
    assert min(results[n]['mean'] for n in cases[:3])>max(results[n]['mean'] for n in cases[3:])
    report=dict(actual_traces=results,ungrasped_contrast=dict(home=start_reward,far=drift_reward))
    (tmp/'home_dense_replay.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
if __name__=='__main__':check()
