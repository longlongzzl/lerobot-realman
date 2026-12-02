from pathlib import Path
import json
import numpy as np
from analyze import d, records,describe

def cumulative_reward(r,begin,end):
    discount=.99**np.arange(end-begin)
    return (r['reward_next'][begin:end]*discount[:,None]).sum(0)

def events(r):
    distal=r['grasp_target_dist']
    aligned=(distal<=.002)&(r['approach_down_score']>=.98)&(r['tcp_jaw_to_pen_perp_score']>=.95)
    steps={}
    for name,key in [('reached_2mm',aligned),('first_contact',r['robot_pen_force']>=.05),('held',r['is_grasped']),('both_pads_force',(r['left_force']>=.05)&(r['right_force']>=.05))]:
        steps[name]=[int(q[0]) if (q:=np.flatnonzero(c)).size else None for c in key.T]
    out={'events':steps}
    for name in ['reached_2mm','held']:
        sel=[(t,i) for i,t in enumerate(steps[name]) if t is not None]
        if not sel:continue
        out[name]={}
        for k in ['left_force','right_force','pre_xy','pre_rotation','gripper_closed_fraction','robot_pen_force','native_clean']:
            out[name][k]=describe([r[k][t,i] for t,i in sel])
        out[name]['prior_command']=describe([(np.clip(r['action'][max(t-1,0),i,-1],-1,1)+1)/2 for t,i in sel])
    clean=r['native_clean']
    held=r['is_grasped']
    out['native_clean_held_by_lane']=(clean&held).sum(axis=0).tolist()
    out['end_pen_center_mm']=describe(r['pen_center_z'][-1]*1000)
    out['end_pen_tip_mm']=describe(r['pen_lower_tip_z'][-1]*1000)
    out['max_table_force_N']=describe(r['finger_table_force'].max(axis=0))
    return out

modes=['ppo','reference_arm','reference_jaw','reference']
data={x:records(d/'audit'/(x+'.npz')) for x in modes if (d/'audit'/(x+'.npz')).exists()}
out={'events_by_mode':{k:events(v) for k,v in data.items()}}
for name,other in [('reference','reference_arm'),('reference','ppo')]:
    if name not in data or other not in data:continue
    x=data[name];y=data[other];result={}
    for t0,t1 in [(0,110),(110,180),(180,210),(210,299),(0,299)]:
        val=cumulative_reward(x,t0,t1)-cumulative_reward(y,t0,t1)
        result[f'{t0}_{t1}']=dict(delta=describe(val),positive=int((val>0).sum()))
    out[name+'_vs_'+other]=result
(d/'physical_evidence.json').write_text(json.dumps(out,indent=2,allow_nan=False))
