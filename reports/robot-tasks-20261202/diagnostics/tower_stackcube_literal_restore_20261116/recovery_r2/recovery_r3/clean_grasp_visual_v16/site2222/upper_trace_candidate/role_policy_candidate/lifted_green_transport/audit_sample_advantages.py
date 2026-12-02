"""Inspect the frozen policy's actual sampled returns around ordered green carries."""
from pathlib import Path
import os
import subprocess

code = """
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np

art=Path('/data4/py/diag_tower_sample_upper_1640_2222_20261126/artifacts')
report=json.loads((art/'REPORT.json').read_bytes())
assert (art/'TEARDOWN_READY.json').is_file() and len(report['scenes'])==32
assert report['optimizer_steps']==report['training_steps']==0
native=Path('/data4/py/codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1')
cfg=json.loads((native/'TRAIN_CONFIG.json').read_bytes())['trainer_args']
gamma=cfg['gamma'];lam=cfg['gae_lambda'];n=cfg['num_steps']
assert gamma==lam==.95 and n==96 and cfg['reward_scale']==1
def stats(v):
    return dict(n=len(v),median=float(np.median(v)) if len(v) else None)
entries=[];losses=[];takes=[]
stats_by_horizon={}
for horizon in (32,96):
    rows=[]
    for scene in report['scenes']:
        path=art/scene['trace']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==scene['sha']
        with np.load(path,allow_pickle=False) as z:
            h=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
        first=np.asarray(scene['first'])
        end=np.asarray(scene['end'])
        for i in range(len(first)):
            tg=first[i,:5]
            if not (min(tg)>0 and np.all(np.diff(tg)>=0)):continue
            t=int(tg[-1])
            alive=np.asarray(h['active'][:,i],dtype=bool)
            held=alive&(h['green_grip'][:,i]>.5)&(h['lower'][:,i]>.5)
            distance=np.hypot(h['xy'][:,i],h['z'][:,i]).astype(float)
            xy=h['xy'][:,i].astype(float)
            vert=h['z'][:,i].astype(float)
            current=4+1-np.tanh(5*distance)
            proposed=3+2*(1-np.tanh(5*np.hypot(xy,vert-.03*(xy>=.02))))
            effect=np.where(held & (np.arange(300)+1>t) & (h['top_pose'][:,i]<.5),(proposed-current)/8,0.)
            reward=h['reward'][:,i].astype(float);value=h['value'][:,i].astype(float)
            assert alive[t-1] and held[t-1]
            # Arrays index the completed control. Value is the estimate before that control.
            if horizon==32:
                if t<end[i] and held[t]:
                    entries.append(float(effect[t]))
                for j in range(t,int(end[i])-1):
                    if held[j] and not held[j+1] and h['lower'][j+1,i]>.5 and h['top_pose'][j:j+2,i].max()<.5:
                        losses.append((float(reward[j]-reward[j+1]),float(reward[j]+effect[j]-reward[j+1])))
            for j in range(t,int(end[i])-horizon,8):
                if not held[j-1:j+8].all() or h['top_pose'][j-1:j+8,i].max()>.5:continue
                dd=distance[j-1]-distance[j+7]
                td=reward[j:j+horizon]+gamma*value[j+1:j+horizon+1]-value[j:j+horizon]
                gae=float(((gamma*lam)**np.arange(horizon))@td)
                rows.append((scene['seed'],i,dd,gae))
    by=(np.asarray(rows,dtype=float).reshape(-1,4))
    directions=[by[:,2]>=.002,by[:,2]<=-.002]
    matched=[]
    for key in sorted(set((r[0],r[1]) for r in rows)):
        v=by[(by[:,0]==key[0])&(by[:,1]==key[1])]
        pos=v[v[:,2]>=.002,3];neg=v[v[:,2]<=-.002,3]
        if len(pos) and len(neg):matched.append(float(pos.mean()-neg.mean()))
    stats_by_horizon[horizon]=dict(windows=len(rows),episodes=len(set((r[0],r[1]) for r in rows)),
        approach_adv=stats(by[directions[0],3]),away_adv=stats(by[directions[1],3]),
        within_episode_approach_minus_away=stats(matched),positive_within_episode=sum(v>0 for v in matched))
print(json.dumps(dict(episodes=1024,model=report['model'],windows_by_future_controls=stats_by_horizon,
    normalized_entry_change=stats(entries),actual_hold_minus_next_drop=stats([p[0] for p in losses]),
    candidate_hold_minus_next_drop=stats([p[1] for p in losses]),candidate_hold_above_next_drop=sum(p[1]>0 for p in losses))))
"""
py='/data4/py/baseline_validation_22/venv/bin/python'
p=subprocess.run([py,'-B','-c',code],capture_output=True,text=True,timeout=100,
                 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
if p.returncode:raise RuntimeError(p.stderr[-1400:])
print(p.stdout.strip())
