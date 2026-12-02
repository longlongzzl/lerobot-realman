import json,math
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parent
root=d.parent
def dot(x):return float(np.power(.99,np.arange(len(x)))@x)
def run():
 names=['original','plus','minus','sample','tighten']
 a={}
 for mode in names:
  with np.load(d/(mode+'.npz')) as f:a[mode]={k:f[k] for k in f.files}
 base=a['original'];terms=[k for k in base if k.startswith('r_')]
 with np.load(root/'pen_segment_continuation_20261125/node_8063232/eval_8063232_223011.npz') as f:
  assert np.allclose(base['reward'],f['original_reward_next'][:,:2],atol=1e-6,rtol=0)
  assert np.max(abs(base['mu']-f['original_mean'][:-1,:2,-1]))<3e-5
 out={}
 for i,start in enumerate(base['starts']):
  start=int(start);row={};std=float(base['std']);mu=base['mu'][start,i]
  row['at_trigger']=dict(tick=start,mean_closure_fraction=float((1+mu)/2),sigma_closure_fraction=std/2,sd_to_82pct=float((.64-mu)/std))
  for mode in names:
   b=a[mode]
   for key in ['tcp','pen','pre_c','mu','pre_gate']:
    assert np.allclose(b[key][:start+1,i],base[key][:start+1,i],atol=3e-6,rtol=0),(mode,key)
   act=(b['action'][start:,i]+1)/2;sample=b['pre_gate'][start:,i]&~b['preheld'][start:,i].astype(bool)
   idx=np.flatnonzero(b['held'][start:,i])
   stats=dict(max_cmd=float(act.max()),min_cmd=float(act.min()),max_ready_cmd=float(act[sample].max()),max_actual=float(b['c'][start:,i].max()),n_held=int(len(idx)),first_hold_after_trigger=int(idx[0])+1 if len(idx) else None,table_ticks=int((b['r_table'][start:,i]!=0).sum()),clean_held=int((b['held'][start:,i].astype(bool)&b['clean'][start:,i].astype(bool)).sum()),empty_or_push_ticks=int(((b['r_push'][start:,i]!=0)|(b['r_empty'][start:,i]!=0)).sum()))
   if len(idx):
    t=start+int(idx[0])
    # Rows contain pre-action poses and post-action rewards and flags.
    poses=b['pen'][:t+2,i].astype(np.float64)
    q=poses[:,3:]/np.linalg.norm(poses[:,3:],axis=1,keepdims=True)
    rotations=np.degrees(2*np.arccos(np.clip(abs(q@q[0]),0,1)))
    stats['first_grasp']=dict(
        actual_closure=float(b['c'][t,i]),reward_before=float(b['reward'][t-1,i]),
        reward_at_grasp=float(b['reward'][t,i]),baseline_same_tick=float(base['reward'][t,i]),
        clean=bool(b['clean'][t,i]),max_xy_from_reset_mm=float(
            1000*np.linalg.norm(poses[:,:2]-poses[0,:2],axis=1).max()),
        max_rotation_from_reset_deg=float(rotations.max()))
   for h in [1,20,60,100,len(act)]:
    sl=slice(start,start+h)
    delta=b['reward'][sl,i]-base['reward'][sl,i]
    total=dot(delta);effects={k:dot(b[k][sl,i]-base[k][sl,i]) for k in terms}
    rew=b['reward'][sl,i];v=np.r_[b['v'][:,i],b['last_v'][i]]
    td=rew+.99*v[start+1:start+h+1]-v[sl]
    v0=np.r_[base['v'][:,i],base['last_v'][i]]
    td0=base['reward'][sl,i]+.99*v0[start+1:start+h+1]-v0[sl]
    stats[str(h)]=dict(discounted_delta=total,terms=effects,leave_one_out={k:total-val for k,val in effects.items()},rest=total-sum(effects.values()),truncated_gae_delta=float(np.power(.99*.95,np.arange(h))@(td-td0)),ready_post=int(b['ready'][sl,i].sum()))
    # Rescore both trajectories with the early-closure cost waived only
    # during the environment's strict ready state. Keep the critic frozen.
    waived=(b['ready'][sl,i]*b['r_early'][sl,i]
            -base['ready'][sl,i]*base['r_early'][sl,i])
    stats[str(h)]['waive_early_when_ready']={
        'discounted_delta':dot(delta-waived),
        'truncated_gae_delta':float(np.power(.99*.95,np.arange(h))@(td-td0-waived)),
    }
   row[mode]=stats
  out[str(i+1)]=row
 hist=[json.loads(l) for l in (root/'pen_segment_continuation_20261125/history.jsonl').read_text().splitlines()]
 stats={k:sum(r[k] for r in hist) for k in ['transitions','ready','held_ticks','arm_table_ticks','finger_table_ticks']}
 stats['ready_closure_by_quarter']=[]
 for quarter in np.array_split(np.arange(len(hist)),4):
  batch=[hist[int(j)] for j in quarter]
  n=sum(r['ready'] for r in batch)
  stats['ready_closure_by_quarter'].append(dict(
      end_steps=batch[-1]['steps'],ready_ticks=int(n),
      mean_actual_closure=sum(r['ready_closed_sum'] for r in batch)/n))
 (d/'results.json').write_text(json.dumps(dict(scenes=out,last_training=stats),indent=2))
 print('training',stats)
 for i,r in out.items():
  print(i,r['at_trigger'])
  for mode in names[1:]:
   m=r[mode];print(mode,{k:m[k] for k in ('max_cmd','n_held','clean_held','table_ticks')}, {k:round(m[k]['discounted_delta'],5) for k in ('1','20','60','100')},'100 components',m['100']['terms'])
if __name__=='__main__':run()
