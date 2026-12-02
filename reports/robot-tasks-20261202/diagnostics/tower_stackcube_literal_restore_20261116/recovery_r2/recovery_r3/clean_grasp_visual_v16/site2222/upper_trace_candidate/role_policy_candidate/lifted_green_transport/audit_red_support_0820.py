from pathlib import Path
import ast,hashlib,json,os,subprocess

base=Path('/data4/py')
w=base/'codex_tower_green_postlift_stack_s1_2222_20261126_r1'
replay=base/'eval_tower_green_postlift_0820_fixed_2222_20261126'
m=json.loads((w/'SOURCE_SHA256.json').read_bytes())
paths=['green_carry_reward.py','lower_support_credit.py','literal_two_placements.py','literal_stackcube_pair.py','clean_grasp_reward.py','original_red_release_score.py','runtime_stackcube_reward.py','full_task_contract.py','full_task_factory.py','reference/runtime_compute_dense_reward.py','reference/task_source.py']
digests={}
for name in paths:
    val=hashlib.sha256((w/name).read_bytes()).hexdigest()
    assert m[name]==val,name
    digests[name]=val
code="""
from pathlib import Path
import hashlib,json,sys
import numpy as np
art=Path(sys.argv[1])/'artifacts'
rec=json.loads((art/'EVALUATION_RECEIPT.json').read_bytes())
assert rec['passed'] and rec['optimizer_steps']==rec['training_steps']==0
rep=json.loads((art/'REPORT.json').read_bytes())
s=next(v for v in rep['scenes'] if v['seed']==30007)
def read(k):
    p=art/s[k];assert hashlib.sha256(p.read_bytes()).hexdigest()==s[k+'_sha']
    with np.load(p,allow_pickle=False) as z:return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
h=read('upper_trace');ab=read('release_trace')
i=24
assert s['first_ticks']['carried_green_lift10'][i]==173
def row(t):
    # release_trace[0] was measured after control 1, before control 2.
    j=t-1
    geometry=bool(h['base_pose'][j,i])
    phase=bool(ab['released_before'][j,i]) if j<len(ab['released_before']) else None
    force=float(ab['ab_force'][j,i]) if phase is not None else None
    if phase is not None:assert bool(h['supported'][j,i])==(phase and force>.05)
    xy=float(h['xy'][j,i]);z=float(h['z'][j,i])
    held=bool(h['grip'][j,i]);ok=bool(h['supported'][j,i]);pose=bool(h['top_pose'][j,i])
    far=float(xy>=.02)
    d=(xy*xy+(z-.03*far)**2)**.5
    ca=3.+2*(1-np.tanh(5*d))-float(h['clearance'][j,i]<=.04) if t>173 and held and ok and not pose else (0. if phase is False else None)
    return dict(t=t,ab_pose=geometry,phase=phase,supported=ok,red_blue_N=None if force is None else round(force,4),
      red_blue_xy_mm=round(float(ab['xy_error'][j,i])*1000,2) if phase is not None else None,
      red_blue_zerr_mm=round(float(ab['z_error'][j,i])*1000,2) if phase is not None else None,
      robot_red=bool(h['red_contact'][j,i]),robot_blue=bool(h['blue_contact'][j,i]),table=bool(h['table_contact'][j,i]),
      green_red_contact_force_over_005=bool(h['top_load'][j,i]),held=held,xy_mm=round(1000*xy,2),z_mm=round(1000*z,2),
      clearance_mm=round(1000*float(h['clearance'][j,i]),2),ca_formula=round(float(ca),6) if ca is not None else None,
      supported_bonus_total=1. if ok else None)
rows=[row(t) for t in range(173,300)]
def runs(k):
    b=[v['t'] for v in rows if v[k]]
    return [[x[0],x[-1]] for x in np.split(np.array(b,dtype=int),np.where(np.diff(b)>1)[0]+1) if len(x)]
print(json.dumps(dict(rows=[v for v in rows if v['t'] in [173,174,195,205,208,209,210,211,212,213,214,215,218,220,225,240,270,294,295,299]],runs={k:runs(k) for k in ['ab_pose','phase','supported','held','robot_red','robot_blue','green_red_contact_force_over_005','table']}),default=lambda x:int(x)))
"""
py='/data4/py/baseline_validation_22/venv/bin/python'
p=subprocess.run([py,'-B','-c',code,str(replay)],capture_output=True,text=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},timeout=40)
if p.returncode:raise RuntimeError(p.stderr[-1200:])
print(json.dumps(dict(sources=digests,trace=json.loads(p.stdout))))
