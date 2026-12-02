from pathlib import Path
import json,subprocess,os
py='/data4/py/baseline_validation_22/venv/bin/python'
code="""
import torch,numpy as np,json,hashlib
from math import erfc,sqrt,log
from pathlib import Path
base=Path('/data4/py')
out={}
for label,job in [('previous82','eval_tower_sixstage_previous_pick82_2222_20261130_r1'),('first82','eval_tower_sixstage_first_pick82_2222_20261130_r1'),('new164','eval_tower_sixstage_pick_cp0164_2222_20261130_r1')]:
    w=base/job
    assert json.loads((w/'artifacts/EVALUATION_RECEIPT.json').read_bytes())['passed']
    recipe=json.loads((w/'recipe.json').read_bytes())
    raw=torch.load(recipe['checkpoint'],map_location='cpu',weights_only=False,mmap=True)['agent']
    key=next(k for k in raw if k.endswith('actor_logstd.original') or k=='actor_logstd')
    std=max(float(raw[key].reshape(-1)[-1].exp()),.4)
    scenes=json.loads((w/'artifacts/REPORT.json').read_bytes())['scenes']
    cmd=[];ap=[];eligible=[]
    for s in scenes:
        p=w/'artifacts'/s['release_trace']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==s['release_trace_sha']
        with np.load(p,allow_pickle=False) as f: c=dict(zip(f['fields'].tolist(),np.moveaxis(f['values'],-1,0)))
        alive=c['active']>.5
        cmd.extend(c['jaw_command'][alive].tolist());ap.extend(c['physical_opening'][alive].tolist())
        lanes=np.asarray(s['first_pick_check']['episode_flags']['aligned'],dtype=bool)
        eligible.extend(c['jaw_command'][(alive & lanes[None,:])].tolist())
    v=np.asarray(cmd)
    out[label]=dict(deterministic_command_percentiles=np.percentile(v,[0,10,50,90,100]).tolist(),gripper_effective_std=std,
        controls=len(v),aligned_lanes_all_ticks_range=[min(eligible),max(eligible)] if eligible else None,
        close_side_mean_fraction=float(np.mean(v>0)),finger_aperture_median=float(np.median(ap)),
        expected_fraction_sampled_above_zero_if_replaying_these_observations=float(np.mean([.5*erfc(-m/(sqrt(2)*std)) for m in cmd])))
print(json.dumps(out))
"""
r=subprocess.run([py,'-B','-c',code],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
if r.returncode:raise RuntimeError(r.stderr.decode()[-1000:])
print(r.stdout.decode().strip())

