"""Check pickup/support recognition in the two native actor views of a recorded real upper carry."""
from pathlib import Path
import os
import subprocess

task=Path('/data4/py/codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1')
code="""
import hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
from actor_target_roles import target_role_pixels
from model_runtime import load_model_source,tensor_digest
torch.set_num_threads(2)
torch.manual_seed(1)
native=Path('artifacts/native')
art=Path('/data4/py/eval_tower_ref_roles_1640_fixed_2222_20261126/artifacts')
report=json.loads((art/'REPORT.json').read_bytes())
scene=next(s for s in report['scenes'] if s['seed']==30002)
with np.load(native/'camera/inputs_1640_30002.npz',allow_pickle=False) as z:
    rgb=torch.from_numpy(z['rgb'])
    raw_state=torch.from_numpy(z['state'])
    tick=z['tick']; lanes=z['lanes']; paid_action=z['action']
assert hashlib.sha256((art/scene['upper_trace']).read_bytes()).hexdigest()==scene['upper_trace_sha']
with np.load(art/scene['upper_trace'],allow_pickle=False) as z:
    geo=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
env=NS(unwrapped=NS(single_action_space=NS(shape=(8,))))
obs=dict(state=raw_state[0],rgb_0=rgb[0])
net=load_model_source().Agent('softmax',.2,env,obs,'4',10,5,torch.device('cpu'),0,30,1,1,critic_use_pi=1,
                             roi_keys=('gripper','cube_a','cube_b','cube_c')).eval()
cp=torch.load(native/'milestone_1640.pt',map_location='cpu',mmap=True,weights_only=False)
net.load_state_dict(cp['agent'],strict=True)
assert tensor_digest(net.state_dict())==report['model']
det=net.feature_net.extractors['rgb_0'].roi_predictor
def boxes(im):
    det(im.permute(0,3,1,2).float()/255)
    v=det.last_vis.detach().clone()
    b=det.last_pred_bboxes_float.detach().clone()
    raw=b/v.clamp_min(.05)[:,:,None]
    return b,v,(raw[:,:,:2]+raw[:,:,2:])*.5
rows=[]
with torch.no_grad():
    for index,t in enumerate(tick):
        if t<1:continue
        states=raw_state[index]
        images=rgb[index]
        private=torch.zeros((len(lanes),30))
        private[:,28]=torch.from_numpy(geo['supported'][t-1,lanes].copy())
        mu=net.get_action(dict(state=states,rgb_0=images),private,deterministic=True,alpha=0)
        b,v,uv=boxes(images)
        synthetic=target_role_pixels(images,b,v)
        _,vs,uvs=boxes(synthetic)
        pixels=(images!=synthetic).any(dim=-1).sum((1,2))
        for j,i in enumerate(lanes.tolist()):
            lift=scene['first_ticks']['carried_green_lift10'][i]
            if not (lift and t>=lift and geo['grip'][t-1,i]>.5 and geo['supported'][t-1,i]>.5 and geo['active'][t-1,i]>.5):continue
            assert states[j,22]>.5
            err=float(np.max(np.abs(mu[j].numpy()-paid_action[index,j])))
            rows.append(dict(tick=int(t),lane=i,arm_jaw_action_error=err,pixels=int(pixels[j]),
                xyz_error_mm=float(1000*np.hypot(geo['xy'][t-1,i],geo['z'][t-1,i])),
                original_red_vis=float(v[j,1]),as_support_vis=float(vs[j,2]),original_green_vis=float(v[j,3]),as_pickup_vis=float(vs[j,1]),
                support_box_center_disagreement_px=float((uv[j,1]-uvs[j,2]).norm()),
                pickup_box_center_disagreement_px=float((uv[j,3]-uvs[j,1]).norm()),
                support_distance_to_original_blue_px=float((uv[j,2]-uvs[j,2]).norm())))
assert rows
def quant(k):
    return np.quantile([r[k] for r in rows],[0,.5,1]).tolist()
print(json.dumps(dict(model=report['model'],frames=len(rows),lanes=sorted({r['lane'] for r in rows}),rows=rows,
    quantiles={k:quant(k) for k in ('arm_jaw_action_error','pixels','original_red_vis','as_support_vis','original_green_vis','as_pickup_vis',
    'support_box_center_disagreement_px','pickup_box_center_disagreement_px','support_distance_to_original_blue_px')})))
"""
p=subprocess.run(['nice','-n','15','/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],cwd=task,
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True,timeout=120)
if p.returncode:
    raise RuntimeError(p.stderr[-1700:])
print(p.stdout.strip())
