"""Compare the actor's actual pickup/support boxes to independently rendered object boxes."""
import os
from pathlib import Path
import subprocess

task=Path('/data4/py/codex_tower_green_postlift_stack_s1_2222_20261126_r1')
code="""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from actor_target_roles import target_role_pixels
from model_runtime import load_model_source, tensor_digest

torch.set_num_threads(2)
base=Path('/data4/py')
old=base/'eval_tower_green_postlift_2050_fixed_2222_20261126'/'artifacts'
new=base/'eval_tower_held_visual_2050_2222_20261127'/'artifacts'
def read(p):return json.loads(p.read_bytes())
for f in (old,new):
    rec=read(f/'EVALUATION_RECEIPT.json')
    assert rec['passed'] and rec['episodes']==256 and rec['training_steps']==rec['optimizer_steps']==0
orig,rep=read(old/'REPORT.json'),read(new/'REPORT.json')
assert orig['model']==rep['model'] and orig['iteration']==rep['iteration']==2050
recipe=read(new.parent/'recipe.json')
ck=Path(recipe['checkpoint'])
assert hashlib.sha256(ck.read_bytes()).hexdigest()==recipe['weights_sha256']
env=SimpleNamespace(unwrapped=SimpleNamespace(single_action_space=SimpleNamespace(shape=(8,))))
schema=dict(state=torch.zeros(1,23),rgb_0=torch.zeros(1,128,128,3,dtype=torch.uint8))
net=load_model_source().Agent('softmax',.2,env,schema,'4',10,5,torch.device('cpu'),0,30,1,1,critic_use_pi=1,
    roi_keys=('gripper','cube_a','cube_b','cube_c')).eval()
cp=torch.load(ck,map_location='cpu',weights_only=False,mmap=True)
net.load_state_dict(cp['agent'],strict=True)
assert tensor_digest(net.state_dict())==rep['model'] and net.uses_release_history
det=net.feature_net.extractors['rgb_0'].roi_predictor
def predict(im):
    det(im.permute(0,3,1,2).float()/255.)
    vis=det.last_vis.detach().clone()
    boxes=det.last_pred_bboxes_float.detach().clone()
    raw=boxes/vis.clamp_min(.05)[:,:,None]
    centers=(raw[:,:,:2]+raw[:,:,2:])*.5
    return boxes,vis,centers
def error(a,b):return float(np.linalg.norm(a-b))
camera=read(Path('TRAIN_ENV.json'))['base_camera_settings']
eye=np.asarray(camera['pos'])
forward=np.asarray(camera['target'])-eye
forward=forward/np.linalg.norm(forward)
right=np.cross(forward,[0.,0.,1.])
right=right/np.linalg.norm(right)
down=np.cross(forward,right)
focal=64/np.tan(camera['fov']/2)
def project(point):
    v=point-eye
    return 63.5+focal*np.asarray([v@down,v@right])/(v@forward)
def on_height(yx,z):
    y,x=(yx-63.5)/focal
    ray=forward+x*right+y*down
    return (eye+(z-eye[2])*ray/ray[2])[:2]

rows=[]
worst_trajectory_error=0.
for a,b in zip(orig['scenes'],rep['scenes']):
    assert a['seed']==b['seed'] and a['first_rgb_sha256']==b['first_rgb_sha256']
    assert a['first_ticks']==b['first_ticks'] and a['success_flags']==b['success_flags']
    for key in ('upper_trace','contact_ledger'):
        files=[folder/sc[key] for folder,sc in [(old,a),(new,b)]]
        for f,sc in zip(files,(a,b)):
            assert hashlib.sha256(f.read_bytes()).hexdigest()==sc[key+'_sha']
        with np.load(files[0],allow_pickle=False) as x,np.load(files[1],allow_pickle=False) as y:
            assert np.array_equal(x['fields'],y['fields'])
            worst_trajectory_error=max(worst_trajectory_error,float(np.abs(x['values']-y['values']).max()))
    if 'held_views' not in b:
        continue
    path=new/b['held_views']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==b['held_views_sha']
    with np.load(path,allow_pickle=False) as packed:
        h={k:packed[k] for k in packed.files}
    with torch.no_grad():
        for j in range(0,len(h['tick']),12):
            sl=slice(j,j+12)
            state=torch.from_numpy(h['state'][sl])
            rgb=torch.from_numpy(h['rgb'][sl])
            private=torch.from_numpy(h['private'][sl])
            assert (state[:,22]>.5).all()
            mu=net.get_action(dict(state=state,rgb_0=rgb),private,deterministic=True,alpha=0)
            raw,vis,raw_center=predict(rgb)
            role_image=target_role_pixels(rgb,raw,vis)
            _,prob,center=predict(role_image)
            probs,centers=prob.numpy(),center.numpy()
            delta=np.abs(mu.numpy()-h['action'][sl]).max(-1)
            for k,(tick,lane) in enumerate(zip(h['tick'][sl],h['lane'][sl])):
                steps=[a['first_ticks'][name][lane] for name in ('red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10')]
                if not all(steps) or steps!=sorted(steps):
                    continue
                assert steps[-1]<=tick
                boxes=h['boxes'][j+k].astype(float)
                assert boxes.shape==(3,4)
                actual=(boxes[:,:2]+boxes[:,2:])*.5
                visible=np.all(boxes[:,2:]-boxes[:,:2]>6,axis=1)
                red,blue,green=actual
                pickup,support=centers[k,1:3]
                red_xyz=h['private'][j+k,:3].astype(float)
                goal_xyz=red_xyz+[0.,0.,.035]
                hover_xyz=red_xyz+[0.,0.,.065]
                ray_xy=on_height(support,red_xyz[2])
                raw_red=raw_center[k,1].numpy()
                redbox=boxes[0]
                inner=(support>=redbox[:2]+3)&(support<=redbox[2:]-3)
                rows.append(dict(seed=b['seed'],lane=int(lane),t=int(tick),
                    raw_red_error_px=error(raw_red,red),role_shift_px=error(raw_red,support),
                    support_minus_red_y=float(support[0]-red[0]),support_minus_red_x=float(support[1]-red[1]),
                    red_oracle_to_projected_px=error(red,project(red_xyz)),
                    support_to_projected_red_px=error(support,project(red_xyz)),
                    support_to_final_projection_px=error(support,project(goal_xyz)),
                    support_to_far_projection_px=error(support,project(hover_xyz)),
                    ray_at_red_height_xy_error_mm=1000*error(ray_xy,red_xyz[:2]),
                    center_in_red_extent=bool(np.all(inner)),
                    action_error=float(delta[k]),support_visible=float(probs[k,2]),
                    pickup_visible=float(probs[k,1]),red_mask=bool(visible[0]),
                    blue_mask=bool(visible[1]),green_mask=bool(visible[2]),
                    support_to_red=error(support,red),support_to_blue=error(support,blue),
                    pickup_to_green=error(pickup,green),pickup_to_red=error(pickup,red),
                    red_blue_gap=error(red,blue),red_green_gap=error(red,green)))
assert worst_trajectory_error<2e-5 and rows
def summary(rr):
    support=[r for r in rr if r['red_mask'] and r['blue_mask'] and r['support_visible']>.55]
    pickup=[r for r in rr if r['green_mask'] and r['red_mask'] and r['pickup_visible']>.55]
    def median(r,k):return float(np.median([x[k] for x in r])) if r else None
    return dict(frames=len(rr),episodes=len({(r['seed'],r['lane']) for r in rr}),
        action_agrees_0002=sum(r['action_error']<2e-4 for r in rr),
        worst_action_error=max(r['action_error'] for r in rr),
        support_comparable=len(support),support_closer_red=sum(r['support_to_red']<r['support_to_blue'] for r in support),
        center_in_red_extent=sum(r['center_in_red_extent'] for r in support),
        pixel_geometry={k:median(support,k) for k in ('raw_red_error_px','role_shift_px','support_minus_red_y',
            'support_minus_red_x','red_oracle_to_projected_px','support_to_projected_red_px',
            'support_to_final_projection_px','support_to_far_projection_px','ray_at_red_height_xy_error_mm')},
        red_support_error_px=median(support,'support_to_red'),blue_support_error_px=median(support,'support_to_blue'),
        red_blue_separation_px=median(support,'red_blue_gap'),pickup_comparable=len(pickup),
        pickup_closer_green=sum(r['pickup_to_green']<r['pickup_to_red'] for r in pickup),
        green_pickup_error_px=median(pickup,'pickup_to_green'),red_pickup_error_px=median(pickup,'pickup_to_red'))
drift=[r for r in rows if (r['seed'],r['lane'])==(30005,22)]
assert len(drift)==36
print(json.dumps(dict(model=rep['model'],native_replay_max_error=worst_trajectory_error,overall=summary(rows),
    selected_145_control_hold=summary(drift),rows=rows)))
"""
p=subprocess.run(['nice','-n','15','/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],cwd=task,
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'},
    capture_output=True,text=True,timeout=160)
if p.returncode:
    raise RuntimeError(p.stderr[-1800:])
print(p.stdout.strip())
