from pathlib import Path
import base64,hashlib,io,json,sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from cp410_height_fk import fk
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d/'carry_pad_target_1201'))
from grasp_alignment import closing_measurement
root=Path('D:/codex_project/机器人')
out=root/'outputs/Tower_六阶段奖励_20261129/闭爪与搬运同一指腹目标'
j=json.loads((root/'diagnostics/stack_deploy_20261031/export_cp410_measured_geometry22_22.json').read_bytes())['data']
payload=base64.b64decode(j['data'],validate=True)
assert hashlib.sha256(payload).hexdigest()==j['sha256'] and j['it']==410
with np.load(io.BytesIO(payload)) as v:
    a=v['lane'];obs=v['ref'];replayed_state=v['replay'];orig_action=v['ref_action'][:,7]
assert np.allclose(a[::4,44:52],replayed_state[:,:8],atol=1e-6)
left,right,cube=a[:,:7],a[:,7:14],a[:,21:28];mid=a[:,28:31]
rad=.020*np.abs(Rotation.from_quat(cube[:,[4,5,6,3]]).as_matrix()[:,2,:]).sum(1)
top=cube[:,2]+rad
xy=np.linalg.norm(mid[:,:2]-cube[:,:2],axis=1)
ts=np.arange(len(a))/20
def matrix(p):
    return Rotation.from_quat(p[:,[4,5,6,3]]).as_matrix()
cutoff=[]
for p,other in [(left,right),(right,left)]:
    axes=matrix(p)
    xe=np.where(np.sum((other[:,:3]-p[:,:3])*axes[:,:,0],axis=1)>0,-.017,-.0255)
    heights=[p[:,2]+axes[:,2,0]*xe+axes[:,2,1]*y+axes[:,2,2]*z for y in [.036,.058] for z in [-.007,.007]]
    cutoff.append(np.min(heights,axis=0))
low=np.minimum(*cutoff)
def gate(delta):
    l=left.copy();r=right.copy()
    l[:,:3]+=delta;r[:,:3]+=delta
    return closing_measurement(torch.tensor(l),torch.tensor(r),torch.tensor(cube),torch.full((len(a),),.020))[1].numpy()
dz=cube[:,2]-mid[:,2]
dzcol=np.stack((np.zeros(len(a)),np.zeros(len(a)),dz),axis=1)
possible=gate(dzcol);orig=gate(np.zeros((len(a),3)));assert np.array_equal(orig,a[:,-5].astype(bool))
original_mid=np.stack([fk(q)[0].mean(0) for q in obs[:,:8]])
fk_replay=np.stack([fk(q)[0].mean(0) for q in a[::4,44:52]])
err=np.linalg.norm(fk_replay-mid[::4],axis=1)
def at(k):
    return dict(tick=int(k),time_s=round(ts[k],2),pad_z_mm=round(float(mid[k,2]*1000),2),red_center_z_mm=round(float(cube[k,2]*1000),2),
        red_top_mm=round(float(top[k]*1000),2),pad_minus_red_center_mm=round(float(-dz[k]*1000),2),pad_minus_red_top_mm=round(float((mid[k,2]-top[k])*1000),2),
        lowest_patch_above_top_mm=round(float((low[k]-top[k])*1000),2),xy_error_mm=round(float(xy[k]*1000),2),
        can_close=bool(orig[k]),level_only_closeable=bool(possible[k]),jaw_command_percent=round(float((a[k,43]+1)*50),2))
vals=lambda x:[round(float(k),3) for k in x]
frozen_raw=json.loads((root/'diagnostics/stack_deploy_20261031/read_cp410_joint_record22_22.json').read_bytes())['data']
assert np.allclose(obs[:,:8],frozen_raw['q']) and np.allclose(orig_action,frozen_raw['jaw'])
doc=dict(model=j['model'],iteration=410,scene=30002,lane=0,control_hz=20,recorded_rgb_hz=5,comparison=j['report'],
 original_video=dict(estimate='FK with measured seven arm angles and master gripper angle',min_nominal_pad_z_mm=float(original_mid[:,2].min()*1000),median_final_10s_pad_z_mm=float(np.median(original_mid[-50:,2])*1000),min_nominal_tcp_z_mm=float(min(fk(q)[1][2] for q in obs[:,:8])*1000),nominal_lowest_frame=int(np.argmin(original_mid[:,2]))),
 replay=dict(min_pad_z=at(int(np.argmin(mid[:,2]))),closest_xy=at(int(np.argmin(xy))),closest_3d=at(int(np.argmin(np.linalg.norm(mid-cube[:,:3],axis=1)))),strongest_jaw=at(int(np.argmax(a[:,43]))),
    max_pct_on_original_video=float((orig_action.max()+1)*50),min_contact_patch_above_red_top_mm=float((low-top).min()*1000),fit_at_recorded_height=int(orig.sum()),
    fit_when_level_with_cube=int(possible.sum()),fit_if_only_recenter_xy=int(gate(np.column_stack((cube[:,:2]-mid[:,:2],np.zeros(len(a))))).sum()),frames=len(a),
    red_contact_ticks=int(a[:,-2].sum()),held_ticks=int(a[:,-3].sum()),red_center_z_range_mm=vals([cube[:,2].min()*1000,cube[:,2].max()*1000]),min_xy_mm=float(min(xy)*1000),
    nominal_fk_error_median_max_mm=vals([np.median(err)*1000,max(err)*1000]),max_red_displacement_mm=float(np.linalg.norm(cube[:,:3]-cube[0,:3],axis=1).max()*1000)))
(out/'第410轮同局抓取高度核验.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),'utf8')
print(json.dumps(doc,ensure_ascii=False))

