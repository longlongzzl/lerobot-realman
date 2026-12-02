"""CPU-only reward regression on immutable native rollouts, with no optimizer or simulation."""
import json
from pathlib import Path
import numpy as np
import torch
from home_dense import task_reward

ROOT=Path('/data4/py')
def score(job, sha, kind):
    out=ROOT/job/'artifacts/stages'
    assert json.loads((out/'result.json').read_text())['checkpoint_sha256']==sha
    with np.load(out/'trace.npz',allow_pickle=False) as z:
        f=z['fields'].tolist()
        a=torch.from_numpy(z['data'].transpose(0,2,1,3).copy()).reshape(-1,300,len(f))
    def c(k): return a[:,:,f.index(k)]
    s=c('remote_scale')
    zero=torch.zeros_like(s)
    bad=c('bad_contact')>.5
    left=c('finger_left_n')>.05
    right=c('finger_right_n')>.05
    pair=left & right & ~bad
    cnt=torch.zeros_like(pair,dtype=torch.long)
    for i in range(300):
        cnt[:,i]=torch.where(pair[:,i],(cnt[:,i-1] if i else 0)+1,0)
    # Only phase 0/1 is checked. Dock geometry is not used on these frames.
    # With no finger contact, omitting other hand contact gives an upper bound.
    x=dict(scale=s,span=c('span_m'),mid_long=c('along_long_m')+.034*s,mid_width=c('across_m'),
           mid_up=c('above_grip_m')+.012*s,jaw_align=c('jaw_alignment'),height=c('remote_height_m'),
           object_table=c('remote_table_force_n'),remote_weight_n=c('remote_weight_n'),hand=left|right,
           one_side=left|right,bad=bad,dock_scale=torch.ones_like(s),throat_x=zero,throat_y=zero,
           up=zero,width_align=zero,depth=zero)
    st=dict(pair=pair,hold_steps=cnt,phase=c('phase'),seated=zero.bool(),stable_steps=zero,success=zero.bool())
    r=task_reward(x,st)/17
    assert r.isfinite().all()
    if kind=='hover':
        assert not (left|right).any() and not c('phase').any()
        assert r.max()<0
        mask=c('reach_m')<.060
        return dict(all_frames=r.numel(),noncontact_max=float(r.max()),near_frames=int(mask.sum()),
                    previous_near_median=float(c('reward')[mask].median()),corrected_near_median=float(r[mask].median()))
    from side_grip import side_grip_quality
    ratio=x['object_table']/x['remote_weight_n']
    mask=(c('phase')==1)&(cnt>=3)
    good=mask&(side_grip_quality(x)>=.5)&(ratio<=1.5)
    press=mask&(ratio>5)
    assert good.any() and press.any() and r[good].min()>0 and r[press].max()<0
    return dict(valid_side_frames=int(good.sum()),valid_side_min=float(r[good].min()),valid_side_median=float(r[good].median()),
                pressing_frames=int(press.sum()),pressing_max=float(r[press].max()))

if __name__=='__main__':
    report=dict(hover=score('remote_dock_home_white5_1048576_video_20261202','8239800af691d93f8ca09d017d2b4bb00c527d021517b2253c7eed87f8b5d0fd','hover'),
                contact=score('remote_dock_home_band_393216_eval_20261201','37548c1b2a814b610edfb27e219b8d6904331805f5019f692732509006c11207','contact'))
    Path('NATIVE_REWARD_REPLAY.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
