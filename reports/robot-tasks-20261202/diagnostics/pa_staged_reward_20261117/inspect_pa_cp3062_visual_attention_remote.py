import json
from pathlib import Path

R=Path('/home/lpy/claude_exp/pa_simple_grasp_102k_22_20261125_r1')
S=R.parent/'pa_home_splitclip_20261101'/'pick_anything_v11_contact_approach_20261018'
V=R.parent/'pa_cp3062_policy_rgb_22_20261126_r1'
names={
 'context':R/'context_roi_policy.py',
 'feature':R/'feature_context_policy.py',
 'base':S/'ppo_rgb_pick_anything_v1.py',
 'actor':R/'bilateral_grip_policy.py',
}
patterns=('class ROIPredictor','def forward','last_pred_bboxes','last_vis','_stack_roi_bboxes_from_obs','last_attn_logits','crop_and_resize',
          'def get_action(', 'def _feature_context_forward', 'class Context')
out={}
for k,p in names.items():
    s=p.read_text().splitlines()
    if k=='base':
        ids={n for i,l in enumerate(s) if any(k in l for k in patterns if k!='def forward') for n in range(max(0,i-4),min(len(s),i+12))}
        out[k]='\n'.join('%d %s'%(i+1,s[i]) for i in sorted(ids))
    elif k in ['context','feature']:
        out[k]='\n'.join(s)
    else:
        out[k]='\n'.join(x for x in s if 'def ' in x or 'actor' in x)
cases=json.loads((V/'artifacts/LIVE_GRID_LANES.json').read_text())['lanes']
out['live_cases']=[dict(tile=i+1,grasp=x['ever_grasp'],lift=x['ever_lift'],num_attempts=len(x['attempts']),
    attempts=[a['start_tick'] for a in x['attempts']]) for i,x in enumerate(cases)]
print(json.dumps(out))

