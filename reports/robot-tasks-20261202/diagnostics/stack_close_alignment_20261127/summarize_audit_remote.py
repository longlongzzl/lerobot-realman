import hashlib
import json
from pathlib import Path

import numpy as np

root=Path('/data4/py/eval_stack_close_alignment_2222_20261127_r1')
art=root/'artifacts'
row=json.loads((root/'AUDIT_SPEC.json').read_text())
report=json.loads((art/'REPORT.json').read_text())
assert report['passed'] and report['optimizer_steps']==report['training_steps']==0
assert report['checkpoint_sha256']==row['checkpoint_sha256']==hashlib.sha256((root/'input_checkpoint.pt').read_bytes()).hexdigest()
stats=[]
for seed in row['seeds']:
    group=[x for x in report['records'] if x['seed']==seed and x['mode']=='normal']
    by={x['condition']:x for x in group}
    assert by['policy']['physical_start_sha256']==by['close_once']['physical_start_sha256']
    with np.load(art/('normal_%d_policy.npz'%seed)) as a,np.load(art/('normal_%d_close_once.npz'%seed)) as b:
        fields=a['fields'].tolist()
        assert fields==b['fields'].tolist()
        baseline=a['values']
        forced=b['values']
    def f(x,key):
        return x[:,:,fields.index(key)]
    def count(x):
        return int(x.any(0).sum())
    activation=f(forced,'override')>.5
    trigger_idxs=np.where(activation.any(0))[0]
    first=np.argmax(activation,axis=0)[trigger_idxs]
    precontact_error=f(baseline,'tcp_distance_m')[first,trigger_idxs]*1000
    if len(trigger_idxs):
        baseline_controls=baseline[first,trigger_idxs]
        forced_controls=forced[first,trigger_idxs]
        assert np.allclose(baseline_controls[:,fields.index('pad_distance_m')],
                           forced_controls[:,fields.index('pad_distance_m')],atol=.0005,rtol=0)
    pair=f(forced,'bilateral')>.5
    base_pair=f(baseline,'bilateral')>.5
    stable=lambda x:x[0:-4]&x[1:-3]&x[2:-2]&x[3:-1]&x[4:]
    force_any_n=np.maximum(f(forced,'left_force_n'),f(forced,'right_force_n'))
    baseline_force_n=np.maximum(f(baseline,'left_force_n'),f(baseline,'right_force_n'))
    stats.append(dict(seed=seed,matched_start=True,episodes=32,overridden_episodes=len(trigger_idxs),
                 eligible_in_baseline=by['policy']['episodes_in_grasp_region'],
                 trigger_tcp_distance_median_mm=float(np.median(precontact_error)) if len(precontact_error) else None,
                 baseline_finger_contacts=count(baseline_force_n>=.05),
                 forced_finger_contacts=count(force_any_n>=.05),
                 baseline_stable_grasps=count(stable(base_pair)),forced_stable_grasps=count(stable(pair)),
                 baseline_stable_lift=by['policy']['bilateral_lift_10'],forced_stable_lift=by['close_once']['bilateral_lift_10']))
print(json.dumps(dict(checkpoint_sha256=report['checkpoint_sha256'],optimizer_steps=0,
                      compared_episode_pairs=64,rows=stats)))
