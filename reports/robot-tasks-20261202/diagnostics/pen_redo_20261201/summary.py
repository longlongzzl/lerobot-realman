from pathlib import Path
import json,hashlib
import numpy as np
from analyze import d,records

def read(path):
    return json.loads(path.read_text(encoding='utf8'))
all_reviews=read(d/'review.json')
validation=read(d/'correction_validation.json')
parent={}
for k in ('ppo','reference_arm','reference_jaw','reference'):
    z=all_reviews[k]
    parent[k]={'n':z['N'],'counts':z['counts'],'largest_closure_command_each_scene_pct':z['metrics']['max_command_pct'],'mean_no_contact_tracking_error_pp':z['metrics']['free_command_track_mae_pp']}
corrected={k:dict(n=v['eligible'],native_clean=v['counts']['training_clean_first'],external_clean=v['counts']['clean_first'],same_trajectory=v['unchanged']) for k,v in validation.items()}
ref=validation['reference']
corrected['reference'].update(pre_correction_native_clean=parent['reference']['counts']['training_clean_first'],
    full_discounted_return_preferred_to_reference_arm_and_ppo_jaw_before=sum(x>0 for x in ref['per_lane_return_over_ppo_jaw_before']),
    full_discounted_return_preferred_to_reference_arm_and_ppo_jaw_after=sum(x>0 for x in ref['per_lane_return_over_ppo_jaw_after']))
support=read(d/'support/SUPPORT.json')['groups']
support=[dict(t=t,arm_gain=g,n=32,clean_first=sum(v['clean'] for v in support if v['source_tick']==t and v['arm_gain']==g),clean_stable=sum(v['clean_stable'] for v in support if v['source_tick']==t and v['arm_gain']==g)) for t in (174,183) for g in (1,.15)]
branches={}
for rev in ('r1','r2','r3'):
    path=d/('pen_redo_grasp_20261201_'+rev)
    if (path/'learning_outcome.json').exists():
        b=read(path/'learning_outcome.json');branches[rev]=b
        if (path/'FAILURE.json').exists():b['failure']=read(path/'FAILURE.json')['error']
        if (path/'checkpoint.json').exists():b['checkpoint']=read(path/'checkpoint.json')
        if (path/'kl_by_action.jsonl').exists():
            klrows=[json.loads(line) for line in (path/'kl_by_action.jsonl').read_text().splitlines()]
            stops=[r for r in klrows if r['sampled']>r['threshold']]
            b['logged_minibatch_stops']=len(stops)
            if stops:b['stopped_minibatch_analytic_KL_median']={'jaw':float(np.median([r['analytic'][7] for r in stops])),'arm_sum':float(np.median([sum(r['analytic'][:7]) for r in stops]))}
if 'r1' in branches:
    k='weights_eval_8210688_26120111';branches['r1']['last_checkpoint_independent_eval']=all_reviews[k]['counts']
files={}
for f in [*d.glob('*.mp4'),d/'review.json',d/'correction_validation.json',d/'first_update_KL.json']:
    files[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
report=dict(scope='Native PhysX simulator; ground-truth image bounding masks, ordinary reset unless specifically labelled; zero teacher actions in PPO rollouts. Reference controllers, warm starts and stochastic probes are distinct.',paired_seed=237011,baseline=parent,reward_correction=corrected,noise_probe=support,first_update_KL=read(d/'first_update_KL.json'),learning=branches,files_sha256=files)
if (d/'matched_learning.json').is_file():
    report['matched_learning']=read(d/'matched_learning.json')
(d/'learning_outcome.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
print(list(branches),corrected)
