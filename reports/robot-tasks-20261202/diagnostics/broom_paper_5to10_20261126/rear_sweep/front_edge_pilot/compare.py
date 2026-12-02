from pathlib import Path
import json
import numpy as np

out = Path(__file__).resolve().parent
source = out.parents[3]/'diagnostics/stack_deploy_20261031/rear2_results_read_zz.json'
if not source.exists():
    source=out.parents[2]/'stack_deploy_20261031/rear2_results_read_zz.json'
data=json.loads(source.read_text(encoding='utf8'))['data']
ctrl, edge = data['control'], data['edge']
assert ctrl['parent']==edge['parent'] and ctrl['iteration']==edge['iteration'] and ctrl['seed']==edge['seed']
assert ctrl['steps']==edge['steps']==16*8192 and not ctrl['edge_waypoint'] and edge['edge_waypoint']
a,b=ctrl['initial'],edge['initial']
diffs={k:float(np.max(np.abs(np.asarray(a[k])-np.asarray(b[k])))) for k in ['pan','paper','brush','joints','diameter_m','diameters']}
matches=dict(max_abs_initial_difference=diffs,equal_meshes=sum(x==y for x,y in zip(a['mesh'],b['mesh'])),identical_policy_images=sum(x==y for x,y in zip(a['rgb'],b['rgb'])))
def summarize(d):
    lanes=d['lanes'];integrity=d['integrity']
    return dict(rounds=16,steps=d['steps'],main_updates=d['updates'],detector_updates=d['detector']['roi_updates_during_PPO'],episodes=len(lanes),stage=sum(l['stage'] is not None for l in lanes),early_touch=sum(l['early_touch'] for l in lanes),staged_push=sum(l['push_m']>=.002 for l in lanes),success=sum(l['success'] for l in lanes),approach_reward_steps=integrity['rear_approach_pay_lane_controls'],push_reward_steps=integrity['rear_push_pay_lane_controls'],per_episode=lanes)
result=dict(parent_iteration=1348,end_iteration=ctrl['iteration'],parent_full_sha=ctrl['parent'],seed=ctrl['seed'],paired_start_check=matches,control=summarize(ctrl),edge=summarize(edge))
(out/'COMPARISON.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps({k:v if k not in ('control','edge') else {m:n for m,n in v.items() if m!='per_episode'} for k,v in result.items()}))

