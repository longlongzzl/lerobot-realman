"""Verify the two saved endpoint evaluations and tabulate paired outcomes."""
import json
from pathlib import Path

out=Path(__file__).resolve().parent
project=out.parents[3]
source=project/'diagnostics/stack_deploy_20261031/safe_route_v2_results_zz.json'
receipt=json.loads(source.read_text(encoding='utf-8-sig'))
assert receipt['rc']==0
arms=receipt['data']
seeds=[965127,965128,965129,965130]
def summarize(lanes):
    return dict(episodes=len(lanes),early_touch=sum(l['early_touch'] for l in lanes),
                no_contact=sum(l['first_touch'] is None for l in lanes),
                clean_stage=sum(l['stage'] is not None and not l['early_touch'] for l in lanes),
                any_stage=sum(l['stage'] is not None for l in lanes),
                post_stage_push=sum(l['stage'] is not None and l['push_m']>=.002 for l in lanes),
                success=sum(l['success'] for l in lanes),fail=sum(l['fail'] for l in lanes),
                timeout=sum(not(l['success'] or l['fail']) for l in lanes))
result=dict(parent_iteration=1348,iteration=1476,seeds=seeds,arms={},paired_batches=[])
for arm,d in arms.items():
    assert d['parent']=='2798a6b9882e162863596a80884abe94200c524828604aed63e5ac382284d5c4'
    assert d['seeds']==seeds and d['iteration']==1476 and d['edge_waypoint'] and d['steps']==1048576
    assert d['plan']['route_metric']==d['metric']==arm and d['plan']['first_unstaged_broom_touch_cost']==5
    assert d['restore']['model'] and d['restore']['main_adam'] and d['detector']['roi_updates_during_PPO']==0
    assert d['budget']['completed'].keys()=={str(i) for i in range(1349,1477)}
    assert d['updates']==sum(d['budget']['completed'].values())
    lanes=d['lanes']
    assert len(lanes)==32 and len({(l['seed'],l['lane']) for l in lanes})==32
    for l in lanes:
        assert l['done'] and (l['success'] or l['fail'] or l['step']==500)
        assert l['charged_steps']==([l['first_touch']] if l['early_touch'] else [])
    result['arms'][arm]=dict(steps=d['steps'],PPO_updates=d['updates'],zero_update_rounds=sum(x==0 for x in d['budget']['completed'].values()),
          model_sha256=d['checkpoint'],final=summarize(lanes),batches=[summarize(b['lanes']) for b in d['batches']],
          training_contacts_charged=d['integrity']['early_broom_contact_cost_lane_controls'],training_paid_push_steps=d['integrity']['rear_push_pay_lane_controls'])
pairs=[]
all_matches=[]
for a,b in zip(arms['straight_path']['batches'],arms['safe_path']['batches']):
    assert a['seed']==b['seed']
    matches={k:[x==y for x,y in zip(a['initial'][k],b['initial'][k])] for k in a['initial']}
    assert len(matches['rgb'])==8 and len(matches['mesh'])==8
    paired=[all(v[i] for v in matches.values()) for i in range(8)]
    all_matches.extend(paired)
    result['paired_batches'].append(dict(seed=a['seed'],matching_starts=sum(paired),field_matches={k:sum(v) for k,v in matches.items()}))
    for i,(x,y) in enumerate(zip(a['lanes'],b['lanes'])):
        pairs.append(dict(seed=a['seed'],lane=i,matched_start=paired[i],straight=x,safe=y))
result['matching_starts']=sum(all_matches)
result['checkpoint_chains']={arm:d['segments'] for arm,d in arms.items()}
result['per_episode']=pairs
p=out/'PPO_COMPARISON.json';tmp=p.with_suffix('.tmp')
tmp.write_text(json.dumps(result,indent=2),encoding='utf8');tmp.replace(p)
print(json.dumps({k:v for k,v in result.items() if k!='per_episode'}))

