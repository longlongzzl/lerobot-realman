from pathlib import Path
import json,statistics
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
out=q.parent/'pick_signed2_matched_3072k_eval_7009_20261202_r1'
def rows(p):
    a=[]
    if p.exists():
        for line in p.read_text().splitlines():
            try:a.append(json.loads(line))
            except ValueError:pass
    return a
job=next((j for j in rows(q/'queue.jsonl') if j['id']=='eval_'+out.name),{})
s=dict(state=job.get('status'),reason=job.get('reason'),roles={},comparison={})
def med(xs):return round(statistics.median(xs),4) if xs else None
def net(v):return v['e_at_end_rad']-v['e_at_strict_lift_rad']
all_lanes={}
for role in ('parent','A','B'):
    fs=rows(out/role/'fleet_metrics.jsonl');rr=rows(out/role/'HOME_RETURN_EVAL.jsonl')
    if not rr:continue
    d={(v['seed'],a['lane']):a for v in rr for a in v['lanes']}
    all_lanes[role]=d; held=[a for a in d.values() if a['strict_lift_end']]
    clean=[a for a in d.values() if a['uninterrupted_clear_end']]
    s['roles'][role]=dict(n=len(d),grasp=sum(r['ever']['grasp_ever'] for r in fs),failed=sum(r['ever']['verified_failed'] for r in fs),recovered=sum(r['ever']['verified_recovered'] for r in fs),lift=sum(r['counts']['strict_lift_ever'] for r in rr),held=len(held),clean=len(clean),net_closer=sum(net(v)<0 for v in clean),closer_by_020=sum(net(v)<=-.2 for v in clean),median_net=med([net(v) for v in clean]),median_end=med([v['e_at_end_rad'] for v in clean]),capped_mean_end=round(sum(min(v['e_at_end_rad'],3) if v['strict_lift_end'] else 3 for v in d.values())/len(d),4),strict_home=sum(r['counts']['strict_home_end'] for r in rr),strict_ever=sum(r['counts']['strict_home_ever'] for r in rr))
if 'B' in all_lanes:
    for role in ('A','parent'):
        a=all_lanes[role];b=all_lanes['B'];ks=a.keys()&b.keys()
        common=[k for k in ks if a[k]['uninterrupted_clear_end'] and b[k]['uninterrupted_clear_end']]
        dif=[net(b[k])-net(a[k]) for k in common]
        s['comparison'][role+'_to_B']=dict(n=len(ks),both_clean=len(common),better_motion=sum(x<0 for x in dif),median_diff_motion=med(dif),median_diff_end=med([b[k]['e_at_end_rad']-a[k]['e_at_end_rad'] for k in common]),held_gain=sum(b[k]['strict_lift_end'] and not a[k]['strict_lift_end'] for k in ks),held_loss=sum(a[k]['strict_lift_end'] and not b[k]['strict_lift_end'] for k in ks))
result=out/'HOLDOUT_RESULT.json'
if result.exists():
    d=json.loads(result.read_text());s.update(complete=True,weights=d['selection'],initial_max_physical_error=max(max(v['max_abs_deviation'].values()) for v in d['initial_state_comparison']),obs_exact=all(v['observations_exact'] for v in d['initial_state_comparison']))
if job.get('status') in ['failed','held','stopped']:
    s['logs']={str(p.relative_to(out)):p.read_text(errors='replace').splitlines()[-7:] for p in [out/'train.log']+list(out.glob('*/eval.log')) if p.exists()}
print(json.dumps(s))
