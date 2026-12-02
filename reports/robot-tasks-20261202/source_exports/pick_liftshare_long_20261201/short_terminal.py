from pathlib import Path
import json,statistics
b=Path('/myhome/lpy/claude_exp_queue_20261027')
r=b/'pick_home_liftshare_7009_20261201_r1'
def rows(name):return [json.loads(l) for l in (r/name).read_text().splitlines() if l.endswith('}')]
fm=rows('fleet_metrics.jsonl')[-3:];gr=rows('HOME_RETURN_EVAL.jsonl')[-3:]
assert [v['seed'] for v in fm]==[20261010,941214,941216]
out=[]
for f,g in zip(fm,gr):
 assert g['seed']==f['seed']
 d=[l['e_at_end_rad']-l['e_at_strict_lift_rad'] for l in g['lanes'] if l['uninterrupted_clear_end'] and l['e_at_strict_lift_rad'] is not None]
 out.append(dict(seed=f['seed'],n=f['n'],grasp=f['ever']['grasp_ever'],held_nominal=f['at_end']['current_lift_hold'],failed=f['ever']['verified_failed'],opened=f['ever']['verified_opened'],recovered=f['ever']['verified_recovered'],strict_home=g['counts']['strict_home_end'],physical_held=g['counts']['strict_lift_end'],continuous=len(d),closer=sum(v<0 for v in d),med=statistics.median(d) if d else None))
print(json.dumps(out))