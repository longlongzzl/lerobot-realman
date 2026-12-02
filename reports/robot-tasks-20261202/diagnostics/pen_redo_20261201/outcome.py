from pathlib import Path
import json
import sys
import numpy as np
from analyze import d, records

rev=sys.argv[1] if len(sys.argv)>1 else 'r1'
job=d/('pen_redo_grasp_20261201_'+rev)
if not (job/'history.jsonl').exists():sys.exit()
lines=lambda f:[json.loads(x) for x in (job/f).read_text().splitlines() if x.strip()]
history=lines('history.jsonl')
starts=lines('by_start.jsonl')
base=json.loads((job/'RESUMED.json').read_text())
summary=json.loads((d/'review.json').read_text())
success=json.loads((job/'COMPLETED.json').read_text()) if (job/'COMPLETED.json').exists() else {}
updates=np.diff([base['updates']]+[row['updates'] for row in history])
s=np.array([x['rows'] for x in starts]).sum(0)
assert s[:,0].sum()==sum(x['transitions'] for x in history)
assert s[:,2].sum()==sum(x['held_ticks'] for x in history)
allsets=[]
results={}
for f in sorted(job.glob('eval_*.npz')):
    val=summary[job.name+'_'+f.stem]
    results[f.stem]=val['counts']
    if f.name.startswith('eval_8259840_'):
        allsets.extend(val['rows'])
pair={}
pre=job/'eval_8194304_26120111.npz'
post=job/'eval_8259840_26120111.npz'
if pre.exists() and post.exists():
    a,b=records(pre),records(post)
    pair={k:bool(np.array_equal(a[k],b[k])) for k in ('initial_rgb','initial_holder','initial_q','initial_pen','initial_state')}
    assert all(pair.values())
fields=['frames','ready','native_held','native_clean_and_held','more_than_80pct_closed','native_held_tip_over_25mm']
groups=['ordinary','mid','aligned_open','aligned_partial']
out=dict(completed=success,base_reference=base['model'],steps=history[-1]['steps']-base['steps'],updates=int(updates.sum()),each_round_updates=updates.tolist(),max_possible_updates=128*len(history),training_start_groups={k:dict(zip(fields,map(int,v))) for k,v in zip(groups,s)},by_evaluation=results,matched_same_seed=pair,ordinary_final_n=len(allsets),ordinary_final_counts={k:int(sum(x[k] for x in allsets)) for k in ['any_held','clean_first','clean_retained','retained_sequence','open_le10pct_before15','contact','close_ready']})
out['ordinary_final_counts']['open_approach_then_clean_lift_held_at_end']=sum(int(r['open_le10pct_before15'] and r['retained_sequence'] and r['native_end_held']) for r in allsets)
if rev=='r1':
    out['training_start_groups']={'ordinary':dict(zip(fields,map(int,s[0]))),'all_curriculum_starts':dict(zip(fields,map(int,s[1:].sum(0))))}
    out['group_note']='Native subset masks iterate by lane order. This branch checked untouched natural lanes but did not verify which curriculum pose was assigned to each selected lane.'
(job/'learning_outcome.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k not in ('by_evaluation','completed','base_reference')}))
