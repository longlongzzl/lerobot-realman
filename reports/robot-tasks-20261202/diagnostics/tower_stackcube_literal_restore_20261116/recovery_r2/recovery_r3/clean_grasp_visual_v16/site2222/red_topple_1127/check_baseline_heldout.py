"""Compare the independent replay to the official fixed seeds, before exporting any clip."""
from pathlib import Path
import hashlib
import json
import os
import subprocess

task=Path('/data4/py/codex_tower_green_postlift_stack_s1_2222_20261126_r1')
base=Path('/data4/py')
work=base/'eval_tower_red_topple_baseline_2441_heldout_2222_20261127'
recipe=json.loads((work/'recipe.json').read_bytes())
queue=base/'claude_queue/queue.jsonl'
row=next((r for r in (json.loads(line) for line in queue.open()) if r['id']==work.name),{})
art=work/'artifacts'
out=dict(status=row.get('status','staged'),gpu=row.get('gpu'),exit_code=row.get('exit_code'),
         work=str(work),iteration=recipe['iteration'],seeds=recipe['seeds'],verified=(art/'SIM_RESULT_VERIFIED.json').is_file(),
         teardown=(art/'TEARDOWN_READY.json').is_file(),receipt=(art/'EVALUATION_RECEIPT.json').is_file(),scenes=[])
report=art/'REPORT.json'
if report.is_file():
    r=json.loads(report.read_bytes())
    assert r['model']==recipe['model_digest'] and r['train_steps']==r['optimizer_updates']==0
    formal=task/('artifacts/native/evaluation_%04d.json'%recipe['iteration'])
    e=json.loads(formal.read_bytes()) if formal.is_file() else {}
    assert not e or e['model_digest']==r['model']
    for s in r['scenes']:
        seed=s['seed']
        clip=art/s['clip']
        assert hashlib.sha256(clip.read_bytes()).hexdigest()==s['clip_sha256']
        kr=('grasp3_flags','stable_lift4cm10_flags','placement10_flags','placement_end_flags')
        old=next((x for x in e.get('scenes',[]) if x['seed']==seed),None)
        flags=dict(success=s['success_flags'],end=s['original_episode_end_steps'],**{k:s['physical_quality'][k] for k in kr})
        if old:
            oldf=dict(success=old['success_flags'],end=old['original_episode_end_steps'],**{k:old['physical_quality'][k] for k in kr})
            match={k:sum(a==b for a,b in zip(v,oldf[k])) for k,v in flags.items()}
        else:match={}
        lane=s['lane']
        first=s.get('first_ticks',{})
        verified=s.get('verified_high_discount_ticks')
        out['scenes'].append(dict(seed=seed,aggregate=s['physical_quality']['placement_counts'],full=s['success'],match=match,
            quality={k:s['physical_quality'][k] for k in ('grasp3_counts','stable_lift4cm10_counts','end_held4cm_counts')},
            ordered={k:sum(t>0 for t in times) for k,times in first.items()},
            upper_discount_steps=sum(verified) if verified is not None else None,
            chosen_lane=lane,chosen_rank=s['clip_criteria'],chosen_same=all(flags[k][lane]==oldf[k][lane] for k in flags) if old else None,clip=s['clip'],sha=s['clip_sha256']))
    out['completed_seeds']=len(r['scenes'])
    def ordered(scene,i):
        ticks=[scene['first_ticks'][k][i] for k in ('red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10','carried_full20')]
        return scene['success_flags'][i] and all(ticks) and ticks==sorted(ticks)
    out['strict_ordered_success']=sum(ordered(scene,i) for scene in r['scenes'] for i in range(32))
    out['model']=r['model']
log=art/'native.log'
if log.is_file():
    with log.open('rb') as f:
        f.seek(0,2)
        f.seek(max(0,f.tell()-800))
        out['log']=f.read().decode(errors='replace')
print(json.dumps(out))
