from pathlib import Path
import json
base=Path('/data4/py');job='eval_tower_centered_flight_paired_2222_20261130_r1'
w=base/job;a=w/'artifacts'
row=next(j for j in map(json.loads,(base/'claude_queue/queue.jsonl').read_bytes().splitlines()) if j['id']==job)
def obj(p):return json.loads(p.read_bytes()) if p.is_file() else {}
report=obj(a/'REPORT.json');scenes=report.get('scenes',[])
out=dict(status=row['status'],episodes_completed=32*len(scenes),gpu=row.get('gpu'),rc=row.get('exit_code'))
if scenes:
    keys=scenes[0]['paired_release_flags'].keys()
    totals={k:sum(sum(s['paired_release_flags'][k]) for s in scenes) for k in keys}
    added=[];lost=[]
    for s in scenes:
        x=s['paired_release_flags']
        for i,(old,new,safe) in enumerate(zip(x['original'],x['proposed'],x['physical_clean10'])):
            if new and not old:
                assert safe
                added.append([s['seed'],i])
            if old and not new:lost.append([s['seed'],i])
    out.update(totals=totals,added=added,lost=lost,model=report['model'])
if row['status']=='completed':
    r=obj(a/'EVALUATION_RECEIPT.json')
    assert r['passed'] and r['episodes']==256 and r['optimizer_steps']==r['training_steps']==0 and len(scenes)==8
    assert not lost and (a/'SIM_RESULT_VERIFIED.json').is_file() and (a/'TEARDOWN_READY.json').is_file()
    out['passed']=True
elif row['status'] in ('failed','held','cancelled','stopped'):
    out['log']=(a/'native.log').read_bytes()[-2600:].decode(errors='replace') if (a/'native.log').exists() else str(row.get('reason'))
print(json.dumps(out))

