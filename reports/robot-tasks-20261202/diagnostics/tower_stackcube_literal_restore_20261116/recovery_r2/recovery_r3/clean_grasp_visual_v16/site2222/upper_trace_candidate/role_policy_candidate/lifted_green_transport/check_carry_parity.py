"""Report live validation counters and prove both the qualified and release branches ran."""
from pathlib import Path
import json

base=Path('/data4/py')
job='diag_tower_lifted_transport_parity_1640_2222_20261126'
art=base/job/'artifacts'
with (base/'claude_queue/queue.jsonl').open() as file:
    state=next(x for x in map(json.loads,file) if x['id']==job)
out={k:state.get(k) for k in ('status','gpu','exit_code')}
if (art/'REPORT.json').is_file():
    rep=json.loads((art/'REPORT.json').read_bytes())
    assert rep['training_steps']==rep['optimizer_steps']==0
    rows=rep['scenes']
    keys=('active','transport','original','top_pose','joint_good','unexpected_changes')
    out.update(scenes=len(rows),counts=dict(zip(keys,map(sum,zip(*(x['parity_counts'] for x in rows))))),
               max_abs_error=max(x['max_abs_error'] for x in rows))
    if state['status']=='completed':
        assert len(rows)==4 and out['counts']['transport']>0 and out['counts']['top_pose']>0 and out['counts']['joint_good']>0
        assert out['counts']['unexpected_changes']==0 and out['max_abs_error']<2e-6 and state['exit_code']==0
        previous=base/'diag_tower_natural_green_release_1640_2222_20261126/artifacts/REPORT.json'
        original=json.loads(previous.read_bytes())
        assert rep['model']==original['model'] and (art/'TEARDOWN_READY.json').is_file()
        ref={(x['seed'],x['assist']):x for x in original['scenes']}
        out.update(same_initial_rgb=sum(a==b for x in rows for a,b in zip(x['initial_rgb'],ref[x['seed'],x['assist']]['initial_rgb'])),
                   same_first_events=sum(a==b for x in rows for a,b in zip(x['first'],ref[x['seed'],x['assist']]['first'])),episodes=128)
if state['status'] in ('failed','stopped','cancelled'):
    for n in ('supervisor.log','native.log'):
        f=art/n
        if f.is_file():
            with f.open('rb') as fd:
                fd.seek(0,2);fd.seek(max(0,fd.tell()-2800));out[n]=fd.read().decode(errors='replace')
print(json.dumps(out))
