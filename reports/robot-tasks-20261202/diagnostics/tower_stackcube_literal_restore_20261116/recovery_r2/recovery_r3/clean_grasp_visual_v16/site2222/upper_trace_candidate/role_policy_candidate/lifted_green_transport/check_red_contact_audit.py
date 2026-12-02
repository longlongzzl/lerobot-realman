from pathlib import Path
import hashlib,json
base=Path('/data4/py')
job='eval_tower_green_red_contact_0820_2222_20261127'
art=base/job/'artifacts'
row=next((json.loads(s) for s in (base/'claude_queue/queue.jsonl').read_bytes().splitlines() if json.loads(s)['id']==job),{})
out=dict(status=row.get('status'),reason=row.get('reason'),gpu=row.get('gpu'),rc=row.get('exit_code'))
if (art/'REPORT.json').is_file():
    out['completed_seeds']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
if out['status']=='completed':
    receipt=json.loads((art/'EVALUATION_RECEIPT.json').read_bytes())
    assert receipt['passed'] and receipt['training_steps']==receipt['optimizer_steps']==0 and receipt['episodes']==256
    led=json.loads((art/'RED_SUPPORT_AUDIT.json').read_bytes())
    assert led['seed']==30007 and led['lane']==24 and led['ticks']==173 and len(led['rows'])==300
    out.update(seed=led['seed'],lane=led['lane'],matched=led['target_trace_max_error'],sha=hashlib.sha256((art/'RED_SUPPORT_AUDIT.json').read_bytes()).hexdigest())
    out['rows']=[r for r in led['rows'] if r['t'] in (173,174,209,210,211,212,213,215,226,242,259,270,282,294,295,299,300)]
    import math
    for r in out['rows']:
        r['red_blue_xy_mm']=1000*math.dist(r['red_pos'][:2],r['blue_pos'][:2])
    out['max_red_tilt_after_lift']=max(r['red_deg'] for r in led['rows'][172:])
elif out['status'] in ('failed','stopped','cancelled'):
    log=art/'native.log'
    if log.is_file():
        with log.open('rb') as f:
            f.seek(0,2);f.seek(max(0,f.tell()-2200));out['tail']=f.read().decode(errors='replace')
print(json.dumps(out))
