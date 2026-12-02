from pathlib import Path
import base64,hashlib,json
b=Path('/data4/py');job='eval_tower_pads_trace_2222_20261201_r2';art=b/job/'artifacts'
row=next(r for r in map(json.loads,(b/'claude_queue/queue.jsonl').read_bytes().splitlines()) if r['id']==job)
out=dict(status=row['status'],files={})
if (art/'EVALUATION_RECEIPT.json').is_file():
    rec=json.loads((art/'EVALUATION_RECEIPT.json').read_bytes())
    assert rec['passed'] and rec['training_steps']==0 and rec['episodes']==96
    for p in sorted(art.glob('jaw_*.npz')):
        raw=p.read_bytes();out['files'][p.name]=dict(sha=hashlib.sha256(raw).hexdigest(),b64=base64.b64encode(raw).decode())
else:
    for log in ('native.log','supervisor.log'):
        if (art/log).is_file():
            with (art/log).open('rb') as f:f.seek(max(0,(art/log).stat().st_size-700));out[log]=f.read().decode(errors='replace')[-650:]
print(json.dumps(out))

