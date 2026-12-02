from pathlib import Path
import json

base=Path('/data4/py')
work=base/'diag_tower_release_role_memory_1640_2222_20261126'
art=work/'artifacts'
with (base/'claude_queue/queue.jsonl').open() as stream:
    job=next((r for r in map(json.loads,stream) if r['id']==work.name),{})
out=dict(status=job.get('status','occupied'),gpu=job.get('gpu'),rc=job.get('exit_code'))
if (art/'MEMORY_RESULT.json').is_file():
    out['measure']=json.loads((art/'MEMORY_RESULT.json').read_bytes())
if out['status']=='failed':
    with (art/'native.log').open('rb') as stream:
        stream.seek(0,2);stream.seek(max(0,stream.tell()-2100));out['log']=stream.read().decode(errors='replace')
print(json.dumps(out))
