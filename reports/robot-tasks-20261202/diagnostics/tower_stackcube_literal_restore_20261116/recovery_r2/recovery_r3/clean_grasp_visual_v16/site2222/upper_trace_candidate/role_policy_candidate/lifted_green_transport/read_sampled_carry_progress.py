"""Check the current frozen sampling job and its last completed natural scene."""
import json
from pathlib import Path

base=Path('/data4/py')
work=base/'diag_tower_sample_green_postlift_2441_2222_20261126'
rows=(base/'claude_queue/queue.jsonl').read_bytes().splitlines()
row=next(r for line in rows if (r:=json.loads(line))['id']==work.name)
art=work/'artifacts'
out={k:row.get(k) for k in ('status','gpu','pid','worker_pid','started_at','reason','exit_code')}
report=art/'REPORT.json'
out['scenes']=len(json.loads(report.read_bytes())['scenes']) if report.exists() else 0
for name in ('supervisor.log','native.log'):
    f=art/name
    if f.is_file():
        with f.open('rb') as stream:
            stream.seek(0,2)
            size=stream.tell()
            stream.seek(max(0,size-600))
            out[name]=stream.read().decode(errors='replace')
print(json.dumps(out))
