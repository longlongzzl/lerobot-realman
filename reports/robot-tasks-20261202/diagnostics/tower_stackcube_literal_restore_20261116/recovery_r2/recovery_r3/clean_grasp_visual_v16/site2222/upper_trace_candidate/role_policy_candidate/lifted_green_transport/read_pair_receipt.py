from pathlib import Path
import json,hashlib
b=Path('/data4/py')
name='eval_tower_paired_learned_carry_0820_2222_20261126'
a=b/name/'artifacts'
q=b/'claude_queue'
row=next(json.loads(s) for s in (q/'queue.jsonl').read_bytes().splitlines() if json.loads(s)['id']==name)
def brief(p):
    if not p.exists():return None
    d=json.loads(p.read_bytes())
    return {k:v for k,v in d.items() if len(str(v))<1300}
print(json.dumps(dict(queue={k:v for k,v in row.items() if ('reason' in k or 'result' in k or 'fail' in k or k in ('status','exit_code','finished_at')) and len(str(v))<1300},
    result=brief(q/(name+'.result.json')),receipt=brief(a/'EVALUATION_RECEIPT.json'),native=brief(a/'NATIVE_REPORT.json'),
    teardown=brief(a/'TEARDOWN_READY.json'),files=sorted(p.name for p in a.glob('*.json')))))
