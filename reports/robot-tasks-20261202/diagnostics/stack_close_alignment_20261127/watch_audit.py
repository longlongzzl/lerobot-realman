import json
from pathlib import Path

project=Path('/home/lpy/claude_exp_queue_20261027')
queue=project/'claude_queue'
ident='eval_stack_close_alignment_22_20261127_r1'
row=next(row for line in (queue/'queue.jsonl').read_text().splitlines() if line
         for row in [json.loads(line)] if row['id']==ident)
art=project/ident/'artifacts'
def load(path):
    return json.loads(path.read_text()) if path.is_file() else None
def tail(path):
    if not path.is_file(): return ''
    with path.open('rb') as file:
        file.seek(max(0,path.stat().st_size-3500))
        return file.read().decode(errors='replace')[-2200:]
events=tail(queue/'events.jsonl')
per_seed=[load(p) for p in sorted(art.glob('normal_*.json'))]
print(json.dumps(dict(id=ident,status=row['status'],gpu=row.get('gpu'),result=load(queue/(ident+'.result.json')),
  report=load(art/'REPORT.json'),records=per_seed,events=events,tail=tail(art/'audit.log'))))

