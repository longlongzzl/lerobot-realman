from pathlib import Path
import json
b=Path('/home/lpy/claude_exp');job='eval_tower_cp0410_carry_pad_height_22_20261201_r1'
w=b/job
a=w/'artifacts'
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
j=next(x for x in rows if x['id']==job)
f=a/'native.log'
def tail(f):
    if not f.is_file():return ''
    with f.open('rb') as h:h.seek(max(0,f.stat().st_size-420));return h.read().decode(errors='replace')[-330:]
print(json.dumps(dict(status=j['status'],gpu=j.get('gpu'),reason=j.get('hold_reason') or j.get('reason'),receipt=(a/'EVALUATION_RECEIPT.json').is_file(),geometry=(a/'geometry.npz').is_file(),native=tail(f),sup=tail(a/'supervisor.log'),scenes=json.loads((a/'REPORT.json').read_bytes())['scenes'] if (a/'REPORT.json').is_file() else [])))
