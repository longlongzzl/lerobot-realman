from pathlib import Path
import json,time
job='eval_tower_cp0410_carry_pad_height_22_20261201_r1'
a=Path('/home/lpy/claude_exp')/job/'artifacts'
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
start=time.monotonic()
while True:
    j=next(r for r in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if r['id']==job)
    if j['status'] not in ('running','starting','queued') or time.monotonic()-start>=42:break
    time.sleep(3)
print(json.dumps(dict(status=j['status'],receipt=(a/'EVALUATION_RECEIPT.json').is_file(),geometry=(a/'geometry.npz').is_file(),scenes=json.loads((a/'REPORT.json').read_bytes())['scenes'] if (a/'REPORT.json').is_file() else [])))
