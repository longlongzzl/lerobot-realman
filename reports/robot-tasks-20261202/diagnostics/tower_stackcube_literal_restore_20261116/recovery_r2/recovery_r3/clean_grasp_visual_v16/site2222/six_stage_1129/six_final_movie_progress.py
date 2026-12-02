from pathlib import Path
import json,time
b=Path('/data4/py');q=b/'claude_queue';job='eval_tower_sixstage_ppo_final_movie_2222_20261201_r1';w=b/job;a=w/'artifacts'
r=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']==job)
receipt=a/'EVALUATION_RECEIPT.json'
def tail(p):
    if not p.is_file():return ''
    with p.open('rb') as f:f.seek(max(0,p.stat().st_size-900));return f.read().decode(errors='replace')[-800:]
print(json.dumps(dict(status=r['status'],rc=r.get('exit_code'),reason=r.get('reason'),receipt=receipt.is_file(),seconds_since_last_start=round(time.time()-float((q/'last_gpu_start').read_text())),native=tail(a/'native.log'),supervisor=tail(a/'supervisor.log'),media=[p.name for p in a.glob('*.mp4')])))
