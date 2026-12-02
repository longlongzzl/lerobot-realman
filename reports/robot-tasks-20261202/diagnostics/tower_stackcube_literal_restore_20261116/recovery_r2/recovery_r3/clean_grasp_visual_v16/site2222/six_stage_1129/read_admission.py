from pathlib import Path
import json,subprocess,time
q=Path('/data4/py/claude_queue')
rows=[json.loads(x) for x in (q/'queue.jsonl').read_bytes().splitlines()]
name='eval_tower_sixstage_reward_readback_2222_20261129'
r=next(x for x in rows if x['id']==name)
print(json.dumps(dict(state={k:r.get(k) for k in ('status','hold_reason','preferred_gpu','gpu','priority','last_reason')},
 waiting=[x['id'] for x in rows if x['status']=='queued' and x.get('preferred_gpu')==1][-8:],
 running=[x['id'] for x in rows if x['status']=='running' and x.get('gpu')==1],
 GPU1=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip(),
 logs=[(p.name,round(time.time()-p.stat().st_mtime)) for p in q.glob('*dispatch*.log')][:8])))
