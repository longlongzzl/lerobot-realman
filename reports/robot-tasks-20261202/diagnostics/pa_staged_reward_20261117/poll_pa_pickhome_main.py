from pathlib import Path
import json
w=Path('/home/lpy/claude_exp/pa_cp2262_pickhome_scratch_20261201_r1');q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
a=w/'artifacts';read=lambda p:json.loads(p.read_text())
j=next(j for j in map(json.loads,(q/'queue.jsonl').read_text().splitlines()) if j['id']==w.name)
h=read(a/'HEALTH.json') if (a/'HEALTH.json').exists() else {}
ev=[read(p) for p in sorted(a.glob('eval_*.json'))[-1:]]
print(json.dumps(dict(id=j['id'],host='22',gpu=j.get('gpu'),status=j['status'],reason=j.get('reason'),budget=read(w/'BUDGET.json'),init=read(a/'INITIALIZATION.json') if (a/'INITIALIZATION.json').exists() else None,health={k:h.get(k) for k in ('iteration','training_completed','actor_updates','physical_carry_frames','home_end','near_15mm_frames','table_frames')},eval=[dict(steps=e['training_completed'],stats=e['stats']) for e in ev],tail=(w/'train.log').read_text(errors='ignore')[-1400:] if (w/'train.log').exists() else None,fail=read(a/'FAILURE.json') if (a/'FAILURE.json').exists() else None)))
