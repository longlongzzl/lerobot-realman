from pathlib import Path
import json
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');w=Q.parent/'pa_grasp_fresh50m_zz_20261126_r1'
r=lambda p:json.loads(p.read_bytes()); rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()))
j=next(x for x in rows if x['id']==w.name);print('status',j['status'],r(Path(j['lease']))['status'],r(w/'BUDGET.json')['training_completed'],(Path('/proc')/'2756061').exists(),(Q/(w.name+'.result.json')).exists())
print(sorted([(e['stats']['ever_grasp'],e['training_completed']) for e in [r(p) for p in (w/'artifacts').glob('eval_*.json')]],reverse=True)[:3])
