from pathlib import Path
import json
b=Path('/data-training/zz/claude_robot_rl/out');q=b/'dispatcher_ops16';w=b/'pa_closed20_du_resume_20261201_r1'
p=next((w/'runtime').rglob('parent_v52.py'));s=p.read_text()
j=next(j for j in map(json.loads,(q/'queue.jsonl').read_text().splitlines()) if j['id']==w.name)
d=(q/'unified_dispatcher.py').read_text()
print(json.dumps(dict(roots=[l for l in s.splitlines() if 'VISDEX_URDF_ROOT' in l][:6],pid=j.get('supervisor_pid'),lease=json.loads(Path(j['lease']).read_text()),held=(w/'held_lift_reward.py').read_text(),admission=d[d.index('def admission'):d.index('def admission')+2000],geom=list(str(x) for x in (w/'runtime/pick_anything_v11_contact_approach_20261018/urdf').glob('*'))[:4])))
