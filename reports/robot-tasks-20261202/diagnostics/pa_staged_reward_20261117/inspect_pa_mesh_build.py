from pathlib import Path
import json
w=Path('/data-training/zz/claude_robot_rl/out/pa_closed20_du_resume_20261201_r1')
p=next((w/'runtime').rglob('parent_v52.py'));s=p.read_text()
print(json.dumps(dict(builder=s[s.index('def _build_local_visdex_builder'):s.index('def _build_local_visdex_builder')+4000],asset=(w/'runtime/asset_cache.py').read_text()[:5000],budget={k:v for k,v in json.loads((w/'CONTRACT.json').read_text()).items() if k in ('training_steps','iterations','eval_rounds','reward_version')},jobs=json.loads((w/'ENV.json').read_text()),trainer=(w/'train.py').read_text().splitlines()[93:125])))
