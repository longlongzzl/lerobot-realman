from pathlib import Path
import json
b=Path('/data4/py')
w=b/'codex_tower_open_plateau_ppo_s1_2222_20261130_r2';n=w/'artifacts/native'
e=json.loads((n/'evaluation_2441.json').read_bytes());s=e['scenes'][0]
print(json.dumps(dict(e=list(e),s=list(s),seed=s['seed'],meta={k:str(v)[:140] for k,v in s.items() if 'clip' in k or 'video' in k},media=[str(p.relative_to(w)) for p in w.rglob('*.mp4')][-20:],replays=[p.name for p in b.iterdir() if 'tower' in p.name and 'ppo' in p.name and ('eval' in p.name or 'replay' in p.name)],art=[p.name for p in (w/'artifacts').iterdir()])))
