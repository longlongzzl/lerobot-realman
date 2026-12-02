from pathlib import Path
import json
w=Path('/data-training/zz/claude_robot_rl/out/pa_cp2262_pickhome_scratch_20261201_r1')
print(json.dumps({p.name:p.read_text() for p in [w/n for n in ['train.py','pa_pick_home_mesh.py','pick_home_counter.py','pick_dense_episode.py','pick_home_budget.py','CONTRACT.json','BUDGET.json','PREFLIGHT.json']]}))
