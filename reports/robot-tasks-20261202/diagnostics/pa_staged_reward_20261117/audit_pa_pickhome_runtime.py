from pathlib import Path
import json,hashlib
w=Path('/home/lpy/claude_exp/pa_cp2262_pickhome_scratch_20261201_r1')
a=w/'artifacts'
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins=json.loads((w/'INPUT_PINS.json').read_text())
names=['home_task.py','held_lift_reward.py','pa_pick_home_mesh.py','pick_home_counter.py','pick_dense_episode.py','pick_home_budget.py','train.py']
print(json.dumps(dict(actual_hash={n:h(w/n) for n in names},matches=all(pins[n]==h(w/n) for n in names),reward_check=json.loads((a/'SIMPLE_REWARD_BINDING.json').read_text()),closed_reset=json.loads((a/'RESET.json').read_text())['closed_lanes'],eval_traces=[p.name for p in a.glob('trace*.pt')],init=json.loads((a/'INITIALIZATION.json').read_text()))))
