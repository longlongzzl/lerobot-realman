from pathlib import Path
import json
p=Path('/data4/py/codex_tower_green_postlift_stack_s1_2222_20261126_r1')
print(json.dumps({'bridge':(p/'full_training_bridge.py').read_text().splitlines()[125:215],'gates':{n:[l for l in (p/n).read_text().splitlines() if 'full_training_bridge' in l] for n in ('native_phase_preflight.py','verify_reference_ppo.py','long_entry.py','action_domain_training_bridge.py')}}))
