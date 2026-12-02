from pathlib import Path
import json,hashlib
base=Path('/data4/py')
w=base/'codex_tower_green_postlift_red_topple_s1_2222_20261127_r1'
row=json.loads((w/'row.json').read_bytes())
s=json.loads((w/'LONG_SPEC.json').read_bytes())
names=[p.name for p in base.iterdir() if 'tower' in p.name.lower() and (p.is_symlink() or any(x in p.name.lower() for x in ('current','active','default','selected')))]
pins=s['payload_pins']
print(json.dumps(dict(entries=names,id=s['id'],reward=s['reward_version'],python=row['command'][0],command=row['command'],ppo=s.get('ppo_reference'),pinned=len(pins),files={n:[hashlib.sha256((w/n).read_bytes()).hexdigest(),pins.get(n)] for n in ('literal_two_placements.py','green_carry_training.py','reference/working_stack_training.py','TRAIN_ENV.json','TRAIN_CONFIG.json','full_training_bridge.py')},eval=[p.name for p in (w/'artifacts/native').glob('evaluation_*2441*')],loader=[l for l in (w/'long_entry.py').read_text().splitlines() if 'import' in l and ('training' in l or 'bridge' in l)])))
