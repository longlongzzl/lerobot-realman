import json
from pathlib import Path
p=Path('/data4/py/codex_tower_green_postlift_red_topple_s1_2222_20261127_r1')
s=json.loads((p/'LONG_SPEC.json').read_bytes())
r=json.loads((p/'row.json').read_bytes())
print(json.dumps(dict(s_keys=list(s),row={k:r[k] for k in ('command','kind','status','priority','allowed_gpus')},special={k:v for k,v in s.items() if k in ('nonce','reward_version','current_factory_sha256','checkpoint','fresh_initializer','factory_sha256')},preflight=(p/'native_phase_preflight.py').read_text().splitlines()[:25],proof=(p/'verify_reference_ppo.py').read_text().splitlines()[:16],gate=(p/'native_reference_gate.py').read_text().splitlines()[-2:])))
