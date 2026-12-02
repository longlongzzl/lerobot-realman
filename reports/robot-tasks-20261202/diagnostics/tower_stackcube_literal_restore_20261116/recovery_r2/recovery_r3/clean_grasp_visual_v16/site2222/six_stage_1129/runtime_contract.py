import json
from pathlib import Path
root=Path('/data4/py/codex_tower_green_postlift_red_topple_s1_2222_20261127_r1')
manifest=json.loads((root/'SOURCE_SHA256.json').read_bytes())
keywords=('cpu_recipe','factory_sha','CPU_READY',"'repair'","'carry'","'handoff'","'phase'","'transport'","_r_v44","last_pair_rewards","qualified_carry","upper_carry","library_reward_active","geometry_helper_provenance")
out={}
for f in manifest:
    if not f.endswith('.py') or f.startswith('reference/') or f.startswith('inputs/'):continue
    ls=[line.strip()[:310] for line in (root/f).read_text().splitlines() if any(k in line for k in keywords)]
    if ls:out[f]=ls[:16]
print(json.dumps(out))
