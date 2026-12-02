from pathlib import Path
import json
art=Path('/data4/py/eval_tower_sixstage_reward_readback_2222_20261129_r3/artifacts')
n=art/'native.log'
with n.open('rb') as f:
    f.seek(0,2);f.seek(max(0,f.tell()-680))
    print(json.dumps(dict(last=f.read().decode(errors='replace'),scenes=len(json.loads((art/'REPORT.json').read_bytes())['scenes']) if (art/'REPORT.json').exists() else 0)))
