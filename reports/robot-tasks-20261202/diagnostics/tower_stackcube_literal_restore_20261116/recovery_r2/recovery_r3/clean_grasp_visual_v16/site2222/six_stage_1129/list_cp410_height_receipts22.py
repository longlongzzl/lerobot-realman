from pathlib import Path
import json
w=Path('/home/lpy/claude_exp/eval_tower_cp0410_carry_pad_height_22_20261201_r1'); a=w/'artifacts'
print(json.dumps(dict(files=[p.name for p in a.iterdir()],root=[p.name for p in w.iterdir() if 'RECEIPT' in p.name or 'RESULT' in p.name],native=json.loads((a/'NATIVE_REPORT.json').read_bytes())['training_steps'],sim=json.loads((a/'SIM_RESULT_VERIFIED.json').read_bytes()),log=(a/'native.log').read_bytes()[-185:].decode(errors='replace'))))
