from pathlib import Path
import json
from install_holdout import prepare, run

r=Path(__file__).resolve().parent
spec=json.loads((r/'SPEC.json').read_text())
out=r/'paired'
if not (out/'HOLDOUT_PLAN.json').exists():
    prepare(Path(spec['training_a']), Path(spec['training_b']), out)
run(out)
assert (out/'HOLDOUT_RESULT.json').is_file()
print('PICK_LIFTSHARE_HOLDOUT_COMPLETE',flush=True)

