import ast
import json
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'stack_abs_retry_home_20261111/reward_lift_v1'))
from transfer_lift_video import run
tower=Path(sys.argv[1])
tree=ast.parse((tower/'queue_reference_eval_1640_fixed.py').read_text(encoding='utf-8-sig'))
node=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and n.args and isinstance(n.args[0],ast.Constant) and n.args[0].value=='adapter.py')
code=ast.literal_eval(node.args[1])
status=json.loads((here.parent/'stack_episode_home_train_20261126/TRAIN_STATUS.json').read_text())
receipt={k:status[k] for k in ('id','steps','result','checkpoint')}
source=here/'bind_audit_2222_remote.py'
payload=('adapter_code='+repr(code)+'\nparent_receipt='+repr(receipt)+'\n').encode()+source.read_bytes()
try:
    outcome=run('2222','PYTHONDONTWRITEBYTECODE=1 /data4/py/baseline_validation_22/venv/bin/python -B -',
                source,input=payload,stdout=subprocess.PIPE)
except subprocess.CalledProcessError as error:
    raise RuntimeError(error.stderr.decode(errors='replace')) from None
data=json.loads(outcome.stdout)
(here/'AUDIT_2222_BOUND.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
print(json.dumps(data))
