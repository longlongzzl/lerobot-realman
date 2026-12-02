import base64
import json
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,r'D:\codex_project\机器人\diagnostics\stack_abs_retry_home_20261111\reward_lift_v1')
from transfer_lift_video import run

setup=here/'stage_audit_remote.py'
data=base64.b64encode((here/'audit_native.py').read_bytes())
program=b"EVAL_CODE = "+repr(data).encode()+b"\n"+setup.read_bytes()
compile(program,str(setup),'exec')
try:
    output=run('22','PYTHONDONTWRITEBYTECODE=1 /home/lpy/baseline_validation_22/venv/bin/python -B -',
               setup,input=program,stdout=subprocess.PIPE)
except subprocess.CalledProcessError as error:
    raise RuntimeError(error.stderr.decode('utf-8','replace')) from None
row=json.loads(output.stdout)
(here/'AUDIT_REGISTERED.json').write_text(json.dumps(row,indent=2)+'\n',encoding='utf-8')
print(json.dumps(row))

