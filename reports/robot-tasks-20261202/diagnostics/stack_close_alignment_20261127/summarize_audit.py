import json
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'stack_abs_retry_home_20261111/reward_lift_v1'))
from transfer_lift_video import run
source=here/'summarize_audit_remote.py'
cmd="CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /data4/py/baseline_validation_22/venv/bin/python -B -"
try:
    result=run('2222',cmd,source,input=source.read_bytes(),stdout=subprocess.PIPE)
except subprocess.CalledProcessError as error:
    raise RuntimeError(error.stderr.decode(errors='replace')) from None
record=json.loads(result.stdout)
(here/'MATCHED_CLOSE_RESULT.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
print(json.dumps(record))
