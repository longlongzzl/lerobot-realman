"""Submit the prepared continuation through the original 7009 execution queue."""
import json
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"stack_abs_retry_home_20261111/reward_lift_v1"))
from transfer_lift_video import run

source=here/"stage_resume_remote.py"
payload=(b"ADAPTER="+repr((here/"adapt_resume_source.py").read_bytes()).encode()+b"\n"
        +b"RESUME_STATE="+repr((here/"resume_state.py").read_bytes()).encode()+b"\n"+source.read_bytes())
try:
    result=run("7009","PYTHONDONTWRITEBYTECODE=1 /myhome/lpy/baseline_suite/venv/bin/python -B -",source,
               input=payload,stdout=subprocess.PIPE)
except subprocess.CalledProcessError as error:
    raise RuntimeError(error.stderr.decode("utf-8","replace")) from None
data=json.loads(result.stdout)
(here/"REGISTERED.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
print(json.dumps(data))
