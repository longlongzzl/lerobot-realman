import json
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"stack_abs_retry_home_20261111/reward_lift_v1"))
from transfer_lift_video import run
path=here/"audit_resume_progress_remote.py"
cmd="TMPDIR=/myhome/lpy/claude_exp_queue_20261027/stack_capture_aligned_resume_30m_7009_20261130_r1/tmp CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /myhome/lpy/baseline_suite/venv/bin/python -B -"
try:
    out=run("7009",cmd,path,input=path.read_bytes(),stdout=subprocess.PIPE)
except subprocess.CalledProcessError as error:
    raise RuntimeError(error.stderr.decode("utf-8","replace")) from None
data=json.loads(out.stdout)
(here/"FIRST_RESUMED_UPDATES.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
print(json.dumps(data))
