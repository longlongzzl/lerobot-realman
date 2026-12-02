import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

here=Path(__file__).resolve().parent
scratch=here.parents[1]/"tmp/stack_abs_retry_home_20261111"
sys.path.insert(0,str(here.parent/"stack_abs_retry_home_20261111/reward_lift_v1"))
from transfer_lift_video import run

audit=here/"verify_home_candidate_remote.py"
boot="import sys; b=sys.stdin.buffer; n=int.from_bytes(b.read(8),'big'); exec(compile(b.read(n),'<home audit>','exec'))"
with (scratch/"stack_episode_home_audit.bin").open("w+b") as payload:
    script=audit.read_bytes()
    payload.write(len(script).to_bytes(8,"big"))
    payload.write(script)
    with (scratch/"stack_episode_home_candidate.tar").open("rb") as package:
        shutil.copyfileobj(package,payload)
    payload.seek(0)
    try:
        result=run("22","CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/lpy/baseline_validation_22/venv/bin/python -B -c "+shlex.quote(boot),
                   audit,stdin=payload,stdout=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(error.stderr.decode('utf-8','replace')) from None
record=json.loads(result.stdout)
(here/"CPU_HOME_WIRING.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
print(json.dumps(record))
