import json,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'stack_abs_retry_home_20261111/reward_lift_v1'))
from transfer_lift_video import run
mode=sys.argv[1]
assert mode in ('request','status')
src=here/'pause_full_task_remote.py'
cmd=('MODE='+repr(mode)+'\n').encode()+src.read_bytes()
try:
    out=run('7009','PYTHONDONTWRITEBYTECODE=1 python3 -B -',src,input=cmd,stdout=subprocess.PIPE)
except subprocess.CalledProcessError as e:
    raise RuntimeError(e.stderr.decode('utf-8','replace')) from None
r=json.loads(out.stdout)
(here/('FULL_TASK_PAUSE_REQUEST.json' if mode=='request' else 'FULL_TASK_PAUSE_STATUS.json')).write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r))
