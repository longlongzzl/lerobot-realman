import json
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'stack_abs_retry_home_20261111/reward_lift_v1'))
from transfer_lift_video import run

source=here/'watch_audit_2222.py'
done=run('2222','PYTHONDONTWRITEBYTECODE=1 python3 -B -',source,input=source.read_bytes(),stdout=subprocess.PIPE)
data=json.loads(done.stdout)
(here/'AUDIT_2222_STATUS.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
print(json.dumps(data))

