from pathlib import Path
import sys,subprocess,json
sys.path.insert(0,r'D:\codex_project\机器人\diagnostics\stack_abs_retry_home_20261111\reward_lift_v1')
from transfer_lift_video import run
source=Path('audit_dispatch_2222.py').resolve()
try:
    proc=run('2222','PYTHONDONTWRITEBYTECODE=1 python3 -B -',source,input=source.read_bytes(),stdout=subprocess.PIPE)
except subprocess.CalledProcessError as error:
    raise RuntimeError(error.stderr.decode(errors='replace')) from None
answer=json.loads(proc.stdout)
Path('AUDIT_2222_DISPATCH.json').write_text(json.dumps(answer,indent=2)+'\n',encoding='utf-8')
print(json.dumps(answer))
