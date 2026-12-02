from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,subprocess,sys

sys.path.insert(0,r'D:\codex_project\机器人\diagnostics\stack_abs_retry_home_20261111\reward_lift_v1')
from transfer_lift_video import run

s=Path('capacity_remote.py').resolve()
def check(host):
    try:
        out=run(host,'PYTHONDONTWRITEBYTECODE=1 python3 -B -',s,input=s.read_bytes(),stdout=subprocess.PIPE)
        return dict(host=host,data=json.loads(out.stdout.strip().splitlines()[-1]))
    except subprocess.CalledProcessError as e:
        return dict(host=host,rc=e.returncode,stderr=e.stderr.decode(errors='replace')[-1800:])
    except Exception as e:
        return dict(host=host,error=repr(e))
with ThreadPoolExecutor(max_workers=3) as pool:
    data=list(pool.map(check,sys.argv[1:]))
Path('CAPACITY.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
for row in data:
    print(json.dumps(row))
