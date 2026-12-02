import json
import pathlib
import sys
import subprocess
sys.path.insert(0,r'D:\codex_project\机器人\diagnostics\stack_abs_retry_home_20261111\reward_lift_v1')
from transfer_lift_video import run

path=pathlib.Path(__file__).with_name('watch_aligned_train.py')
result=run('7009','PYTHONDONTWRITEBYTECODE=1 python3 -B -',path,input=path.read_bytes(),stdout=subprocess.PIPE)
status=json.loads(result.stdout)
path.with_name('ALIGNED_TRAIN_STATUS.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
print(json.dumps(status))


