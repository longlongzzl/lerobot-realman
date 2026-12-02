import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

scratch=Path(r'D:\codex_project\机器人\tmp\stack_abs_retry_home_20261111')
here=Path(__file__).resolve().parent
sys.path.insert(0,r'D:\codex_project\机器人\diagnostics\stack_abs_retry_home_20261111\reward_lift_v1')
from transfer_lift_video import run

host=sys.argv[1]
root='/home/lpy' if host=='22' else '/myhome/lpy'
suite=root+('/baseline_validation_22' if host=='22' else '/baseline_suite')
project=root+'/claude_exp_queue_20261027'
boot="import sys; b=sys.stdin.buffer; n=int.from_bytes(b.read(8),'big'); exec(compile(b.read(n),'<scratch Stack stage>','exec'))"
source=here/'stage_grasp_train_remote.py'
pause=json.loads((here/'FULL_TASK_PAUSE_STATUS.json').read_text())
assert pause['pause_complete'] and pause['previous_cap']==30000000 and 0<pause['remaining']<30000000
program=('REALLOCATED_BUDGET='+repr(pause['remaining'])+'\n'+'HOST='+repr(host)+'\nSUITE='+repr(suite)+'\nPROJECT='+repr(project)+'\n').encode()+source.read_bytes()
compile(program,str(source),'exec')
bundle=scratch/'stack_pick_grasp95_package.tar'
launch=scratch/f'stack_pick_grasp95_stage_{host}.bin'
with launch.open('wb') as out,bundle.open('rb') as data:
    out.write(len(program).to_bytes(8,'big'))
    out.write(program)
    shutil.copyfileobj(data,out)
try:
    with launch.open('rb') as stream:
        result=run(host,'PYTHONDONTWRITEBYTECODE=1 '+shlex.quote(suite+'/venv/bin/python')+' -B -c '+shlex.quote(boot),
                   source,stdin=stream,stdout=subprocess.PIPE)
except subprocess.CalledProcessError as error:
    raise RuntimeError(error.stderr.decode('utf-8','replace')) from None
row=json.loads(result.stdout)
(here/'GRASP95_REGISTERED.json').write_text(json.dumps(row,indent=2)+'\n',encoding='utf-8')
print(json.dumps(row))




