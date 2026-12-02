import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

here=Path(__file__).resolve().parent
scratch=here.parents[1]/'tmp/stack_abs_retry_home_20261111'
sys.path.insert(0,str(here.parent/'stack_abs_retry_home_20261111/reward_lift_v1'))
from transfer_lift_video import run

with tarfile.open(scratch/'stack_capture_aligned_train_package.tar') as bundle:
    names=['actor_box_routes.py','capture_credit.py','verify_capture.py','preflight_reference.py',
           'stack_grasp_reward.py','action_domain.py','lift_geometry.py']
    files={name:bundle.extractfile(name).read() for name in names}
program=('files='+repr(files)+'\n'+"""
import os
from pathlib import Path
import subprocess
import tempfile
with tempfile.TemporaryDirectory(prefix='stack_capture_preflight_', dir='/myhome/lpy/claude_exp_queue_20261027') as tmp:
    for name,body in files.items():
        (Path(tmp)/name).write_bytes(body)
    subprocess.run(['/myhome/lpy/baseline_suite/venv/bin/python','-B',str(Path(tmp)/'preflight_reference.py')],
                   check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',TMPDIR=tmp))
""").encode()
try:
    result=run('7009','CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python3 -B -',Path(__file__),
               input=program,stdout=subprocess.PIPE)
except subprocess.CalledProcessError as error:
    raise RuntimeError(error.stderr.decode('utf-8','replace')) from None
record=json.loads(result.stdout.decode().splitlines()[-1])
(here/'CAPTURE_CPU_CHECK.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
print(json.dumps(record))


