from pathlib import Path
import hashlib
import sys

here=Path(__file__).resolve().parent
job='diag_tower_verify_target_roles_1640_2222_20261126'
release='--release-history' in sys.argv
if release:job='diag_tower_verify_release_roles_1640_2222_20261126'
body="""import hashlib,json,os,subprocess
from pathlib import Path
base=Path('/data4/py')
task=base/'codex_tower_supported_upper_trace_s1_2222_20261125_r1'
work=base/JOB
work.mkdir(exist_ok=True)
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
files=FILES
for name,(payload,h) in files.items():
    path=work/name
    if not path.exists():path.write_bytes(payload)
    assert sha(path)==h
py=json.loads((task/'row.json').read_bytes())['command'][0]
checkpoint=task/'artifacts/native/milestone_1640.pt'
camera=task/'artifacts/native/camera/inputs_1640_30002.npz'
p=subprocess.run(['nice','-n','15',py,'-B',str(work/'verify_actor_target_roles.py'),'--task',str(task),
    '--checkpoint',str(checkpoint),'--camera',str(camera)],capture_output=True,text=True,timeout=150,
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
if p.returncode:raise RuntimeError(p.stderr[-1500:])
proof=json.loads(p.stdout.strip().splitlines()[-1])
ev=json.loads((task/'artifacts/native/evaluation_1640.json').read_bytes())
assert proof['model']==ev['model_digest'] and proof['optimizer_updates']==0 and proof['camera_sha']==sha(camera)
print(json.dumps(proof))
"""
files={}
names=['actor_target_roles.py','actor_release_roles.py','verify_actor_target_roles.py']
if release:
    names+=['release_history.py','verify_release_history.py','full_task_factory.py']
    body=body.replace("'--camera',str(camera)]","'--camera',str(camera),'--release-history']")
    body=body.replace('print(json.dumps(proof))',"""guard=subprocess.run(['nice','-n','15',py,'-B',str(work/'verify_release_history.py')],capture_output=True,text=True,timeout=90,
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
if guard.returncode:raise RuntimeError(guard.stderr[-1000:])
proof['history']=json.loads(guard.stdout.strip().splitlines()[-1])
assert proof['history']['passed'] and proof['recorded_handoff']
print(json.dumps(proof))""")
for name in names:
    payload=(here/name).read_bytes()
    files[name]=(payload,hashlib.sha256(payload).hexdigest())
body=body.replace('work=base/JOB','work=base/'+repr(job)).replace('files=FILES','files='+repr(files))
compile(body,'verify_role_policy_cpu','exec')
(here/('native_release_cpu_check.py' if release else 'native_cpu_check.py')).write_text(body,'utf8')
