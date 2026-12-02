import json
import os
from pathlib import Path
import subprocess

task=Path('/data4/py/codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1')
program="""import inspect,json,torch,pytorch_kinematics as pk
assert not torch.cuda.is_available() and callable(pk.build_serial_chain_from_urdf)
print(json.dumps({'torch':torch.__version__,'kinematics':pk.__file__,'jacobian':str(inspect.signature(pk.SerialChain.jacobian))}))"""
proc=subprocess.run([json.loads((task/'row.json').read_bytes())['command'][0],'-B','-c',program],
    cwd=task,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True,text=True,timeout=60)
if proc.returncode:
    raise RuntimeError(proc.stderr[-1000:])
print(proc.stdout.strip())
