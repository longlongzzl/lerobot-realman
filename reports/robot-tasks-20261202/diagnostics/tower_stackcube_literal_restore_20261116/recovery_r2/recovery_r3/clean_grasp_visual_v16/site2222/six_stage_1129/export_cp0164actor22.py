from pathlib import Path
import subprocess,os
p='/home/lpy/anaconda3/envs/maniskill3/bin/python'
w='/home/lpy/claude_exp/ours_tower_six_stage_contact_s1_22_20261130_r1'
code="""
from pathlib import Path
import hashlib,json,io,torch,zlib,base64
from model_runtime import tensor_digest
a=Path('artifacts/native')
path=a/'milestone_0164.pt';ev=json.loads((a/'evaluation_0164.json').read_bytes())
if not path.exists():
    archives=Path('../diag_tower_six_stage_checkpoints_22_20261130').glob('*.json')
    pp=next((x for x in (json.loads(f.read_bytes()) for f in archives) if x['model']==ev['model_digest']),None)
    path=Path(pp['checkpoint']) if pp else a/'resume.pt'
d=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
assert d['model_step']==ev['training_model_step']==2015232 and d['optimizer_steps']==ev['optimizer_steps']
assert not torch.cuda.is_available() and tensor_digest(d['agent'])==ev['model_digest']
buf=io.BytesIO()
torch.save({k:d[k] for k in ('agent','model_step','rng_python','rng_numpy','rng_torch','rng_cuda')},buf)
raw=buf.getvalue()
print(json.dumps(dict(blob=base64.b64encode(zlib.compress(raw)).decode(),sha=hashlib.sha256(raw).hexdigest(),original_sha=hashlib.sha256(path.read_bytes()).hexdigest(),model=ev['model_digest'],step=ev['training_model_step'],adam=ev['optimizer_steps'],iteration=164,episodes=256,reward_version=ev['reward_version'])))
"""
proc=subprocess.run([p,'-B','-c',code],cwd=w,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
if proc.returncode:raise RuntimeError(proc.stderr[-900:])
print(proc.stdout.decode().strip())

