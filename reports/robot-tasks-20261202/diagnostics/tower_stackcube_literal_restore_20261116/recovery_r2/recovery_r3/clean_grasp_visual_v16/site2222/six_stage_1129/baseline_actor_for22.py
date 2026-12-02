from pathlib import Path
import subprocess,os
p='/data4/py/baseline_validation_22/venv/bin/python'
code="""
from pathlib import Path
import torch,hashlib,json,base64,zlib,io
from model_runtime import tensor_digest
root=Path('/data4/py/eval_tower_sixstage_reward_readback_2222_20261129_r3')
rec=json.loads((root/'artifacts/EVALUATION_RECEIPT.json').read_bytes())
meta=json.loads((root/'recipe.json').read_bytes())
assert rec['passed'] and rec['training_steps']==rec['optimizer_steps']==0
path=Path(meta['checkpoint']);assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['weights_sha256']
d=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
assert not torch.cuda.is_available() and d['model_step']==29995008 and tensor_digest(d['agent'])==meta['model_digest']=='90d9fe4b7552ae90589568c872735a38986755c5c435ec69f80f4ccc541947f2'
minimal={k:d[k] for k in ['agent','model_step','rng_python','rng_numpy','rng_torch','rng_cuda']}
f=io.BytesIO();torch.save(minimal,f);b=f.getvalue()
print(json.dumps(dict(file_sha=hashlib.sha256(b).hexdigest(),original_sha=meta['weights_sha256'],model=meta['model_digest'],step=d['model_step'],blob=base64.b64encode(zlib.compress(b)).decode())))
"""
proc=subprocess.run([p,'-B','-c',code],cwd='/data4/py/codex_tower_six_stage_contact_s1_2222_20261129_r3',env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),capture_output=True)
if proc.returncode:raise RuntimeError(proc.stderr[-1200:])
print(proc.stdout.decode().strip())

