from pathlib import Path
import json,subprocess,os
w=Path('/myhome/lpy/claude_exp_7001/ours_tower_open_plateau_s1_7001_20261130_r1')
s=(w/'native_phase_preflight.py').read_text()
s=s[:s.index('assert ctx.initialize(train,opt,')]+"""
target=opt.state_dict();saved=cp['optimizer']
diff=[]
assert not target['state'] and not saved['state']
assert len(target['param_groups'])==len(saved['param_groups'])
for x,y in zip(target['param_groups'],saved['param_groups']):
    diff.append(dict(extra={k:v for k,v in x.items() if k not in y},missing={k:v for k,v in y.items() if k not in x},different=[k for k in x.keys()&y.keys() if x[k]!=y[k]]))
print(json.dumps(dict(torch=torch.__version__,groups=diff,model=cp['model_digest'],adam=cp['optimizer_steps'])))
"""
env=dict(os.environ,**json.loads((w/'LONG_SPEC.json').read_bytes())['queue_environment']);env['CUDA_VISIBLE_DEVICES']=''
p=subprocess.run(['/home/lpy/baseline_suite/venv/bin/python','-B','-c',s.replace('Path(__file__).resolve().parent','Path.cwd()')],cwd=str(w),env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
if p.returncode:raise RuntimeError(p.stderr.decode()[-1100:])
print(p.stdout.decode().strip().splitlines()[-1])

