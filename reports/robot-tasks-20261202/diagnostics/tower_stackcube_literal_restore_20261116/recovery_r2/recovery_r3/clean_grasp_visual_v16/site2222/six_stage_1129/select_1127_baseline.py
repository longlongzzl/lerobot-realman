from pathlib import Path
import json,hashlib,os,subprocess
base=Path('/data4/py')
w=base/'codex_tower_green_postlift_red_topple_s1_2222_20261127_r1'
current=base/'codex_tower_current'
s=json.loads((w/'LONG_SPEC.json').read_bytes())
row=json.loads((w/'row.json').read_bytes())
cp=Path('artifacts/native/milestone_2441.pt')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert row['id']==s['id']=='ours_tower_green_postlift_red_topple_s1_2222_20261127_r1'
assert s['ppo_reference']=='original_R3' and s['reward_version']=='tower_green_postlift_red_topple_v1'
assert all(sha(w/n)==digest for n,digest in s['payload_pins'].items())
assert sha(w/cp)=='b924dc09ee06c826e8c45f3037584660635068f7826a448f3ed4a3cbebe3afd8'
code="""
import torch,json
from pathlib import Path
from types import SimpleNamespace as NS
from model_runtime import load_model_source,tensor_digest
from green_carry_training import Context, load_training_module
from verify_red_topple import verify
torch.set_num_threads(1)
assert not torch.cuda.is_available()
w=Path.cwd()
spec=json.loads((w/'LONG_SPEC.json').read_bytes())
cp=torch.load(w/'artifacts/native/milestone_2441.pt',map_location='cpu',weights_only=False,mmap=True)
assert cp['model_step']==29995008
obs={'rgb_0':torch.zeros((4,128,128,3),dtype=torch.uint8), 'state':torch.zeros(4,23)}
obs['state'][2:,22]=1
env=NS(unwrapped=NS(single_action_space=NS(shape=(8,))))
args=('softmax',.2,env,obs,'4',10,5,torch.device('cpu'),0,30,1,1)
kw=dict(critic_use_pi=1,roi_keys=('gripper','cube_a','cube_b','cube_c'))
policy=load_model_source().Agent(*args,**kw).eval()
native=load_training_module(Context(spec,lambda *a,**k:None,lambda *a,**k:None)).Agent(*args,**kw).eval()
for module in (policy,native):module.load_state_dict(cp['agent'],strict=True)
model=tensor_digest(policy.state_dict())
assert model==tensor_digest(native.state_dict())=='90d9fe4b7552ae90589568c872735a38986755c5c435ec69f80f4ccc541947f2'
with torch.no_grad():
    private=torch.zeros(4,30)
    a=policy.get_action(obs,private,deterministic=True)
    b=native.get_action(obs,private,deterministic=True)
    assert a.shape==(4,8) and torch.equal(a,b) and torch.isfinite(a).all()
proof=verify()
assert proof['passed'] and proof['raw_penalty']==2
print(json.dumps(dict(model=model,actions_match=True,action_shape=list(a.shape),penalty_test=proof,step=cp['model_step'])))
"""
env=dict(os.environ,**row['env'])
env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=subprocess.run([row['command'][0],'-B','-c',code],env=env,cwd=str(w),capture_output=True,text=True,timeout=100)
if r.returncode:raise RuntimeError(r.stderr[-2200:])
proof=json.loads(r.stdout.splitlines()[-1])
if not current.exists() and not current.is_symlink():
    try:current.symlink_to(w,target_is_directory=True)
    except FileExistsError:pass
assert current.is_symlink() and current.resolve(strict=True)==w and (current/cp).samefile(w/cp)
print(json.dumps(dict(scope='Tower',site='2222',selected_directory=str(w),current_directory=str(current),checkpoint=str(current/cp),checkpoint_sha256=sha(current/cp),native_entry=str(current/'green_carry_training.py'),reward_file=str(current/'literal_two_placements.py'),reward_sha256=sha(current/'literal_two_placements.py'),reward=s['reward_version'],ppo=s['ppo_reference'],trainer_sha256=sha(current/'reference/working_stack_training.py'),verified_files=len(s['payload_pins']),verification=proof)))
