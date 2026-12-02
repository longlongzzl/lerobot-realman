from pathlib import Path
import ast,base64,hashlib,json,uuid,zlib
h=Path(__file__).resolve().parent
s=(h/'stage7001_inner.py').read_text('utf8')
m=ast.parse(s)
vals={n.targets[0].id:ast.literal_eval(n.value) for n in m.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('SPEC','ROW','BLOB')}
old_id=vals['SPEC']['id']
job='ours_tower_open_plateau_ppo_s1_7001_20261130_r2'
files={k:base64.b64decode(v) for k,v in json.loads(zlib.decompress(base64.b64decode(vals['BLOB']))).items()}
nonce=uuid.uuid5(uuid.NAMESPACE_URL,'/myhome/lpy/claude_exp_7001/'+job).hex
old_nonce=vals['SPEC']['nonce']
def remap(x):return json.loads(json.dumps(x).replace(old_id,job).replace(old_nonce,nonce))
spec,row=map(remap,(vals['SPEC'],vals['ROW']))
effective=(h/'ppo_numerics_audit/tower_ppo_training.py').read_bytes()
name='reference/tower_ppo_training.py'
files[name]=effective
files['full_training_bridge.py']=(h/'ppo_numerics_audit/full_training_bridge_fixed.py').read_bytes()
files['verify_ppo_numerics.py']=(h/'verify_ppo_numerics.py').read_bytes()
v=files['verify_reference_ppo.py']
assert v.count(b"'full_training_bridge.py',")==1
v=v.replace(b"'full_training_bridge.py',",b'').replace(b'unchanged_ppo_and_actor=True',b'unchanged_actor=True,original_config=True,selective_bootstrap_and_per_group_clipping=True')
files['verify_reference_ppo.py']=v
digest=hashlib.sha256(effective).hexdigest()
for obj in (row,spec):
    obj.update(ppo_reference='Stack_R3_selective_bootstrap_group_clip_v1',effective_ppo_sha256=digest,
               learning_source_sha256=digest,reference_trainer_sha256=hashlib.sha256(files['reference/working_stack_training.py']).hexdigest())
row['method']+='; true-terminal zero bootstrap, truncation-only continuation and separate actor/critic gradient clipping'
bundle=base64.b64encode(zlib.compress(json.dumps({k:base64.b64encode(v).decode() for k,v in files.items()}).encode())).decode()
head=s[:s.index('SPEC=')].replace(old_id,job)
body=s[s.index('def sha(b):'):]
body=body.replace("six=proof('verify_six_stage.py',{});","numeric=proof('verify_ppo_numerics.py',{});six=proof('verify_six_stage.py',{});")
body=body.replace('proofs=dict(open_plateau','proofs=dict(ppo_numerics=numeric,open_plateau').replace('passed=True,open_plateau=plateau,six_stage=six,initial=','passed=True,ppo_numerics=numeric,open_plateau=plateau,six_stage=six,initial=')
new=head+'SPEC='+repr(spec)+'\nROW='+repr(row)+'\nBLOB='+repr(bundle)+'\n'+body
q=(h/'queue7001_inner.py').read_text('utf8').replace(old_id,job).replace("'original_R3'","'Stack_R3_selective_bootstrap_group_clip_v1'")
q=q.replace('assert dispatcher.verified(row)',"assert proof['ppo_numerics']['passed'] and spec['effective_ppo_sha256']=="+repr(digest)+" and hashlib.sha256((WORK/'reference/tower_ppo_training.py').read_bytes()).hexdigest()==spec['effective_ppo_sha256']\nassert dispatcher.verified(row)")
def output(n,s):
    compile(s,n,'exec')
    b=base64.b64encode(zlib.compress(s.encode()))
    p="import subprocess,sys,base64,zlib\nsys.exit(subprocess.run(['/home/lpy/baseline_suite/venv/bin/python','-B','-'],input=zlib.decompress(base64.b64decode("+repr(b)+"))).returncode)"
    (h/n).write_text(p,'utf8')
output('stage_ppo7001.py',new)
output('queue_ppo7001.py',q)
print(job,digest)

