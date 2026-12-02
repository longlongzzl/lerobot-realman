import ast,base64,hashlib,json,uuid,zlib
from pathlib import Path
from compare_platform import load
h=Path(__file__).resolve().parent
s,r,a=load('source_for_port')
def unpack(n):
    t=(h/(n+'.py')).read_text('utf8')
    raw=next(n.value for n in ast.walk(ast.parse(t)) if isinstance(n,ast.Constant) and isinstance(n.value,bytes))
    return zlib.decompress(base64.b64decode(raw)).decode()
u=unpack('stage_ppo7001')
v={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(u).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('SPEC','ROW','BLOB')}
a7={k:base64.b64decode(x) for k,x in json.loads(zlib.decompress(base64.b64decode(v['BLOB']))).items()}
old=s['workdir']; oldjob=s['id']; site7=v['SPEC']['workdir']
name='tower_open_plateau_ppo_s1_2222_20261130_r2';w='/data4/py/codex_'+name;j='ours_'+name
def remap(x):
    return json.loads(json.dumps(x).replace(old,w).replace(oldjob,j).replace(s['nonce'],uuid.uuid5(uuid.NAMESPACE_URL,w).hex))
s,r=remap(s),remap(r)
ids=[0,2,3,4,5,6,7]
for obj,src in [(s,v['SPEC']),(r,v['ROW'])]:
    for k in ('approach_open_saturation','centered_open_flight','ppo_reference','effective_ppo_sha256','learning_source_sha256','reference_trainer_sha256','reward_version','method','task_version'):
        if k in src:obj[k]=src[k]
    obj.update(allowed_gpus=ids,preferred_gpu=2)
s['external_metadata_directories']=['/data4/py/claude_gpu_leases/gpu%d_queue_%s'%(g,j) for g in ids]
for k in ('literal_two_placements.py','full_task_contract.py','native_reference_gate.py','reference/tower_ppo_training.py','full_training_bridge.py','verify_open_plateau.py','verify_ppo_numerics.py'):
    a[k]=a7[k]
k='action_domain_training_bridge.py';assert a[k].count(b'tower_six_stage_contact_v1')==1
a[k]=a[k].replace(b'tower_six_stage_contact_v1',b'tower_six_stage_open_plateau_v2')
sha=lambda b:hashlib.sha256(b).hexdigest()
for ob in [r,s]:ob['policy_source'][k]=sha(a[k])
k='verify_reference_ppo.py';a[k]=a[k].replace(b"'full_training_bridge.py',",b'').replace(b'unchanged_ppo_and_actor=True',b'unchanged_actor=True,original_config=True,selective_bootstrap_and_per_group_clipping=True')
s['payload_pins']={};r['transfer_manifest']={}
b=base64.b64encode(zlib.compress(json.dumps({k:base64.b64encode(b).decode() for k,b in a.items()}).encode())).decode()
cmd=r['command'][0];q=s['queue']
head="from pathlib import Path\nimport hashlib,base64,zlib,json,os,subprocess,sys,shutil\n"+'Q=Path('+repr(q)+'); WORK=Path('+repr(w)+'); JOB='+repr(j)+'; PY='+repr(cmd)+'; parent=Path('+repr(old)+')\n'
body=u[u.index('def sha(b):'):].replace('unified_dispatcher','ops14c_dispatcher')
z=body.index("with (Q/'queue.jsonl').open() as f:")
body=body[:z]+"""ref=ROW['resource_reference']
assert ref['host']=='2222' and sha(Path(ref['evidence']).read_bytes())==ref['evidence_sha']
assert ROW['measured_peak_mib']>=ref['V16_native_training_peak_2222_MiB']
cards=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits']).decode().splitlines()
uuids={int(x.split(',')[0]):x.split(',')[1].strip() for x in cards}
SPEC['allowed_gpu_uuids']=[uuids[g] for g in SPEC['allowed_gpus']]
cp='artifacts/inputs/phase_handoff_step0.pt'
assert sha((parent/cp).read_bytes())==SPEC['checkpoint_sha256']=='8e9567013e3fe5a62d181503165eba01c898d621b1c252e691c843115fff43fe'
shutil.copyfile(parent/cp,WORK/cp)
files.append(cp)
"""+body[body.index('init=Path('):]
def save(n,t,wrap=False):
    compile(t,n,'exec')
    if wrap:
        b=base64.b64encode(zlib.compress(t.encode()))
        t="import subprocess,sys,base64,zlib\nsys.exit(subprocess.run(["+repr(cmd)+",'-B','-'],input=zlib.decompress(base64.b64decode("+repr(b)+"))).returncode)"
    (h/(n+'.py')).write_text(t,'utf8')
save('stage_ppo2222',head+'SPEC='+repr(s)+'\nROW='+repr(r)+'\nBLOB='+repr(b)+'\n'+body,True)
t=(h/'queue.py').read_text('utf8').replace(old,w).replace(oldjob,j).replace('tower_six_stage_contact_v1','tower_six_stage_open_plateau_v2').replace('[1, 3, 4, 5, 6, 7]',str(ids)).replace("'original_R3'",repr(s['ppo_reference']))
t=t[:t.index('before=(Path')]+('bridge_sha='+repr(sha(a['action_domain_training_bridge.py']))+"\nassert hashlib.sha256((WORK/'action_domain_training_bridge.py').read_bytes()).hexdigest()==bridge_sha\n")+t[t.index("assert spec['policy_source']"):]
t=t.replace('assert dispatcher.verified(row)',"assert proof['ppo_numerics']['passed'] and proof['open_plateau']['passed'] and spec['effective_ppo_sha256']==hashlib.sha256((WORK/'reference/tower_ppo_training.py').read_bytes()).hexdigest()\nassert dispatcher.verified(row)")
save('queue_ppo2222',t,True)
for op in ['read','verify','preserve']:
    t=unpack(op+'_ppo7001').replace(site7,w).replace(v['SPEC']['id'],j).replace('/myhome/lpy/claude_exp_7001','/data4/py').replace("'7001'","'2222'").replace('_7001_20261130','_2222_20261130').replace('/home/lpy/baseline_suite/venv/bin/python',cmd)
    if op=='preserve':t=t.replace("work=base/'ours_tower_","work=base/'codex_tower_")
    save(op+'_ppo2222',t,True)
t=(h/'watch_ppo7001.py').read_text('utf8').replace("sys.path.insert(0,'D:/codex_project/机器人/diagnostics/stack_deploy_20261031')","sys.path.insert(0,str(here.parent))").replace('from remote import run','from zz_run import run').replace("run('7001'","run('zz'").replace("site='7001'","site='2222'").replace('_ppo7001','_ppo2222')
save('watch_ppo2222',t)
print(j,w,q,sha(a['reference/tower_ppo_training.py']))
