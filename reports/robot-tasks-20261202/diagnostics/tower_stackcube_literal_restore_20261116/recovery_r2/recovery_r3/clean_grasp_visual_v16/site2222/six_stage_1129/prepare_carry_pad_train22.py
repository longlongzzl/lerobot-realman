from pathlib import Path
import json,base64,zlib,ast,hashlib,uuid
from inspect_carry_train_pack import unpack
from compare_carry_train_sites import get
h=Path(__file__).resolve().parent
local,files=get('stage22')
candidate,cfiles=get('stage_carry_pad_target')
old='ours_tower_six_stage_contact_s1_22_20261130_r1'
job='ours_tower_carry_pad_target_s1_22_20261201_r1'
s,r=local['SPEC'],local['ROW']
def remap(obj):
    return json.loads(json.dumps(obj).replace(old,job).replace(s['nonce'],uuid.uuid5(uuid.NAMESPACE_URL,s['workdir'].replace(old,job)).hex))
s,r=remap(s),remap(r)
for ob,k in [(s,'SPEC'),(r,'ROW')]:
    for n in ['method','task_version','reward_version','ppo_reference','approach_open_saturation','centered_open_flight','effective_ppo_sha256','learning_source_sha256','reference_trainer_sha256']:
        if n in candidate[k]:ob[n]=candidate[k][n]
for k,v in cfiles.items():
    if k not in ('site_entry.py','TRAIN_ENV.json','physx_readonly_runtime.py','verify_reference_ppo.py'):
        files[k]=v
ref='verify_reference_ppo.py'
files[ref]=cfiles[ref].replace(b'/data4/py/codex_tower_phase_handoff_s1_2222_20261123_r3',b'/home/lpy/claude_exp/ours_tower_camera_boxes_s1_22_20261122')
assert b'/data4' not in files[ref]
def sha(x):return hashlib.sha256(x).hexdigest()
for ob in (s,r):
    ob['policy_source']={k:sha(files[k]) for k in ob['policy_source']}
assert sha(files['literal_two_placements.py'])=='f8db5876f8c85a9e8779675aef6db41a626cd2a794c4fd1ed62ae54ee63a0253'
assert sha(files['grasp_alignment.py'])=='15a76311cbfb4ec742e30f066f07ae49b70ed18d7e41dd9a649e18b28bba5b3d'
blob=base64.b64encode(zlib.compress(json.dumps({k:base64.b64encode(v).decode() for k,v in files.items()}).encode())).decode()
src=unpack('stage22').replace(old,job)
body=src[src.index('def sha(b):'):]
body=body.replace("six=proof('verify_six_stage.py',{})","six=proof('verify_six_stage.py',{});pad=proof('verify_pad_geometry.py',{});numeric=proof('verify_ppo_numerics.py',{});plateau=proof('verify_open_plateau.py',{})").replace('proofs=dict(six_stage=six','proofs=dict(pad_geometry=pad,ppo_numerics=numeric,open_plateau=plateau,six_stage=six')
src=src[:src.index('SPEC=')]+'SPEC='+repr(s)+'\nROW='+repr(r)+'\nBLOB='+repr(blob)+'\n'+body
def wrap(n,t):
    compile(t,n,'exec')
    packed=base64.b64encode(zlib.compress(t.encode()))
    code="import sys,zlib,base64,subprocess\np=subprocess.run(["+repr(r['command'][0])+",'-B','-'],input=zlib.decompress(base64.b64decode("+repr(packed)+")),stdout=subprocess.PIPE,stderr=subprocess.PIPE)\nprint(p.stdout.decode(),end='')\nprint(p.stderr.decode(),file=sys.stderr,end='')\nraise SystemExit(p.returncode)"
    (h/(n+'.py')).write_text(code,'utf8')
assert 'ppo_numerics=numeric' in src and 'pad_geometry=pad' in src
wrap('stage_carry_train22',src)
q=(h/'queue22.py').read_text('utf8').replace(old,job).replace('tower_six_stage_contact_v1',s['reward_version']).replace("'original_R3'",repr(s['ppo_reference']))
start=q.index('bridge_sha=');end=q.index("assert spec['observed_state_width']",start)
q=q[:start]+"assert row['policy_source']==spec['policy_source']=="+repr(s['policy_source'])+"\nassert all(hashlib.sha256((WORK/k).read_bytes()).hexdigest()==v for k,v in spec['policy_source'].items())\nassert proof['ppo_numerics']['passed'] and proof['six_stage']['off_center_compensation'] and proof['six_stage']['wrist_turn'] and proof['open_plateau']['passed'] and proof['pad_geometry']['passed']\n"+q[end:]
wrap('queue_carry_train22',q)
print(s['workdir'],s['reward_version'],s['allowed_gpus'],r['training_steps'])

