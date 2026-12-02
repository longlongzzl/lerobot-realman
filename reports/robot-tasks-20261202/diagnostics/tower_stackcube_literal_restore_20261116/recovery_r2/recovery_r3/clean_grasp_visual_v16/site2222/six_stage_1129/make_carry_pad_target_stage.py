from pathlib import Path
import ast,base64,hashlib,json,uuid,zlib
h=Path(__file__).resolve().parent;w=h/'carry_pad_target_1201'
old='tower_open_plateau_ppo_s1_2222_20261130_r2'
new='tower_carry_pad_target_s1_2222_20261201_r1'
script=(h/'stage_ppo2222.py').read_bytes()
inner=zlib.decompress(base64.b64decode(next(n.value for n in ast.walk(ast.parse(script)) if isinstance(n,ast.Constant) and isinstance(n.value,bytes)))).decode()
fields={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(inner).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('SPEC','ROW','BLOB')}
def remap(obj):
    return json.loads(json.dumps(obj).replace(old,new).replace(fields['SPEC']['nonce'],uuid.uuid5(uuid.NAMESPACE_URL,'/data4/py/codex_'+new).hex).replace('tower_six_stage_open_plateau_v2','tower_six_stage_carry_pad_target_v4'))
s,r=map(remap,(fields['SPEC'],fields['ROW']))
files=json.loads(zlib.decompress(base64.b64decode(fields['BLOB'])))
for name in ['full_task_factory.py','literal_two_placements.py','grasp_alignment.py','pad_fixture.py','verify_open_plateau.py','verify_six_stage.py','verify_pad_geometry.py','native_reference_gate.py','action_domain_training_bridge.py','full_task_contract.py']:
    files[name]=base64.b64encode((w/name).read_bytes()).decode()
for ob in (s,r):
    ob['policy_source']['action_domain_training_bridge.py']=hashlib.sha256((w/'action_domain_training_bridge.py').read_bytes()).hexdigest()
r['task_version']='Tower-six-stage-carry-pad-target-v4'
r['method']='Grasp-relative transport target, physical block alignment and ordered supported releases.'
s['external_metadata_directories']=['/data4/py/claude_gpu_leases/gpu%d_queue_%s'%(g,s['id']) for g in s['allowed_gpus']]
blob=base64.b64encode(zlib.compress(json.dumps(files).encode())).decode()
body=inner[inner.index('def sha(b):'):]
body=body.replace("numeric=proof('verify_ppo_numerics.py',{});","pad=proof('verify_pad_geometry.py',{});numeric=proof('verify_ppo_numerics.py',{});").replace('proofs=dict(ppo_numerics=numeric','proofs=dict(pad_geometry=pad,ppo_numerics=numeric')
src=inner[:inner.index('SPEC=')].replace(old,new)+'SPEC='+repr(s)+'\nROW='+repr(r)+'\nBLOB='+repr(blob)+'\n'+body
compile(src,'stage_pad_closure','exec')
raw=base64.b64encode(zlib.compress(src.encode()))
t="import subprocess,sys,zlib,base64\np=subprocess.run(["+repr(r['command'][0])+",'-B','-'],input=zlib.decompress(base64.b64decode("+repr(raw)+")),capture_output=True)\nprint(p.stdout.decode(),end='')\nprint(p.stderr.decode(),file=sys.stderr,end='')\nraise SystemExit(p.returncode)"
(h/'stage_carry_pad_target.py').write_text(t,'utf8')

