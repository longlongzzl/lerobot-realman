from pathlib import Path
import base64,zlib
h=Path(__file__).resolve().parent
s=(h/'port22.py').read_text('utf8')
s=s.replace('inspect22_payload','inspect7001_payload').replace('ours_tower_six_stage_contact_s1_22_20261130_r1','ours_tower_open_plateau_s1_7001_20261130_r1').replace('/home/lpy/claude_exp/','/myhome/lpy/claude_exp_7001/')
s=s.replace("for k,v in s['policy_source'].items():", """old='tower_six_stage_contact_v1'
new='tower_six_stage_open_plateau_v2'
a['literal_two_placements.py']=(d/'open_plateau_reward.py').read_bytes()
a['verify_open_plateau.py']=(d/'verify_open_plateau.py').read_bytes()
for filename in ('action_domain_training_bridge.py','full_task_contract.py','native_reference_gate.py'):
    assert a[filename].count(old.encode())==1
    a[filename]=a[filename].replace(old.encode(),new.encode())
report=json.loads((d/'verify_7001_adam_diff.result.json').read_bytes())['data']
assert report['torch']=='2.8.0+cu128' and report['adam']==0 and report['groups']==[dict(extra={'decoupled_weight_decay':False},missing={},different=[])]*2
host_bridge=b['action_domain_training_bridge.py']
key=b"  if optimizer.state_dict()['param_groups']!=cp['optimizer']['param_groups']:raise ValueError('original Adam groups')"
i=host_bridge.index(b'  # Torch 2.8 serializes')
j=host_bridge.index(key,i)
assert a['action_domain_training_bridge.py'].count(key)==1 and b"saved_group['decoupled_weight_decay']=False" in host_bridge[i:j]
a['action_domain_training_bridge.py']=a['action_domain_training_bridge.py'].replace(key,host_bridge[i:j]+key)
for obj in (s,r):
    obj['reward_version']=new
    obj['approach_open_saturation']=.70
    obj['centered_open_flight']=True
    obj['policy_source']['action_domain_training_bridge.py']=hashlib.sha256(a['action_domain_training_bridge.py']).hexdigest()
r['task_version']='Tower-six-stage-open-plateau-v2'
r['method']='Ordered six-stage from HOME with approach opening capped at the alignment threshold and physical tracking of centered in-flight release'
s['allowed_gpus']=r['allowed_gpus']=[2,3]
s['allowed_gpu_uuids']=t['allowed_gpu_uuids'][2:4]
s['preferred_gpu']=r['preferred_gpu']=2
for k,v in s['policy_source'].items():""")
s=s.replace("execution_site='22'","execution_site='7001'")
s=s.replace("header=\"from pathlib import", """body=body.replace("six=proof('verify_six_stage.py',{})","six=proof('verify_six_stage.py',{});plateau=proof('verify_open_plateau.py',{})")
body=body.replace('proofs=dict(six_stage=six','proofs=dict(open_plateau=plateau,six_stage=six')
body=body.replace('passed=True,six_stage=six,initial=', 'passed=True,open_plateau=plateau,six_stage=six,initial=')
header="from pathlib import""")
s=s.replace("(d/'stage22.py')","(d/'stage7001_inner.py')").replace("(d/'queue22.py')","(d/'queue7001_inner.py')")
s=s.replace(",'[0, 1]')",",'[2, 3]')").replace("site='22';reserve_video=False","site='7001';reserve_video=False")
s=s.replace('i=code.index("status =',"""code=code.replace("'tower_six_stage_contact_v1'","'tower_six_stage_open_plateau_v2'")
marker="assert dispatcher.verified(row)"
code=code.replace(marker,"assert proof['open_plateau']['equal_above_threshold'] and proof['open_plateau']['premature_closure_debits'] and spec['centered_open_flight'] and row['approach_open_saturation']==.70\\n"+marker)
i=code.index("status =""")
compile(s,'builder','exec')
exec(compile(s,'builder','exec'),{'__file__':str(h/'port22.py')})
for start,end in [('stage7001_inner','stage_open7001'),('queue7001_inner','queue_open7001')]:
    p=h/(start+'.py')
    b=base64.b64encode(zlib.compress(p.read_bytes()))
    wrapper="import subprocess,sys,base64,zlib\nsys.exit(subprocess.run(['/home/lpy/baseline_suite/venv/bin/python','-B','-'],input=zlib.decompress(base64.b64decode("+repr(b)+"))).returncode)"
    (h/(end+'.py')).write_text(wrapper,'utf8')

