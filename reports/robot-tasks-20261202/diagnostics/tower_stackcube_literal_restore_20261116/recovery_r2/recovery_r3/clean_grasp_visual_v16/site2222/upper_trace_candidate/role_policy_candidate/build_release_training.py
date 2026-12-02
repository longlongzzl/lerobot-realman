"""Build the from-scratch release-role PPO recipe from the existing complete Tower job."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import uuid
import zlib

here=Path(__file__).resolve().parent
root=here.parent
site=root.parent
protocol='Tower_recorded_release_roles_v1'
parent='supported_upper_trace_s1_2222_20261125_r1'
job='released_stack_roles_s1_2222_20261126_r1'
def once(s,before,after):
    assert s.count(before)==1,before[:140]
    return s.replace(before,after)
def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
original=(site/'stage_phase_handoff_2222_r3.py').read_text('utf-8-sig')
node=next(n for n in ast.parse(original).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='bundle')
payload=next(n.value for n in ast.walk(node) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
bundle={k:base64.b64decode(v) for k,v in json.loads(zlib.decompress(base64.b64decode(payload))).items()}
source=lambda k:bundle[k].decode()
stage=(root/'stage_supported_discount_candidate.py').read_text('utf8').replace(parent,job)
queue=(root/'queue_supported_discount_candidate.py').read_text('utf8').replace(parent,job)

name='action_domain_training_bridge.py'
bridge=source(name)
bridge=once(bridge,'from actor_phase_routes import with_actor_phase','from actor_phase_routes import with_actor_phase\nfrom actor_release_roles import with_release_roles')
bridge=once(bridge,"PROTOCOL='Tower_phase_handoff_named_boxes_v1'",'PROTOCOL='+repr(protocol))
bridge=once(bridge,"if cp['policy_protocol']!=PROTOCOL or","if cp['policy_protocol']!='Tower_phase_handoff_named_boxes_v1' or")
bridge=once(bridge,'or not agent.uses_phase_handoff:', 'or not agent.uses_phase_handoff or not agent.uses_release_history:')
bridge=once(bridge,'m.Agent=with_actor_phase(with_actor_boxes(stable))','m.Agent=with_release_roles(with_actor_phase(with_actor_boxes(stable)))')
bridge=bridge.replace("schema='tower_phase_handoff_fresh_v1'","schema='tower_release_roles_fresh_v1'").replace("initialization='fresh_seed1_empty_Adam_phase_handoff_v1'","initialization='fresh_seed1_empty_Adam_release_roles_v1'")
bridge=bridge.replace('actor_state22=True','actor_robot_state22=True,observed_state_width=23,recorded_release_ticks=10')
bridge=bridge.replace('architecture=dict(actor_state=22,','architecture=dict(actor_state=23,original_robot_measurements=22,recorded_release_ticks=10,')
bridge=bridge.replace("scope='Fresh named-camera seed-one tensors with a zero-initialized phase handoff projection and empty Adam.'",
                      "scope='Fresh seed-one tensors and empty Adam; release history selects camera roles for the actor.'")
runtime=once(source('model_runtime.py'),'from actor_phase_routes import with_actor_phase','from actor_phase_routes import with_actor_phase\nfrom actor_release_roles import with_release_roles')
runtime=once(runtime,'m.Agent=with_actor_phase(with_actor_boxes(stable_agent_class(m.Agent)))','m.Agent=with_release_roles(with_actor_phase(with_actor_boxes(stable_agent_class(m.Agent))))')

preflight=source('native_phase_preflight.py').replace('from action_domain_training_bridge import Context,','from stage_discount_bridge import Context,')
preflight=once(preflight,"cp['policy_protocol']==PROTOCOL","cp['policy_protocol']=='Tower_phase_handoff_named_boxes_v1' and spec['policy_protocol']==PROTOCOL")
preflight=once(preflight,"'state':torch.randn(4,22,generator=rng)","'state':torch.cat((torch.randn(4,22,generator=rng),torch.zeros(4,1)),1)")
preflight=once(preflight,"    assert torch.equal(actual,train.get_action(obs,private,deterministic=True))","""    assert torch.equal(actual,train.get_action(obs,private,deterministic=True))
    obs['state'][:,22]=torch.tensor([1.,0.,1.,0.])
    assert train.uses_release_history and evaluate.uses_release_history
    assert torch.equal(train.get_action(obs,private,deterministic=True),evaluate.get_action(obs,private,deterministic=True))
    fixed=train.get_action(obs,private,deterministic=True)
    tr=train.get_action_and_value(obs,action=fixed,private_obs=private)
    er=evaluate.get_action_and_value(obs,action=fixed,private_obs=private)
    assert all(torch.equal(tr[k],er[k]) for k in (1,2,3,4))
""")
phase=once(source('validate_phase_handoff.py'),'"state": torch.zeros(batch, 22)','"state": torch.zeros(batch, 23)')
extras={k:(here/k).read_bytes() for k in ('actor_target_roles.py','actor_release_roles.py','release_history.py','verify_release_history.py','full_task_factory.py')}
extras.update({'model_runtime.py':runtime.encode(),name:bridge.encode(),'native_phase_preflight.py':preflight.encode(),'validate_phase_handoff.py':phase.encode()})
assert digest(bundle['full_task_factory.py'])==digest((here.parents[2]/'transport_research_20261122/phase_handoff_candidate/full_task_factory.py').read_bytes())
for k,v in extras.items():compile(v,k,'exec')
policy_keys=['actor_box_routes.py','actor_phase_routes.py','action_domain_training_bridge.py','model_runtime.py','actor_target_roles.py','actor_release_roles.py','release_history.py','full_task_factory.py']
pins={k:digest(extras[k] if k in extras else bundle[k]) for k in policy_keys}
newfiles={k:base64.b64encode(v).decode() for k,v in extras.items()}
before="\nBLOB=base64.b64encode(zlib.compress(json.dumps(bundle).encode())).decode()"
stage=once(stage,before,"\nbundle.update("+repr(newfiles)+")"+before)
nonce_path=here/'training_nonce.txt'
if not nonce_path.is_file():nonce_path.write_text(uuid.uuid4().hex,'ascii')
nonce_node=next(n for n in ast.walk(ast.parse(stage)) if isinstance(n,ast.keyword) and n.arg=='nonce')
oldnonce=ast.literal_eval(nonce_node.value)
stage=once(stage,'nonce='+repr(oldnonce),'nonce='+repr(nonce_path.read_text('ascii').strip()))
insert="""SPEC.update(policy_protocol=PROTOCOL,policy_source=POLICY,observed_state_width=23,recorded_release_ticks=10)
ROW.update(policy_protocol=PROTOCOL,policy_source=POLICY,task_version='Tower-released-StackCube-roles-v1',
           observed_state_width=23,recorded_release_ticks=10,
           method='From-scratch PPO on complete three-block HOME episodes. After ten released lower-layer observations, reuse moving and support camera roles in the actor. Raw vision supervision, critic, reward, controller, randomization and budget match the parent.')
""".replace('PROTOCOL',repr(protocol)).replace('POLICY',repr(pins))
stage=once(stage,'def sha(b):return',insert+'def sha(b):return')
stage=once(stage,"discount=proof('verify_stage_discount_cpu.py',{})","discount=proof('verify_stage_discount_cpu.py',{})\nrelease=proof('verify_release_history.py',{})")
stage=once(stage,'proofs=dict(discount=discount,','proofs=dict(release_history=release,discount=discount,')
# Keep a measured resource reference from the previous complete shape and attach the new all-upper peak.
a=stage.index("init=Path(SPEC['checkpoint']);write(")
resource="""instrument=Path('/data4/py/diag_tower_release_role_memory_1640_2222_20261126')
measured=json.loads((instrument/'artifacts/MEMORY_RESULT.json').read_bytes())
with (Q/'queue.jsonl').open() as resource_queue:
    resource_row=next(r for r in map(json.loads,resource_queue) if r['id']==instrument.name)
assert resource_row['status']=='completed' and resource_row['exit_code']==0 and measured['passed']
assert measured['resident_physics']==[128,32] and measured['optimizer_updates']==0
lower=measured['readings']['all_lower'];upper=measured['readings']['all_upper']
margin=max(0,upper['torch_peak_reserved_mib']-lower['torch_peak_reserved_mib'])
actual=max(lower['device_used_mib'],upper['device_used_mib'])
ref=dict(ROW['resource_reference'],release_role_measured_mib=actual,upper_increment_over_lower_mib=margin,
         evidence=str(instrument/'artifacts/MEMORY_RESULT.json'),evidence_sha=sha((instrument/'artifacts/MEMORY_RESULT.json').read_bytes()))
ROW.update(measured_peak_mib=max(actual,ROW['measured_peak_mib']+margin),resource_reference=ref)
SPEC['resource_reference']=ref
"""
stage=stage[:a]+resource+stage[a:]
queue=once(queue,"spec['policy_protocol'] == 'Tower_phase_handoff_named_boxes_v1'","spec['policy_protocol'] == "+repr(protocol))
a=queue.index("assert spec['policy_source'] == {")
b=queue.index("assert spec['discount_schedule']",a)
queue=queue[:a]+"assert spec['policy_source']==row['policy_source']=="+repr(pins)+"\nassert spec['observed_state_width']==23 and spec['recorded_release_ticks']==10 and proof['release_history']['partial_reset']\n"+queue[b:]
for label,s in [('stage_release_training',stage),('queue_release_training',queue)]:
    compile(s,label,'exec')
    (here/(label+'.py')).write_text(s,'utf8')
print(job,protocol,pins['full_task_factory.py'])
