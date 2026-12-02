from pathlib import Path
import base64
import hashlib
import runpy
import uuid
here=Path(__file__).resolve().parent
site=here.parent
base=site/'red_topple_1127'
begin='green_postlift_red_topple_s1_2222_20261127_r1'
new='six_stage_contact_s1_2222_20261129_r3'
version='tower_six_stage_contact_v1'
oldversion='tower_green_postlift_red_topple_v1'
def once(text,orig,replacement):
    assert text.count(orig)==1,orig
    return text.replace(orig,replacement)
def save(name,text):
    compile(text,name,'exec')
    (here/name).write_text(text,'utf8')
gate=(site.parent/'transport_research_20261122/phase_handoff_candidate/native_reference_gate.py').read_text('utf8')
gate=once(gate,"VERSION='tower_clean_grasp_visual_v16'","VERSION="+repr(version))
gate=once(gate,' pair_state='," released_snapshot=clone(vars(u._released_lower))\n payments=dict(previous.last_pair_rewards) if had else {}\n pair_state=")
gate=once(gate,'  expected=StackCubeTwoPlacements(u).reward(None,action,info)',"  expected=StackCubeTwoPlacements(u).reward(None,action,{k:v for k,v in info.items() if k!='_six_stage_reward'})")
gate=once(gate,'  if had:\n','  vars(u._released_lower).update(released_snapshot)\n  if had:\n')
gate=once(gate,'   u._stack_pairs=previous','   previous.last_pair_rewards=payments\n   u._stack_pairs=previous')
gate=gate.replace('library_reward_active=True','six_stage_reward_active=True,library_reward_active=False').replace('match original Stack primitive','match the six-stage initial reward')
gate=once(gate,"raise ValueError('actual initial reward does not match the six-stage initial reward')",
             "raise ValueError(('initial six-stage readback mismatch', actual.tolist(), expected.tolist(),u._elapsed_steps.tolist(),u._stack_pairs.last_pair_rewards['collision'].tolist()))")
save('native_reference_gate.py',gate)
stage=(base/'stage.py').read_text('utf8').replace(begin,new).replace(oldversion,version)
nonce_line=next(l for l in stage.splitlines() if l.startswith("nonce="))
stage=once(stage,nonce_line,'nonce='+repr(uuid.uuid4().hex))
payload={}
for name in ['full_task_factory.py','literal_two_placements.py','native_reference_gate.py','six_stage_training.py','verify_six_stage.py']:
    data=(here/name).read_text('utf8').encode()
    payload[name]=base64.b64encode(data).decode()
before="""bundle.update(PAYLOAD)
for key in ('long_entry.py','native_phase_preflight.py'):
    change(key,'from green_carry_training import Context,','from six_stage_training import Context,')
BLOB=base64.b64encode(zlib.compress(json.dumps(bundle).encode())).decode()
SPEC['current_factory_sha256']=module_sha('full_task_factory.py')
for obj in (SPEC,ROW):
    for k in ('qualified_green_lift_controls','upper_clean_carry_from_control'):
        obj.pop(k,None)
    obj.update(reward_version=version,red_topple_gate='ordered_lower_release10',wrong_contact_raw=2.)
    obj['policy_source']['full_task_factory.py']=module_sha('full_task_factory.py')
ROW.update(task_version='Tower-six-stage-contact-v1',method='Ordered open reach, aligned physical close, transport above support and release for red then green. Immediate wrong-contact debit.')
"""
stage=once(stage,'def sha(b):return',before.replace('PAYLOAD',repr(payload))+'\ndef sha(b):return')
start=stage.index("repair=proof(")
end=stage.index("assets=SPEC",start)
stage=stage[:start]+"""phase=proof('validate_phase_handoff.py',{})
reference_ppo=proof('verify_reference_ppo.py',{})
release=proof('verify_release_history.py',{})
six=proof('verify_six_stage.py',{})
"""+stage[end:]
start=stage.index('proofs=dict(qualified_carry=')
end=stage.index("write('CPU_RECIPE_ACCEPTANCE.json',proofs)",start)
stage=stage[:start]+"""proofs=dict(six_stage=six,phase=phase,reference_ppo=reference_ppo,release_history=release,initial=initial,
            assets=counts,passed=True,CPU_only=True)
assert init==WORK/'artifacts/inputs/phase_handoff_step0.pt'
assert SPEC['checkpoint_sha256']==initial['fresh_initializer']['sha256']
for name in ('reference/working_stack_training.py','TRAIN_CONFIG.json','TRAIN_ENV.json','model_runtime.py','actor_target_roles.py','actor_release_roles.py','reference_role_training.py'):
    assert (WORK/name).read_bytes()==(parent/name).read_bytes(),name
"""+stage[end:]
stage=stage[:stage.index('print(json.dumps(dict(id=JOB,passed=True,initial=')]+"""print(json.dumps(dict(id=JOB,passed=True,six_stage=six,initial=initial['fresh_initializer'],assets=counts)))
"""
save('stage.py',stage)
queue=(base/'queue.py').read_text('utf8').replace(begin,new).replace(oldversion,version)
queue=once(queue,"proof['phase']['passed'] and proof['transport']['passed'] and proof['repair']['passed']", "proof['phase']['passed'] and proof['six_stage']['passed']")
factory_hash=hashlib.sha256((here/'full_task_factory.py').read_text('utf8').encode()).hexdigest()
queue=once(queue,'d58b6bb000e563cd47cccb80eab39f83372ad689e9aae9314b1afbd9bc4bafdf',factory_hash)
a=queue.index("assert proof['native_green_carry']")
b=queue.index('assert dispatcher.verified(row)',a)
queue=queue[:a]+"""assert proof['six_stage']['stages']==[1,2,3,4,5,6] and proof['six_stage']['pregrasp_wrong_contact_penalized']
assert row['red_topple_gate']=='ordered_lower_release10' and row['wrong_contact_raw']==2.
"""+queue[b:]
save('queue.py',queue)

