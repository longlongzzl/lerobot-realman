"""Build an isolated fresh recipe. Queue submission is a separate operation."""
import base64
from pathlib import Path

here = Path(__file__).resolve().parent
parent_suffix = 'released_stack_roles_ref095_s1_2222_20261126_r1'
suffix = 'green_postlift_stack_s1_2222_20261126_r1'
parent_path = '/data4/py/codex_tower_'+parent_suffix
stage=(here.parent/'stage_reference_training.py').read_text('utf8').replace(parent_suffix,suffix)
queue=(here.parent/'queue_reference_training.py').read_text('utf8').replace(parent_suffix,suffix)
version='tower_green_postlift_stack_v1'

def once(s,old,new):
    assert s.count(old)==1,old[:160]
    return s.replace(old,new)

edit_bundle = """
parent=Path(PARENT_PATH)
version=VERSION_LABEL
def change(name,old,new):
    s=base64.b64decode(bundle[name]).decode()
    assert s.count(old)==1,(name,old)
    body=s.replace(old,new)
    compile(body,name,'exec')
    bundle[name]=base64.b64encode(body.encode()).decode()
def module_sha(name):
    return hashlib.sha256(base64.b64decode(bundle[name])).hexdigest()
assert module_sha('literal_two_placements.py')=='8ad1dc4e90b13d0f70308f138471ebb2f1f3d6a6efaafbe8e95f328402c19145'
for k in ('long_entry.py','native_phase_preflight.py'):
    change(k,'from reference_role_training import Context,','from green_carry_training import Context,')
change('action_domain_training_bridge.py',"REWARD='tower_phase_handoff_v1'",'REWARD='+repr(version))
change('native_reference_gate.py',"VERSION='tower_stack_release_handoff_v19'",'VERSION='+repr(version))
change('full_task_contract.py',"REWARD_VERSION = 'tower_stack_release_handoff_v19'",'REWARD_VERSION = '+repr(version))
change('cpu_reference_parity.py','ab=StackCubePair(env,','from release_history import ReleaseHistory\\nenv._elapsed_steps=env.elapsed_steps\\nenv._released_lower=ReleaseHistory(env._elapsed_steps)\\nab=StackCubePair(env,')
# The stock startup readback restores mutable diagnostic history as well as the reward counters.
change('native_reference_gate.py',' old=clone(vars(previous))if had else None',' old=clone(vars(previous))if had else None\\n upper_snapshot=(previous.upper_carry.qualified_at.clone(),clone(vars(previous.upper_carry.lifts))) if had else None')
change('native_reference_gate.py','   u._stack_pairs=previous','   previous.upper_carry.qualified_at,history=upper_snapshot\\n   vars(previous.upper_carry.lifts).update(history)\\n   u._stack_pairs=previous')
for k in ('verify_reference_ppo.py',):
    change(k,"'TRAIN_ENV.json','literal_two_placements.py'","'TRAIN_ENV.json'")
    change(k,'same_reward=True','unchanged_ppo_and_actor=True')
""".replace('PARENT_PATH',repr(parent_path)).replace('VERSION_LABEL',repr(version))
for filename in ('green_carry_reward.py','literal_two_placements.py','verify_green_carry.py','green_carry_training.py'):
    code=(here/filename).read_text('utf8')
    if filename=='verify_green_carry.py':
        code=once(code,'Path(sys.argv[1])','Path(sys.argv[1] if len(sys.argv)>1 else '+repr(parent_path)+')')
    compile(code,filename,'exec')
    edit_bundle += 'bundle[%r]=%r\n'%(filename,base64.b64encode(code.encode()).decode())
edit_bundle += "BLOB=base64.b64encode(zlib.compress(json.dumps(bundle).encode())).decode()\n"
stage=once(stage,'def sha(b):return',edit_bundle+"""
nonce='2ce348d846154407a815f1737dc07dc2'
for obj in (SPEC,ROW):
    obj.update(reward_version=version,qualified_green_lift_controls=10,upper_clean_carry_from_control=11)
    obj['policy_source']['action_domain_training_bridge.py']=module_sha('action_domain_training_bridge.py')
SPEC.update(nonce=nonce,current_factory_sha256=module_sha('full_task_factory.py'))
ROW.update(task_version='Tower-released-roles-green-postlift-stack-v1',
           method='Fresh seed-one HOME PPO. After a ten-control supported green lift, use the same carry target and distance coefficient as the red StackCube subtask. Keep the stock upper pose and release credit.')
for obj in (ROW['env'],SPEC['queue_environment']):
    if 'TOWER_LONG_NONCE' in obj:obj['TOWER_LONG_NONCE']=nonce
def sha(b):return""")
stage=once(stage,"carry=transport\n","green=proof('verify_green_carry.py',{})\ncarry=green\n")
stage=once(stage,'proofs=dict(release_history=', 'proofs=dict(qualified_carry=green,release_history=')
stage=once(stage,'handoff=phase,carry=transport,','handoff=phase,carry=green,')
stage=once(stage,"initial=initial['fresh_initializer'],carry=carry,", "initial=initial['fresh_initializer'],carry=green,")
proof_check="""
parity_work=Path('/data4/py/diag_tower_lifted_transport_parity_1640_2222_20261126')
with (Q/'queue.jsonl').open() as f:
    parity_row=next(x for x in map(json.loads,f) if x['id']==parity_work.name)
assert parity_row['status']=='completed' and parity_row['exit_code']==0
assert (parity_work/'artifacts/TEARDOWN_READY.json').exists()
for name in ('literal_two_placements.py','green_carry_reward.py'):
    assert (WORK/name).read_bytes()==(parity_work/name).read_bytes(),name
rep=json.loads((parity_work/'artifacts/REPORT.json').read_bytes())
assert len(rep['scenes'])==4 and rep['optimizer_steps']==rep['training_steps']==0
native_counts=list(map(sum,zip(*(x['parity_counts'] for x in rep['scenes']))))
assert native_counts[1]>0 and native_counts[3]>0 and native_counts[4]>0 and native_counts[5]==0
assert max(x['max_abs_error'] for x in rep['scenes'])<2e-6
proofs['native_green_carry']=dict(episodes=128,active=native_counts[0],changed_branch=native_counts[1],top_pose=native_counts[3],
    tower_stable_controls=native_counts[4],unexpected=native_counts[5],report_sha256=sha((parity_work/'artifacts/REPORT.json').read_bytes()))
for name in ('reference/working_stack_training.py','TRAIN_CONFIG.json','TRAIN_ENV.json','model_runtime.py','actor_target_roles.py','actor_release_roles.py','full_task_factory.py','reference_role_training.py'):
    assert (WORK/name).read_bytes()==(parent/name).read_bytes(),name
"""
stage=once(stage,"write('CPU_RECIPE_ACCEPTANCE.json',proofs)",proof_check+"\nwrite('CPU_RECIPE_ACCEPTANCE.json',proofs)")
queue=once(queue,"== 'tower_phase_handoff_v1'","== "+repr(version))
queue=once(queue,'picked = visible[0]','picked = next((gpu for gpu in visible if gpu != 1), visible[0])')
original_bridge_sha='466ba97fd657cc70c5b52207bff73fae8a85fbbc8e1e8baaac2bdb55b82fc50b'
verify_bridge="""before=(Path(PARENT)/'action_domain_training_bridge.py').read_bytes()
assert hashlib.sha256(before).hexdigest()==OLD_SHA
assert before.count(b"REWARD='tower_phase_handoff_v1'")==1
after=before.replace(b"REWARD='tower_phase_handoff_v1'",b"REWARD='tower_green_postlift_stack_v1'")
assert after==(WORK/'action_domain_training_bridge.py').read_bytes()
bridge_sha=hashlib.sha256(after).hexdigest()
""".replace('PARENT',repr(parent_path)).replace('OLD_SHA',repr(original_bridge_sha))
queue=once(queue,repr(original_bridge_sha),'bridge_sha')
queue=once(queue,"assert spec['policy_source']",verify_bridge+"assert spec['policy_source']")
queue=once(queue,'assert dispatcher.verified(row)',"""assert proof['native_green_carry']['unexpected']==0 and proof['qualified_carry']['lower_and_release_unchanged']
assert proof['qualified_carry']['source_transport_matches'] and row['upper_clean_carry_from_control']==11
assert dispatcher.verified(row)""")
for name,text in [('stage_green_training',stage),('queue_green_training',queue)]:
    compile(text,name,'exec')
    (here/(name+'.py')).write_text(text,'utf8')

preserve=(here.parent/'preserve_reference_weights.py').read_text('utf8').replace(parent_suffix,suffix)
preserve=once(preserve,'released_roles_ref095_checkpoints_2222_20261126','green_postlift_checkpoints_2222_20261126')
preserve=once(preserve,"assert ev['episodes']==256","assert ev['episodes']==256 and ev['reward_version']=="+repr(version))
preserve=once(preserve,'if not (upper or ev[\'success\'] or grip or lift or lower):',"""logs=[json.loads(x) for x in (native/'UPPER_TRAINING_EXPOSURE.jsonl').read_bytes().splitlines()]
now=next(x['counts'] for x in logs if x['iteration']==it)
past=next((x['counts'] for x in reversed(logs) if x['iteration']<it),{})
sampled=next((k for k in ('stable_tower','released_top_pose','held_top_pose','within_xy20','clean_carry')
              if now[k]>past.get(k,0)),None)
if not (upper or ev['success'] or grip or lift or lower or sampled):""")
preserve=once(preserve,"label=next(name for name,count in events if count)",
              "label=next((name for name,count in events if count),'sampled_'+str(sampled))")
preserve=once(preserve,"if upper or ev['success'] or grip or lift:","if upper or ev['success'] or grip or lift or sampled:")
preserve=once(preserve,'lower_and_green_grip=grip,lower_and_green_lift=lift,',
              'lower_and_green_grip=grip,lower_and_green_lift=lift,sampled_stage=sampled,sampled_totals=now,')
start=preserve.index("base=Path('/data4/py')")
imports,body=preserve[:start],preserve[start:]
body=body.replace('raise SystemExit(0)','return')
before,locked=body.split("lock=(folder/'.snapshot.lock').open('a')\nfcntl.flock(lock, fcntl.LOCK_EX)\n",1)
from textwrap import indent
body=before+"with (folder/'.snapshot.lock').open('a') as lock:\n"
body+=indent("""try:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:
    print(json.dumps(dict(status='snapshot_busy',iteration=it)))
    return
"""+locked,'    ')
preserve=imports+'def preserve():\n'+indent(body,'    ')+'\npreserve()\n'
preserve=once(preserve,'import tempfile','import tempfile\nfrom textwrap import dedent')
preserve=once(preserve,"'-c',guard,str(probe)","'-c',dedent(guard),str(probe)")
import ast
from textwrap import dedent
guard_script=next(node.value for node in ast.walk(ast.parse(preserve)) if isinstance(node,ast.Constant)
                  and isinstance(node.value,str) and 'from model_runtime import tensor_digest' in node.value)
compile(dedent(guard_script),'cpu_checkpoint_digest','exec')
compile(preserve,'preserve_carry_weights','exec')
(here/'preserve_carry_weights.py').write_text(preserve,'utf8')

finish=(here.parent/'verify_reference_finished.py').read_text('utf8').replace(parent_suffix,suffix)
finish=once(finish,'codex_tower_phase_handoff_s1_2222_20261123_r3', 'codex_tower_'+parent_suffix)
finish=once(finish,"assert final['model_digest']==learner['model']","""assert final['model_digest']==learner['model']
assert final['reward_version']==result['reward_version']=='tower_green_postlift_stack_v1'
upper=json.loads((n/'UPPER_TRAINING_EXPOSURE.jsonl').read_bytes().splitlines()[-1])
assert upper['observed_controls']==upper['model_step']==29995008""")
finish=once(finish,'gate=gate,baseline_final=original','gate=gate,upper_exposure=upper,baseline_final=original')
compile(finish,'verify_carry_finished','exec')
(here/'verify_carry_finished.py').write_text(finish,'utf8')
