"""Replay the measured 10-control handoff through the real environment observation and shared PPO actor."""
import ast
import hashlib
import json
from pathlib import Path

here=Path(__file__).resolve().parent
research=here.parents[2]/'transport_research_20261122'
source=(here/'queue_physical_check.py').read_text('utf8')
proof=json.loads((here/'native_release_cpu_check.result.json').read_bytes())['data']
assert proof['recorded_handoff'] and proof['history']['passed'] and proof['raw_critic_aux_and_roi_match']
def once(text,a,b):
    assert text.count(a)==1,a[:100]
    return text.replace(a,b)
files=next(n.value for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='files')
old=next(ast.literal_eval(v) for k,v in zip(files.keys,files.values) if k.value=='long_entry.py')
s=once(old,'from actor_target_roles import with_target_roles','from actor_release_roles import with_release_roles, robot_observation')
s=s.replace('stateless_roles','release_roles')
s=once(s,"donor.get_action(input_obs,","donor.get_action(robot_observation(input_obs),")
s=once(s,"            phase_now=info['full_private_state'][:,28]>.5","""            phase_now=input_obs['state'][:,22]>.5
            assert torch.equal(phase_now,u._released_lower.ready)""")
s=once(s,'[after,phase_now,selected,',"[after,info['full_private_state'][:,28],selected,")
s=once(s,'(a[:,:7]-b[:,:7]).norm(dim=1)],dim=1)','(a[:,:7]-b[:,:7]).norm(dim=1),phase_now],dim=1)')
s=once(s,"'jaw_before','jaw_after','arm_delta']","'jaw_before','jaw_after','arm_delta','recorded_ready']")
s=once(s,"net=load_model_source().Agent('softmax',.2,env,{k:obs[k] for k in ('rgb_0','state')}",
       "net=load_model_source().Agent('softmax',.2,env,robot_observation({k:obs[k] for k in ('rgb_0','state')})")
s=once(s,'cls=with_target_roles(load_model_source().Agent)','cls=with_release_roles(load_model_source().Agent)')
compile(s,'release_role_native','exec')
source=once(source,repr(old),repr(s))
source=once(source,"JOB='diag_tower_stateless_role_policy_1640_2222_20261126'","JOB='diag_tower_release_role_policy_1640_2222_20261126'")
source=once(source,"modes=['new_upper','stateless_roles']","modes=['new_upper','release_roles']")
a=source.index('verified_module=');b=source.index("files.update({'recipe.json'",a)
hashfile=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
expected={name:hashfile(here/name) for name in ('actor_target_roles.py','actor_release_roles.py','release_history.py','full_task_factory.py')}
source=source[:a]+"""verified_dir=Path('/data4/py/diag_tower_verify_release_roles_1640_2222_20261126')
assert sha(D/'full_task_factory.py')==%r
for name,digest in %r.items():
    path=verified_dir/name
    assert sha(path)==digest
    files[name]=path.read_text()
(W/'inputs').mkdir(parents=True,exist_ok=True)
original_tower=D/'inputs/tower4_env.py'
local_tower=W/'inputs/tower4_env.py'
if not local_tower.exists():shutil.copyfile(original_tower,local_tower)
assert sha(original_tower)==sha(local_tower) and not os.path.samefile(original_tower,local_tower)
"""%(hashfile(research/'phase_handoff_candidate/full_task_factory.py'),expected)+source[b:]
source=once(source,'pins={k:sha(W/k) for k in files}','pins={k:sha(W/k) for k in files}\npins[str(local_tower)]=sha(original_tower)')
a=source.index("method='Frozen candidate");b=source.index('deterministic=True',a)
source=source[:a]+"""method='From HOME, compare the native PPO policy with the same actor using the ten-control release history emitted by the real environment and stored beside each observation.',seed=839117,"""+source[b:]
compile(source,'queue_release_physical','exec')
(here/'queue_release_physical_check.py').write_text(source,'utf8')

score=(here/'score_physical_check.py').read_text('utf8')
score=score.replace('diag_tower_stateless_role_policy_1640_2222_20261126','diag_tower_release_role_policy_1640_2222_20261126').replace('stateless_roles','release_roles')
score=once(score,"assert np.array_equal(ps[1]['select_roles'][:,i],ps[1]['phase_orig'][:,i])",
    "assert np.array_equal(ps[1]['select_roles'][:,i],ps[1]['recorded_ready'][:,i])")
score=once(score,"            live=h['active']>.5","""            live=h['active']>.5
            phase=p['phase_orig']>.5
            ready=np.maximum.accumulate(np.convolve(phase.astype(int),np.ones(10,dtype=int),'full')[:len(phase)]>=10)
            assert np.array_equal(ready[live],p['recorded_ready'][live]>.5)
""")
compile(score,'score_release_physical','exec')
(here/'score_release_physical_check.py').write_text(score,'utf8')
