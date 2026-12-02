"""Base the one policy change on the stronger original fixed-discount Stack reference."""
import ast
import base64
import hashlib
import json
from pathlib import Path

here=Path(__file__).resolve().parent
generic='released_stack_roles_s1_2222_20261126_r1'
new='released_stack_roles_ref095_s1_2222_20261126_r1'
def once(s,a,b):
    assert s.count(a)==1,a[:120]
    return s.replace(a,b)
stage=(here/'stage_release_training.py').read_text('utf8').replace(generic,new)
queue=(here/'queue_release_training.py').read_text('utf8').replace(generic,new)
bridge=(here/'reference_role_training.py').read_bytes()
compile(bridge,'reference_role_training','exec')
check="""from pathlib import Path
import hashlib,json
import action_domain_training_bridge as native
import reference_role_training as selected
from full_training_bridge import SOURCE_SHA
import torch
root=Path(__file__).resolve().parent
parent=Path('/data4/py/codex_tower_phase_handoff_s1_2222_20261123_r3')
assert not torch.cuda.is_available() and selected.load_training_module is native.load_training_module
for name in ('reference/working_stack_training.py','full_training_bridge.py','TRAIN_CONFIG.json','TRAIN_ENV.json','literal_two_placements.py'):
    assert (root/name).read_bytes()==(parent/name).read_bytes(),name
assert hashlib.sha256((root/'reference/working_stack_training.py').read_bytes()).hexdigest()==SOURCE_SHA
cfg=json.loads((root/'TRAIN_CONFIG.json').read_bytes())['trainer_args']
assert cfg['gamma']==cfg['gae_lambda']==.95 and not cfg['finite_horizon_gae']
assert all(not (root/p).is_file() for p in ['stage_discount_bridge.py','stage_return_discount.py'])
print(json.dumps(dict(passed=True,CPU_only=True,gamma=.95,gae_lambda=.95,stock_trainer_hash=SOURCE_SHA,
    same_ppo_trainer_entry=True,same_reward=True,same_environment_configuration=True)))
"""
patch="""for k in ['long_entry.py','native_phase_preflight.py']:
    original=base64.b64decode(bundle[k]).decode()
    assert original.count('from stage_discount_bridge import Context,')==1
    bundle[k]=base64.b64encode(original.replace('from stage_discount_bridge import Context,','from reference_role_training import Context,').encode()).decode()
for k in ['stage_return_discount.py','stage_discount_bridge.py','verify_stage_discount_cpu.py']:
    del bundle[k]
"""
for name,data in [('reference_role_training.py',bridge),('verify_reference_ppo.py',check.encode())]:
    patch+='bundle[%r]=%r\n'%(name,base64.b64encode(data).decode())
patch+="BLOB=base64.b64encode(zlib.compress(json.dumps(bundle).encode())).decode()\n"
i=stage.index('SPEC={')
stage=stage[:i]+patch+stage[i:]
i=stage.index('def sha(b):return')
stage=stage[:i]+"""for k in ('discount_schedule','support_threshold_N','streak','lower_lambda','upper_lambda'):
    SPEC.pop(k,None);ROW.pop(k,None)
SPEC.update(ppo_gamma=.95,ppo_gae_lambda=.95,ppo_reference='original_R3')
ROW.update(ppo_gamma=.95,ppo_gae_lambda=.95,ppo_reference='original_R3')
ROW['method']='From-scratch fixed-discount Stack-reference PPO with a recorded ten-control release handoff. Use the same learned pickup/support image roles for both physical placements from HOME.'
"""+stage[i:]
stage=once(stage,"discount=proof('verify_stage_discount_cpu.py',{})","reference_ppo=proof('verify_reference_ppo.py',{})")
stage=once(stage,'release_history=release,discount=discount,','release_history=release,reference_ppo=reference_ppo,')
a=queue.index("assert spec['discount_schedule']")
b=queue.index('assert dispatcher.verified(row)',a)
queue=queue[:a]+"""assert spec['ppo_gamma']==spec['ppo_gae_lambda']==row['ppo_gamma']==row['ppo_gae_lambda']==.95
assert spec['ppo_reference']==row['ppo_reference']=='original_R3' and proof['reference_ppo']['same_ppo_trainer_entry']
assert proof['release_history']['passed'] and spec['observed_state_width']==23 and spec['recorded_release_ticks']==10
"""+queue[b:]
for name,body in [('stage_reference_training',stage),('queue_reference_training',queue)]:
    compile(body,name,'exec')
    (here/(name+'.py')).write_text(body,'utf8')
