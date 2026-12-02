from pathlib import Path
from types import SimpleNamespace as NS
import hashlib,json,torch
from six_stage_training import Context,PROTOCOL,load_training_module
from model_runtime import load_model_source,tensor_digest
w=Path(__file__).resolve().parent
spec=json.loads((w/'LONG_SPEC.json').read_bytes())
p=w/'artifacts/inputs/phase_handoff_step0.pt';b=p.read_bytes();cp=torch.load(p,map_location='cpu',weights_only=False)
assert hashlib.sha256(b).hexdigest()==spec['checkpoint_sha256']
assert cp['schema']=='tower_phase_handoff_fresh_cpu_v1' and cp['model_step']==cp['optimizer_steps']==0
assert cp['parent_checkpoint'] is None and not cp['optimizer']['state'] and cp['policy_protocol']=='Tower_phase_handoff_named_boxes_v1' and spec['policy_protocol']==PROTOCOL
assert len(cp['agent'])==66 and cp['agent']['phase_to_actor'].shape==(256,1) and not cp['agent']['phase_to_actor'].count_nonzero()
assert cp['architecture']['named_camera_box_features']==20 and cp['architecture']['phase_handoff_actor_input']==1
assert cp['model_digest']==tensor_digest(cp['agent'])
torch.set_num_threads(2);assert not torch.cuda.is_available()
env=NS(unwrapped=NS(single_action_space=NS(shape=(8,))))
rng=torch.Generator().manual_seed(631)
obs={'rgb_0':torch.randint(0,256,(4,128,128,3),dtype=torch.uint8,generator=rng),'state':torch.cat((torch.randn(4,22,generator=rng),torch.zeros(4,1)),1)}
args=('softmax',.2,env,obs,'4',10,5,torch.device('cpu'),0,30,1,1)
keys=dict(critic_use_pi=1,roi_keys=('gripper','cube_a','cube_b','cube_c'))
ctx=Context(spec,lambda *a,**k:None,lambda *a,**k:None)
module=load_training_module(ctx);train=module.Agent(*args,**keys);evaluate=load_model_source().Agent(*args,**keys)
opt=module._stack_make_optimizer(train,.0003)
assert ctx.initialize(train,opt,NS(checkpoint=None))==1 and not opt.state
evaluate.load_state_dict(cp['agent'],strict=True)
assert len(train.state_dict())==66 and train.uses_named_camera_boxes and train.uses_phase_handoff
assert tensor_digest(train.state_dict())==tensor_digest(evaluate.state_dict())==cp['model_digest']
train.eval();evaluate.eval();private=torch.zeros(4,30)
with torch.no_grad():
    expected=evaluate.get_action(obs,private,deterministic=True)
    actual=train.get_action(obs,private,deterministic=True)
    assert torch.equal(actual,expected)
    private[:,28]=1
    assert torch.equal(actual,train.get_action(obs,private,deterministic=True))
    obs['state'][:,22]=torch.tensor([1.,0.,1.,0.])
    assert train.uses_release_history and evaluate.uses_release_history
    assert torch.equal(train.get_action(obs,private,deterministic=True),evaluate.get_action(obs,private,deterministic=True))
    fixed=train.get_action(obs,private,deterministic=True)
    tr=train.get_action_and_value(obs,action=fixed,private_obs=private)
    er=evaluate.get_action_and_value(obs,action=fixed,private_obs=private)
    assert all(torch.equal(tr[k],er[k]) for k in (1,2,3,4))

assert not opt.state and int(torch.count_nonzero(train.phase_to_actor))==0
print(json.dumps(dict(passed=True,CPU_only=True,checkpoint_architecture_tensors=66,named_predicted_box_features=20,phase_handoff_parameter_shape=[256,1],phase_handoff_zero_initialized=True,training_and_evaluation_factories_match=True,private_swap_invariant=True,new_controls=0,new_Adam=0,fresh_initializer=dict(path=str(p),sha256=spec['checkpoint_sha256'],bytes=p.stat().st_size,model_digest=cp['model_digest'],model_step=0,optimizer_steps=0,optimizer_states=0,parent_checkpoint=None))))
