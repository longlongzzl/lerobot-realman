"""Measure exclusive-card memory with both native environments and an all-upper PPO minibatch."""
import ast
from pathlib import Path

here=Path(__file__).resolve().parent
src=(here/'queue_release_physical_check.py').read_text('utf8')
def once(s,a,b):
    assert s.count(a)==1,a[:150]
    return s.replace(a,b)
files=next(n.value for n in ast.parse(src).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='files')
old=next(ast.literal_eval(v) for k,v in zip(files.keys,files.values) if k.value=='long_entry.py')
head=old[:old.index('def test_donor_handoff(')]
head=once(head,'def make_env():','def make_env(count):')
head=once(head,'num_envs=32','num_envs=count')
body=head+"""
from time import monotonic
import math
def memory():
    torch.cuda.synchronize()
    free,total=torch.cuda.mem_get_info()
    return dict(device_used_mib=math.ceil((total-free)/2**20),device_total_mib=int(total//2**20),
                torch_peak_allocated_mib=math.ceil(torch.cuda.max_memory_allocated()/2**20),
                torch_peak_reserved_mib=math.ceil(torch.cuda.max_memory_reserved()/2**20))
start=monotonic()
train_env=make_env(128)
eval_env=make_env(32)
try:
    obs,info=train_env.reset(seed=378293,options={'reconfigure':True})
    eval_obs,_=eval_env.reset(seed=378294,options={'reconfigure':True})
    assert obs['state'].shape==(128,23) and eval_obs['state'].shape==(32,23)
    assert not obs['state'][:,22].any() and not eval_obs['state'][:,22].any()
    device=train_env.unwrapped.device
    priv=annotate(train_env.unwrapped,info)['full_private_state']
    inputs={k:obs[k] for k in ('state','rgb_0')}
    cls=with_release_roles(load_model_source().Agent)
    agent=cls('softmax',.2,train_env,inputs,'4',10,5,device,0,30,1,1,critic_use_pi=1,
        roi_keys=('gripper','cube_a','cube_b','cube_c')).to(device)
    cp=torch.load(spec['checkpoint'],map_location='cpu',weights_only=False)
    agent.load_state_dict(cp['agent'],strict=True)
    assert tensor_digest(agent.state_dict())==spec['model_digest']
    saved=cp['optimizer']['state']
    moments=[v[name].to(device) for v in saved.values() for name in ('exp_avg','exp_avg_sq')]
    assert len(moments)==2*len(saved) and len(saved)>=60
    scratch_bytes=sum(t.numel()*t.element_size() for t in moments)//2
    scratch=torch.empty(scratch_bytes,dtype=torch.uint8,device=device)
    del cp
    minibatch={k:v.repeat((3,)+(1,)*(v.ndim-1)) for k,v in inputs.items()}
    private=priv.repeat(3,1)
    taken=torch.zeros(384,8,device=device)
    advantages=torch.linspace(-1.,1.,384,device=device)
    assert minibatch['state'].shape==(384,23) and private.shape==(384,30)
    readings={}
    for name,high in [('all_lower',0),('all_upper',1)]:
        minibatch['state'][:,22]=high
        agent.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _,lp,entropy,v,tcl,_=agent.get_action_and_value(minibatch,action=taken,private_obs=private,adv=advantages)
        head=agent.feature_net.extractors['rgb_0'].roi_predictor
        aux=head.last_vis.mean()+head.last_pred_bboxes_float.float().square().mean()*1e-4
        loss=-(lp*advantages).mean()+.5*v.square().mean()+tcl.mean()+aux-.001*entropy.mean()
        assert bool(torch.isfinite(loss))
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(agent.parameters(),1.)
        assert bool(torch.isfinite(norm)) and float(norm)>0
        readings[name]=memory()
        del lp,entropy,v,tcl,aux,loss,norm
    assert tensor_digest(agent.state_dict())==spec['model_digest']
    result=dict(passed=True,resident_physics=[128,32],sampled_controls=0,optimizer_updates=0,
        input='128 rendered HOME states repeated to size 384 with the recorded handoff field set low or high',
        native_Adam_moment_tensors=len(moments),additional_scratch_mib=math.ceil(scratch.numel()/2**20),
        readings=readings,elapsed=monotonic()-start,model=spec['model_digest'])
    (art/'MEMORY_RESULT.json').write_text(json.dumps(result,allow_nan=False))
finally:
    eval_env.close()
    train_env.close()
    torch.cuda.synchronize()
(art/'TEARDOWN_READY.json').write_text(json.dumps(dict(done=True)))
os._exit(0)
"""
compile(body,'role_batch_memory','exec')
src=once(src,repr(old),repr(body))
src=once(src,"JOB='diag_tower_release_role_policy_1640_2222_20261126'","JOB='diag_tower_release_role_memory_1640_2222_20261126'")
a=src.index("method='From HOME");b=src.index('deterministic=True',a)
src=src[:a]+"""method='Isolated GPU memory measurement with 128 training and 32 evaluation environments, recorded optimizer moment tensors, and lower and upper backward passes on a 384-row minibatch; no optimizer step.',seed=378293,"""+src[b:]
src=once(src,'evaluation_episodes=256','evaluation_episodes=0')
compile(src,'queue_memory','exec')
(here/'queue_memory_check.py').write_text(src,'utf8')
