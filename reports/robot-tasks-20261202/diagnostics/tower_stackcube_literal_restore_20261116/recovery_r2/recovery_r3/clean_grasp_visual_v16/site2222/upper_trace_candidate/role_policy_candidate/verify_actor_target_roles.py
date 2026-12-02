"""Compare deployed means, PPO likelihood and raw-camera training signals to explicit reference forwards."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import numpy as np
import torch

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--task',required=True,type=Path)
parser.add_argument('--checkpoint',required=True,type=Path)
parser.add_argument('--camera',required=True,type=Path)
parser.add_argument('--report',type=Path)
parser.add_argument('--release-history',action='store_true')
args=parser.parse_args()
sys.path.insert(0,str(args.task.resolve()))
from model_runtime import load_model_source,tensor_digest
from actor_target_roles import with_target_roles
from actor_release_roles import with_release_roles

torch.set_num_threads(2)
torch.manual_seed(37)
with np.load(args.camera,allow_pickle=False) as fixture:
    rgb=torch.from_numpy(fixture['rgb'][[0,20],:4].reshape(8,128,128,3).copy())
    state=torch.from_numpy(fixture['state'][[0,20],:4].reshape(8,22).copy())
obs={'state':state,'rgb_0':rgb}
original_rgb=rgb.clone()
private=torch.randn(8,30)
env=NS(unwrapped=NS(single_action_space=NS(shape=(8,))))
parent=load_model_source().Agent
def model(cls,sample):
    return cls('softmax',.2,env,sample,'4',10,5,torch.device('cpu'),0,30,1,1,critic_use_pi=1,
               roi_keys=('gripper','cube_a','cube_b','cube_c')).eval()
raw=model(parent,obs)
expanded=dict(obs,state=torch.cat((state,torch.zeros(8,1)),1))
candidate=model(with_release_roles(parent),expanded) if args.release_history else model(with_target_roles(parent),obs)
checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
weights=checkpoint.get('agent',checkpoint)
for agent in (raw,candidate):agent.load_state_dict(weights,strict=True)
digest=tensor_digest(raw.state_dict())
assert digest==tensor_digest(candidate.state_dict())

def explicit_view(agent,inputs,priv,active):
    # Independent copy of the previously physics-tested full-batch detector-window formula.
    with torch.no_grad():
        rgb=inputs['rgb_0']
        head=agent.feature_net.extractors['rgb_0'].roi_predictor
        head(rgb.permute(0,3,1,2).float()/255.)
        vis=head.last_vis[:,1:4]
        box=head.last_pred_bboxes_float[:,1:4]/vis.clamp_min(.05)[:,:,None]
        ly,lx,hy,hx=[v[:,:,None,None] for v in box.unbind(2)]
        y=torch.arange(128)[None,None,:,None]
        x=torch.arange(128)[None,None,None,:]
        r,g,b=rgb.to(torch.int16).unbind(-1)
        masks=torch.stack(((r-g>13)&(r-b>13),(b-r>12)&(b-g>10),(g-r>11)&(g-b>10)),1)
        masks &= (y>=ly-3)&(y<=hy+3)&(x>=lx-3)&(x<=hx+3)&(vis[:,:,None,None]>.55)&active[:,None,None,None]
        pixels=rgb.clone()
        for i,axes in enumerate(((2,1,0),(0,2,1),(1,0,2))):
            pixels=torch.where(masks[:,i,:,:,None],rgb[:,:,:,list(axes)],pixels)
        phase=priv.clone()
        phase[active,28]=0
        return {'state':inputs['state'],'rgb_0':pixels},phase

checks=[]
for pattern in ([0]*8,[0,1,0,1,1,0,0,1],[1]*8):
    ready=torch.tensor(pattern).bool()
    private[:,28]=torch.tensor([1,1,0,0,1,0,1,0]) if args.release_history else ready
    inp=dict(obs,state=torch.cat((state,ready[:,None].float()),1)) if args.release_history else obs
    canonical,lower_phase=explicit_view(raw,obs,private,ready)
    with torch.no_grad():
        target=raw.get_action(canonical,lower_phase,deterministic=True)
        mu=candidate.get_action(inp,private,deterministic=True)
        source=raw.get_action(obs,private,deterministic=True)
        finite=lambda x:bool(torch.isfinite(x).all())
        assert torch.allclose(mu,target,rtol=1e-5,atol=4e-6)
        if not any(pattern):assert torch.equal(mu,source)
        action=target+torch.linspace(-.25,.25,64).reshape(8,8)
    orig=raw.get_action_and_value(obs,action=action,private_obs=private)
    native=raw.feature_net.extractors['rgb_0'].roi_predictor
    before=(native.last_pred_bboxes_float.clone(),native.last_vis.clone())
    actual=candidate.get_action_and_value(inp,action=action,private_obs=private)
    distribution=torch.distributions.Normal(target,candidate.actor_logstd.exp())
    goal=distribution.log_prob(action).sum(1)
    assert torch.allclose(actual[1],goal,rtol=1e-5,atol=2e-5)
    for idx in (2,3,4):assert torch.allclose(orig[idx],actual[idx],rtol=1e-6,atol=2e-6),idx
    after=candidate.feature_net.extractors['rgb_0'].roi_predictor
    assert torch.equal(after.last_vis,before[1]) and torch.equal(after.last_pred_bboxes_float,before[0])
    candidate.zero_grad(set_to_none=True)
    loss=-actual[1].mean()
    loss.backward()
    grads=[p.grad for p in candidate.actor_mean.parameters() if p.grad is not None]
    assert grads and all(finite(g) for g in grads) and sum(float(g.norm()) for g in grads)>0
    raw.zero_grad(set_to_none=True)
    explicit=raw.get_action(canonical,lower_phase,deterministic=True)
    reference_loss=-torch.distributions.Normal(explicit,raw.actor_logstd.exp()).log_prob(action).sum(1).mean()
    reference_loss.backward()
    for (name,p),(expected,q) in zip(candidate.actor_mean.named_parameters(),raw.actor_mean.named_parameters()):
        assert name==expected and torch.allclose(p.grad,q.grad,rtol=2e-4,atol=7e-6),name
    with torch.no_grad():
        torch.manual_seed(468)
        sample=candidate.get_action_and_value(inp,private_obs=private)
        torch.manual_seed(468)
        act=candidate.get_action(inp,private)
        assert torch.allclose(sample[0],act,rtol=1e-6,atol=2e-6)
        shuffle=torch.tensor([7,3,2,4,6,1,0,5])
        batched=candidate.get_action_and_value({k:v[shuffle] for k,v in inp.items()},action=act[shuffle],private_obs=private[shuffle])
        err=float((batched[1]-sample[1][shuffle]).abs().max())
        assert err<1e-4 and torch.equal(rgb,original_rgb)
    checks.append(dict(role_rows=sum(pattern),modified_pixels=int((canonical['rgb_0']!=rgb).any(-1).sum()),
        max_mean_error=float((target-mu).abs().max()),max_vs_raw=float((mu-source).abs().max()),shuffled_logratio_error=err))
assert checks[0]['modified_pixels']==0
fresh=(checkpoint.get('model_step')==0 and checkpoint.get('optimizer_steps')==0 and
       checkpoint.get('parent_checkpoint') is None and not checkpoint['optimizer']['state'])
if not fresh:
    assert checks[-1]['modified_pixels']>0 and checks[-1]['max_vs_raw']>1e-4
assert digest==tensor_digest(candidate.state_dict()) and candidate._role_inputs is None and candidate._actor_phase is None
report=dict(model=digest,fresh_initializer=fresh,recorded_handoff=args.release_history,actor_params_unchanged=True,checks=checks,raw_critic_aux_and_roi_match=True,optimizer_updates=0,
            camera_sha=hashlib.sha256(args.camera.read_bytes()).hexdigest())
if args.report:args.report.write_text(json.dumps(report,indent=2),'utf8')
print(json.dumps(report))
