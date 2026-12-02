"""Exercise the PPO module loaded by the cold Tower learner, in CPU fixtures."""
import hashlib,json,dis
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from six_stage_training import Context, load_training_module
root=Path(__file__).resolve().parent
spec=json.loads((root/'LONG_SPEC.json').read_bytes())
assert not torch.cuda.is_available()
m=load_training_module(Context(spec,lambda *a,**k:None,lambda *a,**k:None))
assert Path(m.__file__).resolve()==root/'reference/tower_ppo_training.py'
assert hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==spec['effective_ppo_sha256']
assert '_tower_bootstrap' in m.train.__code__.co_names and '_tower_clip_groups' in m.train.__code__.co_names
assert 'clip_grad_norm_' not in m.train.__code__.co_names
done=torch.tensor([False,True,True,True]);term=torch.tensor([False,True,False,True]);trunc=torch.tensor([False,False,True,True])
class Critic:
    def __init__(self): self.calls=[]
    def get_value(self,obs,private):
        self.calls.append(obs['state'][:,0].tolist())
        assert torch.isfinite(private).all() and torch.isfinite(obs['state']).all()
        return private[:,:1]
critic=Critic()
row=torch.tensor([0.,44.,55.,66.])
v=torch.tensor([[4.],[float('nan')],[11.],[float('nan')]])
obs={'state': torch.tensor([[0.],[float('nan')],[2.],[float('nan')]])}
m._tower_bootstrap(row,done,term,trunc,obs,v,critic,torch.device('cpu'))
assert row.tolist()==[0.,0.,11.,0.] and critic.calls==[[2.]]
next_v=torch.tensor([3.,18.,29.,30.])
target=1+.95*((~done).float()*next_v+row)
assert torch.allclose(target,torch.tensor([3.85,1.,11.45,1.]))
m._tower_bootstrap(row,term,term,trunc,obs,v,critic,torch.device('cpu'))
assert critic.calls==[[2.]]
agent=torch.nn.Module()
agent.actor=torch.nn.Linear(1,1,bias=False);agent.critic=torch.nn.Linear(1,1,bias=False)
opt=m._stack_make_optimizer(agent,3e-4)
pa=agent.actor.weight;pc=agent.critic.weight
assert [g['name'] for g in opt.param_groups]==['actor','critic'] and not opt.state
pa.grad=torch.full_like(pa,.25);pc.grad=torch.full_like(pc,1.e8)
a0,c0=m._tower_clip_groups(opt,.5)
protected=pa.grad.item();c=pc.grad.item()
assert protected==.25 and abs(c-.5)<1.e-5 and a0.item()==.25 and c0.item()==1.e8
pa.grad.fill_(1.e8);pc.grad.fill_(.25);m._tower_clip_groups(opt,.5)
assert abs(pa.grad.item()-.5)<1.e-5 and pc.grad.item()==.25
pa.grad.fill_(.25);pc.grad.fill_(1.e8);torch.nn.utils.clip_grad_norm_(agent.parameters(),.5)
shared=pa.grad.item()
assert shared<2.e-9
print(json.dumps(dict(passed=True,CPU_only=True,effective_trainer=spec['effective_ppo_sha256'],
                     mask_order=['continue','terminated','truncated','both'],bootstrap=row.tolist(),
                     td_targets=target.tolist(),value_forward_lanes=critic.calls,
                     actor_gradient_separate=protected,actor_gradient_shared=shared,clipped_critic=c,
                     optimizer_updates=0)))

