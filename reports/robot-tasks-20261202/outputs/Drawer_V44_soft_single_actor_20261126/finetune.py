"""Fine-tune two copies of the original V44 actor MLP. Task flags only score actions."""
from copy import deepcopy
from pathlib import Path
import json, os, time
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from physical import ROOT,Physical,front_policy,front_action,ENV
from drawer_ppo_v24 import get_infos
from scene import make_scene,free_cabinet,Score,sensor_obs,features,live_grip,mapping_error

MODES=('absolute','current_delta')
N=128
H=192
ROUNDS=256

class Copy(nn.Module):
    def __init__(self,parent):
        super().__init__()
        self.policy=deepcopy(parent.actor_mean).requires_grad_(True)
        self.value_net=nn.Sequential(deepcopy(parent.critic_representation),deepcopy(parent.critic)).requires_grad_(True)
        self.logstd=nn.Parameter(parent.actor_logstd.detach().clone())
    def value(self,critic_input):
        return self.value_net(critic_input).flatten()
    def dist(self,x):
        return Normal(self.policy(x),self.logstd.clamp(-2.5,-.5).exp())

def ppo_update(model,optimizer,rollout,last_value,generator):
    f,c,a,oldlp,oldvalue,rew=[torch.stack(x) for x in zip(*rollout)]
    advantage=torch.zeros_like(rew);gae=torch.zeros_like(last_value)
    # The curriculum resets after this fixed horizon; bootstrap the truncation from its true final state.
    for t in reversed(range(len(rew))):
        nv=last_value if t==len(rew)-1 else oldvalue[t+1]
        gae=rew[t]+.99*nv-oldvalue[t]+.99*.95*gae
        advantage[t]=gae
    returns=(oldvalue+advantage).flatten();adv=advantage.flatten()
    adv=(adv-adv.mean())/(adv.std()+1e-8)
    f,c,a=[v.flatten(0,1) for v in (f,c,a)]
    oldlp=oldlp.flatten()
    updates=0;kl=0.;stop=False
    for _ in range(4):
        for ids in torch.randperm(len(adv),device=a.device,generator=generator).chunk(16):
            dist=model.dist(f[ids]);lp=dist.log_prob(a[ids]).sum(1);diff=lp-oldlp[ids]
            ratio=diff.exp();kl=float((ratio-1-diff).mean().detach())
            if kl>.035:stop=True;break
            actor=-torch.minimum(ratio*adv[ids],ratio.clamp(.85,1.15)*adv[ids]).mean()
            # Value/actor use independent modules; scale the value residual to keep their gradients separate.
            critic=nn.functional.smooth_l1_loss(model.value(c[ids]),returns[ids])
            optimizer.zero_grad();(actor+critic).backward()
            nn.utils.clip_grad_norm_(model.policy.parameters(),.5)
            nn.utils.clip_grad_norm_(model.value_net.parameters(),1.)
            optimizer.step();updates+=1
        if stop:break
    return dict(updates=updates,kl=kl)

def critic_input(obs,info):
    return torch.cat((obs['state'],get_infos(ENV,info)),dim=1)

@torch.no_grad()
def development(env,p,parent,models,round_id):
    obs,info=env.reset(seed=449911)
    p.absolute[:N//2]=True;p.absolute[N//2:]=False
    score=Score(p)
    for _ in range(240):
        x=features(parent,obs,info)
        action=torch.cat([m.policy(v) for m,v in zip(models,x.chunk(2))])
        obs,_,_,_,info=env.step(action)
        score.step(p,info)
    result={}
    for i,mode in enumerate(MODES):
        ix=slice(i*(N//2),(i+1)*(N//2))
        result[mode]={k:int(v[ix].sum()) for k,v in dict(grasp=score.grasp,opened=score.opened,released=score.released,
                        final=score.hold>=10,displaced=score.moved).items()}
        result[mode]['n']=N//2
        result[mode]['max_base_mm']=float(score.peaks['base'][ix].max()*1000)
    f=ROOT/f'development_{round_id:03d}.json'
    f.write_text(json.dumps(result,indent=2));print('DEVELOPMENT',round_id,result,flush=True)

def main():
    free_cabinet(5.)
    torch.manual_seed(44905);torch.set_num_threads(3)
    rng=np.random.default_rng(44905)
    env=make_scene(N)
    obs,info=env.reset(seed=44905)
    p=Physical(env);assert not torch.as_tensor(p.b.door.fixed_root_link).any()
    parent=front_policy(env,obs)
    models=[Copy(parent).cuda() for _ in MODES]
    opts=[torch.optim.Adam([{'params':m.policy.parameters(),'lr':3e-5},
                            {'params':m.value_net.parameters(),'lr':2e-4},
                            {'params':[m.logstd],'lr':1e-5}],eps=1e-5) for m in models]
    gens=[torch.Generator(device='cuda').manual_seed(44905) for _ in MODES]
    src=p.bank['source_bank_pick'].cpu().numpy()
    groups=p.bank['group'].cpu().numpy()
    train=np.asarray(json.loads((ROOT/'bank_all_qualified.json').read_text())['qualified_indices'])
    train=train[~np.isin(src[train],[54,66])]
    pools={k:train[groups[train]==k] for k in (1,2,4)}
    assert len(pools[4])==43
    first=features(parent,obs,info)
    assert torch.allclose(models[0].policy(first),front_action(parent,obs,info),atol=5e-5)
    schedule=(4,0,2,0,4,1,0,2)
    for r in range(1,ROUNDS+1):
        kind=schedule[(r-1)%len(schedule)]
        obs,info=env.reset(seed=44905+r)
        if p.g is not env.unwrapped.agent.controller.controllers['gripper']:p=Physical(env)
        released=None;opened=None
        if kind:
            pick=rng.choice(pools[kind],N//2)
            p.restore(np.tile(pick,2))
            obs,info=sensor_obs(env)
            m=p.metrics()
            opened=(m['ext']>=.060)&(info['handle_grasped']|((kind==4)&(m['force']<.5)))
            released=opened & (kind==4) & ~info['handle_grasped'] & (m['dist']>=.060)&(m['gap']>=.075)
        p.absolute[:N//2]=True;p.absolute[N//2:]=False
        score=Score(p,opened,released);buf=[[],[]]
        with torch.no_grad():
            for t in range(H):
                x=features(parent,obs,info);c=critic_input(obs,info)
                eps=torch.randn((N//2,8),device=x.device);actions=[];saved=[]
                for model,v,z in zip(models,x.chunk(2),c.chunk(2)):
                    dist=model.dist(v);act=dist.loc+eps*dist.scale
                    actions.append(act);saved.append((v,z,act,dist.log_prob(act).sum(1),model.value(z)))
                # Same actor from frame one to last in each lane, including after physical release.
                action=torch.cat(actions)
                before=live_grip(p)
                obs,native,_,_,info=env.step(action)
                p.max_mapping_error=torch.maximum(p.max_mapping_error,mapping_error(p,before,action))
                m,post,cost=score.step(p,info)
                pre=native.reshape(-1)-cost-.2*(p.b._drawer_velocity().abs()/.12-1).clamp(0,4)
                rr=torch.where(score.opened,1.2+post,pre) + .30*(score.hold>=10).float()
                for i,part in enumerate(rr.chunk(2)):buf[i].append((*saved[i],part))
            last=[m.value(c) for m,c in zip(models,critic_input(obs,info).chunk(2))]
        stats=[ppo_update(m,o,b,v,g) for m,o,b,v,g in zip(models,opts,buf,last,gens)]
        assert all(torch.isfinite(p_).all() for m in models for p_ in m.parameters())
        assert float(p.max_mapping_error)<2e-5
        row=dict(round=r,training_controls_each=r*H*(N//2),reset_group=kind,healthy=all(v['updates']>0 for v in stats),
                 ppo=stats,grasp=[int(v.sum()) for v in score.grasp.chunk(2)],opened=[int(v.sum()) for v in score.opened.chunk(2)],
                 returned=[int((v>=10).sum()) for v in score.hold.chunk(2)],displaced=[int(v.sum()) for v in score.moved.chunk(2)],at=time.time())
        with (ROOT/'health.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if r<=4 or r%8==0:print('FINETUNE',row,flush=True)
        if r in (1,8,32,64,128,192,256):
            for mode,m in zip(MODES,models):
                file=ROOT/(mode+'_actor.pt');tmp=file.with_suffix('.tmp')
                torch.save(m.policy.state_dict(),tmp);tmp.replace(file)
                if r in (32,128,256):torch.save(m.policy.state_dict(),ROOT/(mode+'_actor_r'+str(r)+'.pt'))
        if r in (8,32,64,128,192,256): development(env,p,parent,models,r)
    env.close()
if __name__=='__main__':main()

