"""Train two independent proprioceptive return heads with continuous-action PPO."""
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from physical import MODES, ROOT, Physical, is_home, make, read, reward

class ReturnPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        # All joint feedback weights start at zero. PPO learns their signs and magnitudes.
        self.feedback=nn.Parameter(torch.zeros(3,7))
        self.grip=nn.Linear(1,1)
        nn.init.zeros_(self.grip.weight);nn.init.constant_(self.grip.bias,-1.0)
        self.log_std=nn.Parameter(torch.tensor([-.95]*7+[-.8]))
        self.critic=nn.Sequential(nn.Linear(22,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
    def mean(self,x):
        feat=x[:,:21].reshape(-1,3,7)
        return torch.cat(((feat*self.feedback).sum(1),self.grip(x[:,21:])),1)
    def distribution(self,x):
        return Normal(self.mean(x),self.log_std.clamp(-3,0).exp())
    def value(self,x):
        return self.critic(x).flatten()

def write(name,obj):
    target=ROOT/name
    temp=target.with_suffix(target.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    temp.replace(target)

def update(model,opt,store,bootstrap,gen):
    xs,actions,oldlp,oldv,rewards=[torch.stack(v) for v in zip(*store)]
    adv=torch.zeros_like(rewards)
    gae=torch.zeros_like(bootstrap);next_v=bootstrap
    for t in reversed(range(len(rewards))):
        gae=rewards[t]+.985*next_v-oldv[t]+.985*.95*gae
        adv[t]=gae;next_v=oldv[t]
    ret=(adv+oldv).flatten()
    a=adv.flatten()
    a=(a-a.mean())/(a.std()+1e-6)
    x=xs.flatten(0,1); z=actions.flatten(0,1); old=oldlp.flatten()
    count=0;kl=0.;stop=False
    for _ in range(6):
        for ids in torch.randperm(len(old),generator=gen,device=x.device).chunk(8):
            dist=model.distribution(x[ids]); lp=dist.log_prob(z[ids]).sum(1)
            diff=lp-old[ids]; ratio=diff.exp()
            kl=float((ratio-1-diff).mean().detach())
            if kl>.045:
                stop=True;break
            actor=-torch.minimum(ratio*a[ids],ratio.clamp(.8,1.2)*a[ids]).mean()
            vloss=(model.value(x[ids])-ret[ids]).square().mean()
            opt.zero_grad();(actor+.3*vloss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step();count+=1
        if stop:break
    return dict(updates=count,last_kl=kl)

def flags(m,counts):
    counts['forbidden'] |= m['contact']
    counts['recontact'] |= m['force']>=.5
    counts['closed_again'] |= counts['open_seen'] & (m['gap']<.075)
    counts['open_seen'] |= m['gap']>=.080
    counts['rollback'] |= m['ext']<.060
    ok=is_home(m)&~counts['forbidden']&~counts['recontact']&~counts['rollback']
    counts['hold']=torch.where(ok,counts['hold']+1,0)
    counts['ever'] |= counts['hold']>=10

def counters(n,dev):
    c={k:torch.zeros(n,dtype=torch.bool,device=dev) for k in ('forbidden','recontact','closed_again','open_seen','rollback','ever')}
    c['hold']=torch.zeros(n,dtype=torch.long,device=dev)
    return c

@torch.no_grad()
def eval_tail(phys,models,indices,tag):
    n=phys.b.num_envs//2
    picks=np.resize(indices,n)
    x=phys.restore(np.tile(picks,2))
    phys.absolute[:n]=True
    m=phys.metrics(); c=counters(2*n,x.device)
    c['open_seen'] |= m['gap']>=.080
    initial=m['error'].clone()
    initial_valid=((m['ext']>=.060)&(m['gap']>=.080)&(m['clear']>=.010)&(m['force']<.5)&~m['contact'])
    trace=[]
    for t in range(200):
        action=torch.cat([models[i].mean(v).tanh() for i,v in enumerate(x.chunk(2))])
        phys.b._step_action(action);x=phys.state();m=phys.metrics();flags(m,c)
        if t%5==0 or t==199:
            trace.append(torch.stack((m['error'],m['gap'],m['speed'],m['clear'],m['ext'],c['hold'].float()),1).cpu().numpy())
    rows={}
    for i,k in enumerate(MODES):
        sl=slice(i*n,i*n+len(indices))
        rows[k]=dict(n=len(indices),indices=list(map(int,indices)),valid_start=int(initial_valid[sl].sum()),
           final=int((c['hold'][sl]>=10).sum()),ever=int(c['ever'][sl].sum()),closed_again=int(c['closed_again'][sl].sum()),
           recontact=int(c['recontact'][sl].sum()),forbidden=int(c['forbidden'][sl].sum()),
           start_error=float(initial[sl].median()),final_error=float(m['error'][sl].median()),
           final_gap=float(m['gap'][sl].median()),final_speed=float(m['speed'][sl].median()))
    assert float(phys.max_mapping_error)<2e-5
    write(tag+'.json',rows);np.savez_compressed(ROOT/(tag+'.npz'),trace=np.stack(trace),picks=picks)
    print(tag,json.dumps(rows),flush=True)
    return rows

def main():
    torch.manual_seed(4431);torch.set_num_threads(2)
    rng=np.random.default_rng(4431)
    env=make(128);env.reset(seed=4431)
    p=Physical(env)
    source=p.bank['source_bank_pick'].cpu().numpy()
    qualified=np.array(read('qualified.json')['qualified_indices'])
    held=qualified[np.isin(source[qualified],[54,66])];train=np.setdiff1d(qualified,held)
    assert len(train)==43 and len(held)==16
    dev=train[np.linspace(0,len(train)-1,16).astype(int)]
    models=[ReturnPolicy().cuda() for _ in MODES]
    models[1].load_state_dict(models[0].state_dict())
    opts=[torch.optim.Adam([dict(params=[m.feedback,*m.grip.parameters(),m.log_std],lr=.003),
                            dict(params=m.critic.parameters(),lr=.001)],eps=1e-5) for m in models]
    gens=[torch.Generator(device='cuda').manual_seed(4100) for _ in MODES]
    initial=eval_tail(p,models,dev,'dev_before')
    note={'split_train':train.tolist(),'split_test':held.tolist(),'start':initial}
    horizon=64;n=64
    for step in range(1,769):
        picks=rng.choice(train,n)
        x=p.restore(np.tile(picks,2));p.absolute[:n]=True
        last=p.metrics()['mean']; batches=[[],[]]
        with torch.no_grad():
            for t in range(horizon):
                act=[];record=[]
                # Common random innovations for matched stochastic exploration.
                noise=torch.randn((n,8),device=x.device)
                for m,v in zip(models,x.chunk(2)):
                    dist=m.distribution(v);z=dist.loc+dist.scale*noise
                    act.append(z.tanh());record.append((v,z,dist.log_prob(z).sum(1),m.value(v)))
                p.b._step_action(torch.cat(act));x=p.state();meas=p.metrics()
                r=reward(meas,last);last=meas['mean']
                for i,rr in enumerate(r.chunk(2)):
                    batches[i].append((*record[i],rr))
            bootstrap=[m.value(v) for m,v in zip(models,x.chunk(2))]
        stats=[update(m,o,buf,v,g) for m,o,buf,v,g in zip(models,opts,batches,bootstrap,gens)]
        assert all(torch.isfinite(w).all() for m in models for w in m.parameters())
        row=dict(round=step,controls_per_arm=step*n*horizon,ppo=stats,healthy=all(s['updates']>0 for s in stats),at=time.time())
        with (ROOT/'health.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if step<=3 or step%16==0: print('PPO',row,flush=True)
        if step in (8,24,48,96,160,256,384,512,768):
            for k,m in zip(MODES,models):
                tmp=ROOT/(k+'.tmp');torch.save(m.state_dict(),tmp);tmp.replace(ROOT/(k+'.pt'))
            res=eval_tail(p,models,dev,'dev_'+str(step))
            if step>=24 and all(v['final']==16 and v['closed_again']==0 and v['valid_start']==16 for v in res.values()): break
    note.update(rounds=step,controls_per_arm=step*n*horizon,held_out=eval_tail(p,models,held,'tail_final'),
                max_controller_error=float(p.max_mapping_error))
    write('learned.json',note);env.close()
if __name__=='__main__': main()

