"""A simulation-only Pick policy adapter. Runtime inputs are joint and drive state, gripper and wrist proprioception."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
DEVELOPMENT=ROOT.parent/'pick_home_joint_target_ramp_20261201'
GATE_SEEDS=(942611,942612)
ACTION_SEEDS=(817051,817052)
TEST_SEEDS=(942621,942622,942623)
PARENT_SHA='8471e2804ad818e425804d505bf25fb42409a2cd6943ce19ce6fe7bd6f6d7215'


def save(name,v):
    p=ROOT/name
    t=p.with_suffix('.pending')
    t.write_text(json.dumps(v,allow_nan=False))
    t.replace(p)


def features(q,home,target,velocity,g,wrist,last_grip):
    return torch.cat((q-home,target-q,velocity,g[...,None],wrist[...,None],last_grip.clamp(-1,1)[...,None]),-1)


def gate_net(n):
    return nn.Sequential(nn.Linear(n,48),nn.Tanh(),nn.Linear(48,24),nn.Tanh(),nn.Linear(24,1))


def raw_data(mode,seed):
    path=DEVELOPMENT/f'{mode}_{seed}.npz'
    with np.load(path) as f:
        return torch.tensor(f['values']),torch.tensor(f['q_home'])


def fit():
    torch.manual_seed(4101)
    torch.set_num_threads(2)
    xs,ys=[],[]
    for seed in GATE_SEEDS:
        v,home=raw_data('parent',seed)
        q=v[:,:,:7]
        x=features(q[1:],home[None,:,:],v[1:,:,7:14],q[1:]-q[:-1],
                   v[1:,:,31],v[1:,:,29],v[1:,:,27])
        clear=v[:,:,25].bool()
        runs=torch.zeros_like(clear[0],dtype=torch.long)
        labels=[]
        for frame in clear:
            runs=torch.where(frame,runs+1,0)
            labels.append(runs>=10)
        y=torch.stack(labels)[1:]
        xs.append(x[::2].reshape(-1,x.shape[-1]));ys.append(y[::2].flatten())
    x=torch.cat(xs); label=torch.cat(ys)
    mean=x.mean(0); std=x.std(0).clamp_min(.008)
    z=((x-mean)/std).clamp(-8,8)
    positive=label.nonzero().flatten();negative=(~label).nonzero().flatten()
    assert min(len(positive),len(negative))>200
    gate=gate_net(x.shape[-1])
    opt=torch.optim.AdamW(gate.parameters(),lr=.002,weight_decay=.001)
    for _ in range(250):
        sample=torch.cat((positive[torch.randint(len(positive),(256,))],negative[torch.randint(len(negative),(256,))]))
        loss=nn.functional.binary_cross_entropy_with_logits(gate(z[sample]).flatten(),label[sample].float())
        opt.zero_grad();loss.backward();opt.step()
    # Fit a shared scalar readout to the demonstrated normalized target-increment action.
    ds,acts,grips=[],[],[]
    for seed in ACTION_SEEDS:
        v,home=raw_data('collect',seed)
        mask=v[:-1,:,26].bool() & v[:-1,:,25].bool()
        ds.append((home[None,:,:]-v[:-1,:,7:14])[mask].flatten())
        acts.append(v[1:,:,14:21][mask].flatten())
        grips.append(v[1:,:,27][mask])
    d=torch.cat(ds).clamp(-.12,.12);y=torch.cat(acts)
    knots=torch.linspace(-.12,.12,49)
    u=(d+.12)/.005
    k=u.floor().long().clamp(0,47)
    frac=(u-k).clamp(0,1)
    basis=torch.zeros(len(d),49)
    idx=torch.arange(len(d))
    basis[idx,k]=1-frac; basis[idx,k+1]=frac
    I=torch.eye(49)
    # Smooth over unvisited bins; regularization also makes the fit well defined.
    delta=I[:-1]-I[1:]
    table=torch.linalg.solve(basis.T@basis+.01*delta.T@delta+1e-5*I,basis.T@y).clamp(-1,1)
    grip=float(torch.cat(grips).mean())
    bundle=dict(gate=gate.state_dict(),normalization_mean=mean,normalization_std=std,
                knots=knots,table=table,grip=grip,threshold=.85,persistence=3,parent_sha=PARENT_SHA)
    torch.save(bundle,ROOT/'home_adapter.pt')
    return dict(gate_positives=len(positive),gate_negatives=len(negative),joint_labels=len(d),
                grip_labels=sum(len(a) for a in grips),grip=grip,
                action_fit_mae=float((basis@table-y).abs().mean()),gate_train_loss=float(loss.detach()),
                gate_scenes=list(GATE_SEEDS),arm_scenes=list(ACTION_SEEDS))


class HomeAdapter:
    def __init__(self,checkpoint,device):
        d=torch.load(checkpoint,weights_only=True,map_location=device)
        self.mean=d['normalization_mean'];self.std=d['normalization_std']
        self.gate=gate_net(len(self.mean)).to(device).eval()
        self.gate.load_state_dict(d['gate'])
        self.threshold=d['threshold'];self.persistence=d['persistence']
        self.table=d['table'];self.knots=d['knots'];self.grip=d['grip']

    def ready(self,x):
        return self.gate(((x-self.mean)/self.std).clamp(-8,8)).flatten().sigmoid()>=self.threshold

    def action(self,home,target):
        delta=(home-target).clamp(self.knots[0],self.knots[-1])
        step=(self.knots[-1]-self.knots[0])/(len(self.knots)-1)
        u=(delta-self.knots[0])/step
        k=u.floor().long().clamp(0,len(self.knots)-2)
        frac=(u-k).clamp(0,1)
        arm=self.table[k]*(1-frac)+self.table[k+1]*frac
        return torch.cat((arm,torch.full_like(arm[:,:1],self.grip)),-1)


@torch.no_grad()
def trial(agent,env,adapter,mode,seed):
    torch.manual_seed(seed)
    obs,info=env.reset(seed=seed)
    u=env.base_env
    q0=u._q_home.clone()
    qprev=q0.clone()
    n=env.num_envs
    assert n==32 and torch.allclose(qprev,u.agent.robot.get_qpos()[:,:7],atol=2e-5,rtol=0)
    cube_start=u.cube_a.pose.p.clone()
    z=torch.zeros(n,dtype=torch.long,device=u.device)
    clear_run=z.clone();home_run=z.clone();pred_run=z.clone()
    on=z.bool();ever=z.bool();ever_pick=z.bool();was_ready=z.bool()
    last_grip=torch.zeros(n,device=u.device)
    switch_step=z.clone()
    for t in range(320):
        parent=agent.get_action(obs,private_state=None,deterministic=True,alpha=1.)
        arm=u.agent.controller.controllers['arm']; hand=u.agent.controller.controllers['gripper']
        q=arm.qpos;target=arm._target_qpos
        x=features(q,q0,target,q-qprev,hand.qpos[:,hand.control_joint_indices].reshape(n,-1)[:,0],
                   u.agent.tcp.pose.p[:,2],last_grip)
        pred_run=torch.where(adapter.ready(x),pred_run+1,z)
        if mode=='autonomous':
            switch=(pred_run>=adapter.persistence)&(t>=3)
        elif mode=='physical_gate':
            switch=clear_run>=10
        else:
            switch=z.bool()
        just=switch & ~on
        was_ready |= just & (clear_run>=10)
        switch_step=torch.where(just,t+1,switch_step)
        on |= switch
        action=torch.where(on[:,None],adapter.action(q0,target),parent)
        qprev=q.clone()
        last_grip=action[:,-1].clone()
        obs,_,_,trunc,info=env.step(action)
        if t<319:assert not trunc.any()
        pose=u.cube_a.pose;w,x,y,zz=pose.q.unbind(-1)
        bottom=pose.p[:,2]-u.cube_half_sizes*torch.stack((2*(x*zz-w*y),2*(y*zz+w*x),1-2*(x*x+y*y)),-1).abs().sum(-1)
        supported=u.scene.get_pairwise_contact_forces(u.cube_a,u.table_scene.table).norm(dim=-1)>=.05
        clear=info['home_stable_grasp'] & (bottom>.04) & ~supported
        clear_run=torch.where(clear,clear_run+1,z);ever_pick |= clear_run>=10
        err=(u.agent.robot.get_qpos()[:,:7]-q0).norm(dim=-1)
        good=(clear_run>=10)&(err<.20)&(u.agent.robot.get_qvel()[:,:7].abs().amax(-1)<.20)
        home_run=torch.where(good,home_run+1,z);ever|=home_run>=10
    assert trunc.all() and torch.equal(q0,u._q_home)
    summary=dict(n=n,mode=mode,seed=seed,picked=int(ever_pick.sum()),switches=int(on.sum()),
                 qualified_at_switch=int(was_ready.sum()),held_end=int((clear_run>=10).sum()),
                 strict_end=int((home_run>=10).sum()),strict_ever=int(ever.sum()),native_end=int(info['home_current'].sum()))
    save(f'{mode}_{seed}.json',dict(**summary,initial_cube=cube_start.tolist(),home=q0.tolist(),
         switch_step=switch_step.tolist(),strict_flags=(home_run>=10).tolist(),error_end=err.tolist()))
    print('ADAPTER_CASE',summary,flush=True)
    return summary


def run(agent,env,checkpoint):
    assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()==PARENT_SHA
    agent.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'),strict=True)
    env.auto_reset=False
    agent.eval()
    meta=fit();save('FIT.json',meta)
    adapter=HomeAdapter(ROOT/'home_adapter.pt',next(agent.parameters()).device)
    result=dict(fit=meta,adapter_sha=hashlib.sha256((ROOT/'home_adapter.pt').read_bytes()).hexdigest(),
                parent_sha=PARENT_SHA,test_seeds=TEST_SEEDS,cases=[])
    for seed in TEST_SEEDS:
        for mode in ('parent','physical_gate','autonomous'):
            result['cases'].append(trial(agent,env,adapter,mode,seed))
            save('PROGRESS.json',result)
    save('RESULT.json',result)

