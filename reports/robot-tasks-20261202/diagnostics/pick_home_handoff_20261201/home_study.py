from pathlib import Path
import json
import hashlib
import torch
from controller import CarryHome, MODES

ROOT=Path(__file__).resolve().parent
PARENT='8471e2804ad818e425804d505bf25fb42409a2cd6943ce19ce6fe7bd6f6d7215'
ADAPTER='5a7964d10f478a769dab43b246fd34481036f2984db746428af31d693f0a7fc7'
DEV=(942621,942622)
TEST=(942701,942702,942703,942704)


def save(name,v):
    dest=ROOT/name
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(v,allow_nan=False));tmp.replace(dest)


@torch.no_grad()
def trial(agent,env,mode,seed):
    torch.manual_seed(seed)
    obs,info=env.reset(seed=seed);u=env.base_env
    home=u._q_home.clone()
    cube0=u.cube_a.pose.p.clone()
    assert torch.allclose(home,u.agent.robot.get_qpos()[:,:7],atol=2e-5,rtol=0) and env.num_envs==32 and u.control_freq==20
    arm=u.agent.controller.controllers['arm'];hand=u.agent.controller.controllers['gripper']
    assert arm.config.use_delta and arm.config.use_target and arm.config.normalize_action
    assert abs(arm.config.upper-.05)<1e-6 and abs(arm.config.lower+.05)<1e-6
    assert not hand.config.use_delta and abs(hand.config.upper-.91)<1e-5
    ctrl=CarryHome(ROOT/'home_adapter.pt',mode,u.device);ctrl.reset(home)
    z=torch.zeros(len(home),device=u.device,dtype=torch.long)
    clr=z.clone();settle=z.clone();ever=z.bool();picked=z.bool();hit=z.bool();lost=z.bool()
    clear_broken=z.bool();qualified_switch=z.bool();rebased=z.bool()
    first_table=z.clone();first_lost=z.clone();entry=z.clone();first_bad=z.clone()
    lowest=torch.full_like(home[:,0],10.);zentry=torch.zeros_like(lowest)
    for tick in range(320):
        parent=agent.get_action(obs,private_state=None,deterministic=True,alpha=1.)
        q=arm.qpos
        a,reb,just=ctrl.step(parent,q,arm._target_qpos,hand.qpos[:,hand.control_joint_indices].reshape(len(q),-1)[:,0],u.agent.tcp.pose.p[:,2])
        entry=torch.where(just,tick+1,entry)
        zentry=torch.where(just,u.agent.tcp.pose.p[:,2],zentry)
        qualified_switch|=just & (clr>=10)
        if reb.any():
            # Use the controller's state API. The current physical joint pose and
            # velocities, contacts, solver state and object are left to the native sim.
            arm.set_state({'target_qpos':torch.where(reb[:,None],q,arm._target_qpos).clone()})
        rebased|=reb
        obs,_,_,trunc,info=env.step(a)
        if tick<319:assert not trunc.any()
        pose=u.cube_a.pose;w,x,y,zz=pose.q.unbind(-1)
        bottom=pose.p[:,2]-u.cube_half_sizes*torch.stack((2*(x*zz-w*y),2*(y*zz+w*x),1-2*(x*x+y*y)),-1).abs().sum(-1)
        support=u.scene.get_pairwise_contact_forces(u.cube_a,u.table_scene.table).norm(dim=-1)>=.05
        clear=info['home_stable_grasp'] & ~support & (bottom>.04)
        pair=info['grasp_bilateral_contact']
        first_table=torch.where(picked & support & ~hit,tick+1,first_table)
        first_lost=torch.where(picked & ~pair & ~lost,tick+1,first_lost)
        first_bad=torch.where(picked & ~clear & ~clear_broken,tick+1,first_bad)
        hit|=picked & support;lost|=picked & ~pair;clear_broken|=picked & ~clear
        clr=torch.where(clear,clr+1,z);picked|=clr>=10
        rel=tick+1-entry
        lowest=torch.where(ctrl.on &(rel>=0)&(rel<20),torch.minimum(lowest,u.agent.tcp.pose.p[:,2]),lowest)
        err=(arm.qpos-home).norm(dim=-1)
        good=(clr>=10)&(err<.20)&(u.agent.robot.get_qvel()[:,:7].abs().amax(-1)<.20)
        settle=torch.where(good,settle+1,z);ever|=settle>=10
    assert trunc.all() and torch.equal(home,u._q_home)
    end=settle>=10;clean=end & ~hit & ~lost
    masks=dict(picked=picked,switched=ctrl.on,qualified_switch=qualified_switch,rebased=rebased,
               held_end=clr>=10,home_ever=ever,home_end=end,native_end=info['home_current'],
               supported_again=hit,bilateral_lost=lost,uninterrupted_home=clean,
               stayed_high_home=end&~clear_broken,near_end=err<.20)
    totals={k:int(v.sum()) for k,v in masks.items()}
    row=dict(n=len(home),mode=mode,seed=seed,**totals)
    save(f'{mode}_{seed}.json',dict(summary=row, flags={k:v.tolist() for k,v in masks.items()},
         home=home.tolist(),cube=cube0.tolist(),entry=entry.tolist(),first_table=first_table.tolist(),
         first_lost=first_lost.tolist(),first_bad=first_bad.tolist(),end_error=err.tolist(),
         first20_tcp_drop=torch.where(ctrl.on,zentry-lowest,0.).tolist()))
    print('CASE',row,flush=True)
    return row


def run(agent,env,checkpoint):
    assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()==PARENT
    assert hashlib.sha256((ROOT/'home_adapter.pt').read_bytes()).hexdigest()==ADAPTER
    agent.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'),strict=True)
    agent.eval();env.auto_reset=False
    dev=[];test=[]
    for seed in DEV:
        for mode in MODES:
            dev.append(trial(agent,env,mode,seed))
            save('PROGRESS.json',dict(dev=dev,test=test))
    def rank(mode):
        rows=[r for r in dev if r['mode']==mode]
        return tuple(sum(r[k] for r in rows) for k in ('uninterrupted_home','home_end','held_end'))
    # Choose on development only. Equal scores use the first (simpler) declared mode.
    best=max(MODES,key=rank)
    compare=('original',best) if best!='original' else ('original',)
    save('SELECTION.json',dict(best=best,rank={m:rank(m) for m in MODES},test=TEST))
    for seed in TEST:
        for mode in compare:
            test.append(trial(agent,env,mode,seed))
            save('PROGRESS.json',dict(dev=dev,test=test,best=best))
    save('RESULT.json',dict(dev=dev,test=test,best=best,dev_seeds=DEV,test_seeds=TEST))

