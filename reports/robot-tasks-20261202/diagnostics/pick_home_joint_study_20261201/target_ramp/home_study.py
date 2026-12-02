"""Matched Pick diagnostic. Only the original actor's final seven arm outputs are fitted."""
import hashlib
import json
from pathlib import Path
import numpy as np

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
TRAIN_SEEDS = (817051, 817052)
TEST_SEEDS = (942611, 942612)
PARENT_SHA = '8471e2804ad818e425804d505bf25fb42409a2cd6943ce19ce6fe7bd6f6d7215'


def dump(path, data):
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def held_clear(u, info):
    pose = u.cube_a.pose
    w, x, y, z = pose.q.unbind(-1)
    row = torch.stack((2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1)
    clearance = pose.p[:, 2] - u.cube_half_sizes * row.abs().sum(-1)
    force = u.scene.get_pairwise_contact_forces(u.cube_a, u.table_scene.table).norm(dim=-1)
    return info['home_stable_grasp'] & (clearance > .04) & (force < .05)


def servo(u, ramp):
    arm = u.agent.controller.controllers['arm']
    assert arm.config.use_target and arm.config.use_delta and arm.config.normalize_action
    lo = torch.as_tensor(arm._original_single_action_space.low, device=u.device)
    hi = torch.as_tensor(arm._original_single_action_space.high, device=u.device)
    assert torch.all(hi > lo) and torch.allclose(hi, -lo)
    q = arm.qpos
    assert q.shape[-1] == 7 and torch.allclose(q, u.agent.robot.get_qpos()[:, :7])
    # Command a slowly moving joint target, correcting any accumulated target drift.
    next_target = q + (.22*(u._q_home-q)).clamp(-.035, .035)
    delta = ((u._q_home-arm._target_qpos).clamp(-.025,.025) if ramp else next_target-arm._target_qpos)
    return (delta/hi).clamp(-1.,1.)


@torch.no_grad()
def episode(agent, env, seed, mode, bank, feature, fit):
    torch.manual_seed(seed)
    obs, info = env.reset(seed=seed)
    u, n = env.base_env, env.num_envs
    assert n == 32 and u.control_freq == 20 and u.arm_action_scale == 1.
    qhome = u._q_home.clone()
    assert torch.allclose(qhome, u.agent.robot.get_qpos()[:, :7], atol=2e-5, rtol=0)
    start_cube = u.cube_a.pose.p.clone()
    latch = torch.zeros(n, dtype=torch.bool, device=u.device)
    zeros = torch.zeros(n, dtype=torch.long, device=u.device)
    clear_run, home_run = zeros.clone(), zeros.clone()
    entered, actual_ever = zeros.clone(), latch.clone()
    entry_err = torch.full((n,), -1., device=u.device)
    best_held = torch.full_like(entry_err, 9.)
    trace=[]
    for step in range(320):
        parent = agent.get_action(obs, private_state=None, deterministic=True, alpha=1.)
        h = feature['hidden']
        assert parent.shape == (n, 8)
        if mode in ('collect', 'ramp_closed','ramp_free','old_closed'):
            arm = servo(u, ramp=mode!='old_closed')
        if mode == 'collect' and step % 2 == 0:
            active = latch & (clear_run > 0)
            pre = ~latch
            for k, mask, target in [('held',active,torch.cat((arm,torch.ones_like(parent[:,7:])),1)), ('before',pre,parent)]:
                if mask.any():
                    bank[k].append((h[mask].cpu(), target[mask].cpu()))
        act = parent.clone()
        if mode in ('collect','ramp_closed','ramp_free','old_closed'):
            act[:,:7] = torch.where(latch[:,None], arm, act[:,:7])
            if mode in ('collect','ramp_closed','old_closed'):
                act[:,-1] = torch.where(latch, 1., act[:,-1])
        elif mode in ('student','student_gated'):
            learned = F.linear(h, fit['w'], fit['b'])
            act = torch.where(latch[:,None],learned,act) if mode=='student_gated' else learned
        obs, _, term, trunc, info = env.step(act)
        if step < 319:
            assert not trunc.any()
        e = (u.agent.robot.get_qpos()[:,:7]-qhome).norm(dim=-1)
        clear = held_clear(u,info)
        clear_run = torch.where(clear,clear_run+1,zeros)
        just = ~latch & (clear_run >= 10)
        entered[just] = step+1
        entry_err = torch.where(just,e,entry_err)
        latch |= just
        best_held = torch.where(latch & clear,torch.minimum(best_held,e),best_held)
        slow = u.agent.robot.get_qvel()[:,:7].abs().amax(-1) < .20
        good = (clear_run >= 10) & (e < .20) & slow
        home_run = torch.where(good,home_run+1,zeros)
        actual_ever |= home_run>=10
        ctrl=u.agent.controller.controllers['arm']
        gripper=u.agent.controller.controllers['gripper']
        # All coordinates sampled after the physics step, before any reset.
        arm_q=u.agent.robot.get_qpos()[:,:7]
        qvel=u.agent.robot.get_qvel()[:,:7].abs().amax(-1)
        cube=u.cube_a.pose.p[:,2]
        trace.append(torch.cat((arm_q,ctrl._target_qpos,act[:,:7],torch.stack((
            e,qvel,cube,info['home_stable_grasp'].float(),clear.float(),latch.float(),act[:,-1],
            info['touching_table'].float(),(u.agent.tcp.pose.p[:,2]),
            u.scene.get_pairwise_contact_forces(u.cube_a,u.table_scene.table).norm(dim=-1),
            gripper.qpos[:,gripper.control_joint_indices].reshape(n,-1)[:,0]),-1)),1).cpu().numpy())
    np.savez_compressed(ROOT/f'{mode}_{seed}.npz',values=np.stack(trace),q_home=qhome.cpu().numpy(),
        fields=np.array(['q0:q6','drive0:drive6','arm_action0:arm_action6','error','max_speed','cube_z','stable','true_clear','triggered','grip_command','hand_table','tcp_z','cube_table_force','grip_q']))
    assert trunc.all() and torch.equal(u._q_home,qhome)
    row = dict(seed=seed,mode=mode,n=n,trigger=int(latch.sum()),held_end=int((clear_run>=10).sum()),
               strict_physical_end=int((home_run>=10).sum()),strict_physical_ever=int(actual_ever.sum()),
               native_end=int(info['home_current'].sum()),initial_cube=start_cube.tolist(),q_home=qhome.tolist(),
               entry_step=entered.tolist(),entry_err=entry_err.tolist(),best_error_held=best_held.tolist(),
               end_error=e.tolist(),held_flags=(clear_run>=10).tolist(),home_flags=(home_run>=10).tolist(),
               native_flags=info['home_current'].tolist())
    dump(ROOT/f'{mode}_{seed}.json',row)
    print('HOME_STUDY',mode,seed,{k:row[k] for k in ('trigger','held_end','strict_physical_end','native_end')},flush=True)
    return row


def fit_head(agent, bank, device):
    layer=agent.actor_mean[-1]
    old=torch.cat((layer.weight.detach().cpu(),layer.bias[:,None].detach().cpu()),1).double().T
    eye=torch.eye(old.shape[0],dtype=torch.double)
    gram=eye*.0003
    rhs=old*.0003
    samples={}
    for name,weight in [('held',1.),('before',.30)]:
        data=bank[name]
        assert data, f'No {name} examples'
        x=torch.cat([v[0] for v in data]).double()
        y=torch.cat([v[1] for v in data]).double()
        x=torch.cat((x,torch.ones((len(x),1),dtype=x.dtype)),1)
        samples[name]=len(x)
        gram.addmm_(x.T,x,alpha=weight/len(x))
        rhs.addmm_(x.T,y,alpha=weight/len(x))
    result=torch.linalg.solve(gram,rhs).T.float()
    assert torch.isfinite(result).all() and not torch.allclose(result,old.T.float())
    state={k:v.detach().cpu().clone() for k,v in agent.state_dict().items()}
    wname=next(k for k,v in agent.named_parameters() if v is layer.weight)
    bname=next(k for k,v in agent.named_parameters() if v is layer.bias)
    state[wname]=result[:,:-1].contiguous()
    state[bname]=result[:,-1].contiguous()
    torch.save(state,ROOT/'home_finetuned.pt')
    return dict(w=result[:,:-1].to(device),b=result[:,-1].to(device)),samples


def run(agent, env, checkpoint):
    assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()==PARENT_SHA
    agent.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    agent.eval()
    env.auto_reset=False
    device=next(agent.parameters()).device
    bank={'held':[],'before':[]}
    feature={}
    def capture(module, inputs):
        feature['hidden']=inputs[0].detach()
    handle=agent.actor_mean[-1].register_forward_pre_hook(capture)
    try:
        demos=[episode(agent,env,seed,'collect',bank,feature,None) for seed in TRAIN_SEEDS]
        viable=sum(r['strict_physical_end'] for r in demos)>0
        if viable:
            fit,samples=fit_head(agent,bank,device)
        else:
            fit,samples=None,{}
        cases=('parent','old_closed','ramp_free','ramp_closed','student_gated','student') if viable else ('parent','old_closed','ramp_free','ramp_closed')
        summary=dict(parent_sha=PARENT_SHA,train_seeds=TRAIN_SEEDS,test_seeds=TEST_SEEDS,
                     samples=samples,viable=viable,method='target ramp and grip-controlled demos; fit final native arm and grip rows only when demonstrations reach strict HOME',
                     checkpoint_sha=hashlib.sha256((ROOT/'home_finetuned.pt').read_bytes()).hexdigest() if viable else None,cases=[])
        for seed in TEST_SEEDS:
            for mode in cases:
                row=episode(agent,env,seed,mode,bank,feature,fit)
                summary['cases'].append({k:v for k,v in row.items() if not isinstance(v,list)})
                dump(ROOT/'PROGRESS.json',summary)
        dump(ROOT/'RESULT.json',summary)
    finally:
        handle.remove()

