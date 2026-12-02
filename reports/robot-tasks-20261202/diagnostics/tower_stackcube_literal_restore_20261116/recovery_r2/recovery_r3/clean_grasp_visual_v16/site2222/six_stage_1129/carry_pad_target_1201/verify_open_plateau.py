"""Exercise the ordinary raw/normalized Tower reward on a batched physical fixture."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import torch
import full_task_factory
from full_task_contract import current_geometry
from literal_two_placements import StackCubeTwoPlacements


def verify():
    n=5
    def body(half):
        raw=torch.zeros(n,7)
        raw[:,2]=half
        raw[:,3]=1
        return NS(pose=NS(raw_pose=raw,p=raw[:,:3],q=raw[:,3:]))
    red,blue,green=body(.020),body(.025),body(.015)
    blue.pose.p[:,0]=.24
    green.pose.p[:,0]=-.14
    jaw=torch.zeros(n,13)
    limits=torch.zeros(1,13,2)
    limits[:,:,1]=.91
    tcp=torch.zeros(n,3)
    held={id(a):torch.zeros(n,dtype=torch.bool) for a in (red,blue,green)}
    touches=torch.zeros(n,3,dtype=torch.bool)
    wrist=torch.zeros_like(touches)
    arm_link=NS(name='wrist')
    table=torch.zeros(n,dtype=torch.bool)
    force={tuple(sorted((id(a),id(b)))):torch.zeros(n,3) for a,b in ((red,blue),(green,red),(green,blue))}
    def forces(a,b):return force[tuple(sorted((id(a),id(b))))]
    u=NS(_elapsed_steps=torch.zeros(n,dtype=torch.long),num_envs=n,device='cpu',physical_a=red,physical_b=blue,cube_c=green,
         agent=NS(tcp_pos=tcp,robot=NS(links=[arm_link],get_qpos=lambda:jaw,get_qlimits=lambda:limits),arm_joint_names=range(7),
                  is_grasping=lambda a:held[id(a)]),scene=NS(get_pairwise_contact_forces=forces),
         _compute_contact_mask=lambda a,b: (wrist[:,next(i for i,v in enumerate((red,blue,green)) if v is b)] if a==[arm_link] else table),gripper_links=[],table_scene=NS(table=object()))
    from pad_fixture import attach_fingers
    attach_fingers(u.agent,tcp,jaw)
    # Bind the methods of the actual emitted Tower class without constructing a renderer.
    import ast
    tree=ast.parse(Path(full_task_factory.__file__).read_text('utf8'))
    cls=next(x for x in ast.walk(tree) if isinstance(x,ast.ClassDef) and x.name=='TowerFull')
    for method in ('compute_dense_reward','compute_normalized_dense_reward'):
        fn=next(f for f in cls.body if getattr(f,'name',None)==method)
        ns={}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'tower_factory','exec'),ns)
        setattr(u,method,ns[method].__get__(u))
    visited=set()
    samples=0
    def step():
        nonlocal samples
        p=torch.stack([a.pose.p for a in (red,blue,green)],1)
        q=torch.stack([a.pose.q for a in (red,blue,green)],1)
        g=current_geometry(p,q,torch.zeros_like(p),torch.zeros_like(p),touches,torch.ones(n,dtype=torch.bool))
        info=dict(g,success=g['good_current'] & (u._elapsed_steps>=38),gripper_cube_contacts=touches.clone())
        value=u.compute_normalized_dense_reward(None,None,info).clone()
        assert torch.isfinite(value).all()
        assert torch.equal(value,u.compute_dense_reward(None,None,info)/8)
        other={k:v for k,v in info.items() if k!='_six_stage_reward'}
        assert torch.equal(value,u.compute_dense_reward(None,None,other)/8)
        visited.update(u._stack_pairs.last_pair_rewards['stage'].tolist())
        samples+=n
        u._elapsed_steps+=1
        return value

    # All lanes follow the same approach while we vary only the physical aperture.
    tcp.copy_(red.pose.p);tcp[:,2]+=.050
    apertures=torch.tensor([.30,.55,.70,.85,.99])
    jaw[:,7]=(1-apertures)*.91
    step()
    lower=u._stack_pairs.potential.clone()
    assert lower[0]<lower[1]<lower[2] and torch.allclose(lower[2:],lower[2].expand(3),atol=1e-6)
    assert not u._stack_pairs.aligned.any()
    tcp[:,2]-=.005
    getter=step()
    assert (getter>0).all() and torch.allclose(getter[2:],getter[2].expand(3),atol=1e-6)
    # Align fully open, then close to different measured apertures without moving.
    jaw[:,7]=0.;tcp.copy_(red.pose.p);tcp[:,2]+=.012;step()
    assert u._stack_pairs.aligned.all()
    jaw[:,7]=(1-apertures)*.91
    closed=step()
    assert (closed[:-1]>closed[1:]).all() and (closed>0).all()
    # Off-target closure cannot earn alignment or held-transport credit.
    u._stack_pairs.reset(torch.arange(n))
    tcp.copy_(red.pose.p);tcp[:,2]+=.050
    jaw[:,7]=0.;step();jaw[:,7]=.91
    assert (step()<0).all() and not u._stack_pairs.aligned.any()
    return dict(passed=True,CPU_only=True,apertures=apertures.tolist(),
                approach_potential=lower.tolist(),aligned_close_rewards=closed.tolist(),
                equal_above_threshold=True,approaching_is_rewarded=True,premature_closure_debits=True)
if __name__=='__main__':print(json.dumps(verify()))

