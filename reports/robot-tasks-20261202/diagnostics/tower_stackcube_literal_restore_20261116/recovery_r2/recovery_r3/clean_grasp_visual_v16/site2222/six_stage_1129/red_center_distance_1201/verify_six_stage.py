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
        full_task_factory.record_ordered_outcome(u,info,info['success'])
        if info['physical_success'][4]:
            assert not info['success'][4]
        value=u.compute_normalized_dense_reward(None,None,info).clone()
        assert torch.isfinite(value).all()
        assert torch.equal(value,u.compute_dense_reward(None,None,info)/8)
        other={k:v for k,v in info.items() if k!='_six_stage_reward'}
        assert torch.equal(value,u.compute_dense_reward(None,None,other)/8)
        visited.update(u._stack_pairs.last_pair_rewards['stage'].tolist())
        samples+=n
        u._elapsed_steps+=1
        return value
    tcp[:,2]=.16
    step()
    tcp.copy_(red.pose.p);tcp[:,2]+=.012
    # One lane hits blue and another hits green on an otherwise identical red approach.
    touches[1,1]=True;touches[2,2]=True;wrist[3,1]=True
    score=step()
    assert score[0]>score[1] and score[0]>score[2]
    assert u._stack_pairs.last_pair_rewards["arm_hit"][3] and score[3]<score[0]
    wrist.zero_()
    assert not u._stack_pairs.aligned[1] and not u._stack_pairs.aligned[2]
    touches.zero_()
    step()
    jaw[:,7]=.55
    assert (step()>0).all()
    # A non-central bilateral grip must use its own pad target. Exercise the
    # effective reward including slip, lost grip, recapture and partial reset.
    tcp[:,1] += .006
    held[id(red)][:]=True
    step()
    pair=u._stack_pairs
    signals=pair.last_pair_rewards
    assert signals['grasp_captured'].all()
    original_offset=pair.grasp_offset.clone()
    actual_offset=signals['pad_center']-red.pose.p
    target=pair.ab._compute_stack_target_pos()
    assert torch.allclose(signals['placement_pad_target']-target,actual_offset,atol=1e-6)
    assert torch.allclose(actual_offset[:,1],torch.full((n,),.006),atol=1e-6)
    assert torch.allclose(signals['cube_error'],signals['pad_error'],atol=1e-5)
    # A 90 degree wrist yaw about the cube rotates the measured grasp offset.
    links=(u.agent.finger1_link,u.agent.finger2_link)
    original_poses=[link.pose for link in links]
    for link in links:
        raw=link.pose.raw_pose.clone()
        delta=raw[:,:3]-red.pose.p
        raw[:,:3]=red.pose.p+torch.stack((-delta[:,1],delta[:,0],delta[:,2]),dim=-1)
        wq,xq,yq,zq=raw[:,3:].clone().unbind(-1)
        raw[:,3:]=torch.stack((wq-zq,xq-yq,xq+yq,wq+zq),dim=-1)*(.5**.5)
        link.pose=NS(raw_pose=raw)
    step()
    turned=torch.stack((-actual_offset[:,1],actual_offset[:,0],actual_offset[:,2]),dim=-1)
    assert torch.allclose(pair.last_pair_rewards['placement_pad_target']-target,turned,atol=1e-6)
    for link,pose in zip(links,original_poses):link.pose=pose
    step()
    signals=pair.last_pair_rewards
    # Move only the hand to its waypoint. A stranded cube cannot gain a deposit
    # or a perfect transport score, even under a stale grasp contact report.
    old_tcp=tcp.clone()
    tcp += signals['carry_pad_target']-signals['pad_center']
    step()
    signals=pair.last_pair_rewards
    assert (signals['pad_error']<1e-5).all() and (signals['cube_error']>.15).all()
    assert torch.equal(signals['carry_distance'],signals['cube_error'])
    assert not signals['valid_release'].any() and torch.equal(original_offset,pair.grasp_offset)
    tcp.copy_(old_tcp)
    held[id(red)][1]=False
    step()
    assert not pair.grasp_offset[1].any() and torch.equal(original_offset[0],pair.grasp_offset[0])
    tcp[1,1]-=.011
    held[id(red)][1]=True
    step();step()
    assert not torch.allclose(original_offset[1],pair.grasp_offset[1])
    assert abs(float((pair.last_pair_rewards['placement_pad_target']-target)[1,1])+.005)<1e-5
    # Dropping beside the target and pushing into it cannot advance to green.
    red.pose.p[:,:]=blue.pose.p;red.pose.p[:,2]+=.045
    held[id(red)][4]=False
    forces(red,blue)[4,2]=1
    for _ in range(11):step()
    assert not u._released_lower.ready.any()
    # A centred stationary load is neutral even if no legal drop took place.
    assert not u._stack_pairs.last_pair_rewards['wrong_block'][4]
    assert not u._stack_pairs.last_pair_rewards['valid_release'][4]
    # Lift first, then move over the support and open in the release window.
    red.pose.p[:4,2]+=.035
    step()
    red.pose.p[:4,2]-=.035
    forces(red,blue)[:4,2]=1
    held[id(red)][:4]=False;jaw[:4,7]=0
    step()
    assert not u._released_lower.ready.any()
    # Closing an empty hand after retreat cannot erase a seated, released block.
    jaw[:4,7]=.65
    for _ in range(8):step()
    assert not u._released_lower.ready.any()
    step()
    jaw[:4,7]=0
    assert u._released_lower.ready.tolist()==[True,True,True,True,False]
    assert (u._stack_pairs.last_pair_rewards['red_distance_reward'][:4] == 0).all()
    assert not u._stack_pairs.last_pair_rewards['collision'][:4].any()
    # Before green is grasped, touching an upright red or blue costs immediately.
    tcp.copy_(green.pose.p);tcp[:,2]+=.012
    touches[1,0]=True;touches[2,1]=True
    score=step()
    signals=u._stack_pairs.last_pair_rewards
    assert score[0]>score[1] and score[0]>score[2]
    assert signals['wrong_gripper'][:4].tolist()==[False,True,True,False]
    assert (signals['red_distance_reward'][:4] == 0).all()
    assert not signals['red_toppled'].any()
    touches.zero_();step()
    jaw[:4,7]=.55;step()
    held[id(green)][:4]=True;step()
    green.pose.p[:4]=red.pose.p[:4];green.pose.p[:4,2]+=.035+.035
    step()
    # During upper transport, hit blue or strike red sideways. Both are charged.
    green.pose.p[1,0]+=.05;forces(green,red)[1,0]=1
    forces(green,blue)[2,0]=1
    assert step()[0]>u._stack_pairs.paid[1]/8
    assert u._stack_pairs.last_pair_rewards['wrong_block'][:4].tolist()==[False,True,True,False]
    forces(green,blue).zero_();forces(green,red).zero_()
    green.pose.p[:4]=red.pose.p[:4];green.pose.p[:4,2]+=.035
    forces(green,red)[:4,2]=1
    touches[1,0]=True;touches[2,1]=True
    held[id(green)][:4]=False;jaw[:4,7]=0
    # Losing physical red/blue support during the drop cancels its history.
    forces(red,blue)[3,2]=0
    step()
    assert u._stack_pairs.last_pair_rewards['valid_release'][:4].tolist()==[True,False,False,False]
    forces(red,blue)[3,2]=1
    touches.zero_()
    for _ in range(22):step()
    assert u._stack_pairs.finished[0] and not u._stack_pairs.finished[4]
    assert not u._stack_pairs.finished[3]
    assert u._stack_pairs.paid[0]==0
    # The fifth lane has never handed off. Quietly seating both boxes by
    # external placement satisfies the geometric benchmark but cannot terminate.
    green.pose.p[4]=red.pose.p[4];green.pose.p[4,2]+=.035
    for _ in range(21):step()
    assert not u._stack_pairs.last_pair_rewards['full_ordered'][4]
    assert u._stack_pairs.last_pair_rewards['full_ordered'][0]
    ids=torch.tensor([0,2])
    u._stack_pairs.reset(ids);u._released_lower.reset(ids);u._elapsed_steps[ids]=0
    step()
    assert not u._released_lower.ready[ids].any() and u._released_lower.ready[3]
    assert visited==set(range(1,7))
    return dict(passed=True,CPU_only=True,stages=sorted(visited),lane_controls=samples,
                off_center_compensation=True,wrist_turn=True,lost_support_cancels_release=True,slip_cannot_replace_cube_progress=True,regrasp_recaptured=True,unordered_terminal_rejected=True,natural_contact_exempt=True,early_drop_rejected=True,pregrasp_wrong_contact_penalized=True,
                actual_aperture_used=True,partial_reset=True,repeated_reads=True,normalization_divisor=8)


if __name__=='__main__':
    print(json.dumps(verify()))

