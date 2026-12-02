"""Exercise the ordinary raw/normalized Tower reward on a batched physical fixture."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import torch
import full_task_factory
from full_task_contract import current_geometry
from literal_two_placements import StackCubeTwoPlacements


def verify(recording=None):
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

    def place_pads(offsets):
        tcp.copy_(red.pose.p + offsets)
        tcp[:,2] += .012

    def same(actual, expected):
        torch.testing.assert_close(actual, torch.as_tensor(expected).expand_as(actual), atol=1e-6, rtol=0.)

    offsets = torch.tensor([[0.,0.,.040], [.040,0.,0.], [0.,.040,0.], [.024,0.,.032], [0.,0.,.040]])
    place_pads(offsets)
    jaw[:,7] = torch.tensor([0.,.1,.2,.3,.4])
    same(step(), 0.)
    same(step()*8, -.040)
    same(step()*8, -.040)
    place_pads(offsets/2)
    same(step()*8, -.020)
    place_pads(torch.zeros_like(offsets))
    same(step()*8, 0.)
    pair = u._stack_pairs
    assert pair.aligned.all()
    tcp[:,2] += .003
    same(step()*8, -.003)
    jaw[:,7] += .05
    same(step()*8, .80*.05/.91 - .003)
    same(step()*8, -.003)
    held[id(red)].fill_(True)
    step()
    assert pair.carrying.all()
    same(pair.last_pair_rewards['red_distance_reward'], 0.)
    held[id(red)].fill_(False)
    step()
    same(pair.last_pair_rewards['red_distance_reward'], -.003)
    pair.reset(torch.tensor([0,2]))
    u._elapsed_steps[[0,2]] = 0
    step()
    same(pair.last_pair_rewards['red_distance_reward'], torch.tensor([0.,-.003,0.,-.003,-.003]))
    u._released_lower.ready.fill_(True)
    step()
    same(pair.last_pair_rewards['red_distance_reward'], 0.)
    result = dict(passed=True, CPU_only=True, raw_at_40mm=-.04, raw_at_20mm=-.02,
                  repeated_controls=True, aligned_until_physical_grasp=True, retry=True,
                  partial_reset=True, aperture_independent_distance=True)
    if recording:
        import base64, hashlib, io
        import numpy as np
        receipt = json.loads(Path(recording).read_bytes())['data']
        payload = base64.b64decode(receipt['data'], validate=True)
        assert hashlib.sha256(payload).hexdigest() == receipt['sha256'] and receipt['it'] == 410
        with np.load(io.BytesIO(payload)) as saved:
            frames = torch.as_tensor(saved['lane']).float()
        assert len(frames) == 300
        assert not frames[:,-5].bool().any() and not frames[:,-3].bool().any()
        left, right = NS(raw_pose=torch.empty(n,7)), NS(raw_pose=torch.empty(n,7))
        u.agent.finger1_link.pose, u.agent.finger2_link.pose = left, right
        u._released_lower.reset(torch.arange(n))
        pair.reset(torch.arange(n))
        u._elapsed_steps.fill_(1)
        for frame in frames:
            red.pose.raw_pose.copy_(frame[21:28])
            left.raw_pose.copy_(frame[:7])
            right.raw_pose.copy_(frame[7:14])
            jaw.copy_(frame[44:57])
            value = step()*8
            signed = -torch.linalg.vector_norm(frame[28:31] - frame[21:24])
            same(pair.last_pair_rewards['red_distance_reward'], signed)
            assert not pair.last_pair_rewards['can_close'].any()
            same(value, signed)
        frame = frames[271]
        red.pose.raw_pose.copy_(frame[21:28])
        jaw.copy_(frame[44:57])
        left.raw_pose.copy_(frame[:7])
        right.raw_pose.copy_(frame[7:14])
        delta = frame[28:31] - frame[21:24]
        lower_by = torch.tensor([0.,.010,delta[2],.020,.030])
        left.raw_pose[:,2] -= lower_by
        right.raw_pose[:,2] -= lower_by
        value = step()*8
        expected = delta.expand(n,3).clone()
        expected[:,2] -= lower_by
        same(value, -expected.norm(dim=-1))
        result.update(recorded_controls=len(frames), tick=271, xy_mm=float(delta[:2].norm()*1000),
                      z_mm=float(delta[2]*1000), actual_raw=float(value[0]),
                      lowered_10mm_raw=float(value[1]), level_with_red_raw=float(value[2]))
    return result

if __name__=='__main__':
    import sys
    print(json.dumps(verify(*sys.argv[1:])))
