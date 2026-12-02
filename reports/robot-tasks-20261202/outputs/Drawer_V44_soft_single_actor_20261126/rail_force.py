"""Measure axial rail effort separately from robot pull, with the tabletop cabinet free."""
import copy
import json

import numpy as np
import torch
from mani_skill.utils.structs.pose import Pose

from cabinet_test import ASSET, N, ROOT, ArticulationBuilder, Physical, physical_readback, run_suite, set_physics


# None preserves the value actually imported by the builder.
PROFILES = {'rail_native':(None,None), 'rail_easy':(0.,0.),
            'rail_friction':(.25,None), 'rail_damped':(.25,20.)}


def configure(label, mass, large):
    assert mass==5 and not large
    set_physics(5, ASSET)
    original = ArticulationBuilder.build
    def build(builder, name=None, fix_root_link=None, build_mimic_joints=True):
        obj = original(builder, name=name,fix_root_link=fix_root_link,build_mimic_joints=build_mimic_joints)
        if name and name.startswith('door-'):
            friction,damping = PROFILES[label]
            for art in obj._objs:
                joint, = art.active_joints
                assert joint.type.startswith('prismatic') and joint.stiffness==0
                if friction is not None:
                    joint.friction = friction
                if damping is not None:
                    joint.set_drive_property(joint.stiffness, damping, joint.force_limit, joint.drive_mode)
        return obj
    ArticulationBuilder.build=build


@torch.no_grad()
def benchmark(env, label):
    env.reset(seed=761105,options={'reconfigure':True})
    p=Physical(env)
    b=p.b
    physics=physical_readback(p,5,False)
    for param,val in zip(('friction','damping'),PROFILES[label]):
        if val is not None:
            assert abs(physics['rail_joint'][param]-val)<1e-5
    # Park the robot away from the cabinet for both gauge measurements.
    robot=b.agent.robot
    pose=robot.pose
    robot.set_pose(Pose.create_from_pq(p=pose.p+torch.tensor([-1.5,0,0],device=p.device),q=pose.q))
    scene=b.scene
    scene._gpu_apply_all()
    scene.px.gpu_update_articulation_kinematics()
    scene._gpu_fetch_all()
    for _ in range(25):
        scene.step()
    scene._gpu_fetch_all()
    assert p.metrics()['dist'].min()>.8
    state=copy.deepcopy(b.get_state_dict())
    index=b._drawer_joint_index()
    dt=float(scene.px.timestep)
    assert abs(dt-.01)<1e-6
    result=dict(physics=physics,dt=dt,n=N,measurements={})
    samples={}
    def pull(force,initial,velocity,steps):
        b.set_state_dict(state)
        art=b.door
        q=art.qpos.clone();q[:,index]=initial
        v=art.qvel.clone();v[:,index]=velocity
        art.set_qpos(q);art.set_qvel(v);art.set_qf(torch.zeros_like(q))
        scene._gpu_apply_all();scene.px.gpu_update_articulation_kinematics();scene._gpu_fetch_all()
        start=b._drawer_extension().clone()
        frame=b.frame_link.pose.p.clone()
        np.testing.assert_allclose(start.cpu().numpy(),initial,atol=2e-5,rtol=0)
        vector=torch.zeros_like(q);vector[:,index]=force
        for _ in range(steps):
            art.set_qf(vector)
            scene.px.gpu_apply_articulation_qf()
            scene.step()
        scene._gpu_fetch_all()
        displacement=b._drawer_extension()-start
        drift=(b.frame_link.pose.p-frame).norm(dim=1)
        assert torch.isfinite(displacement).all() and torch.isfinite(drift).all()
        return displacement,drift
    for name,initial,velocity,steps,target in [('start',0.,0.,50,.001),('moving',.020,.05,20,.010)]:
        lo=torch.zeros(N,device=p.device);hi=torch.full_like(lo,8.)
        zero_pass=pull(lo,initial,velocity,steps)[0]>=target
        bracket=pull(hi,initial,velocity,steps)[0]>=target
        for _ in range(12):
            mid=(lo+hi)/2
            passed=pull(mid,initial,velocity,steps)[0]>=target
            lo=torch.where(passed,lo,mid);hi=torch.where(passed,mid,hi)
        hi=torch.where(zero_pass,0.,hi)
        disp,drift=pull(hi,initial,velocity,steps)
        # A neighboring force level provides a repeat check against warm-start noise.
        confirm_force=torch.where(zero_pass,torch.zeros_like(hi),(hi+.005).clamp_max(8.))
        confirmed=(pull(confirm_force,initial,velocity,steps)[0]>=target)
        below=(pull((lo-.005).clamp_min(0),initial,velocity,steps)[0]<target)|zero_pass
        valid=bracket & confirmed & below
        result['measurements'][name]=dict(valid=int(valid.sum()),bracketed=int(bracket.sum()),zero_force=int(zero_pass.sum()),
            median_N=float(hi[valid].median()) if valid.any() else None,upper_cap_N=8.,grid_N=8/4096,
            median_frame_drift_mm=float(drift[valid].median()*1000) if valid.any() else None,
            initial_extension_m=initial,initial_velocity_m_s=velocity,time_s=steps*dt,target_displacement_m=target)
        samples.update({name+'_'+k:v.cpu().numpy() for k,v in dict(lo=lo,hi=hi,valid=valid,displacement=disp,drift=drift).items()})
    np.savez_compressed(ROOT/(label+'_force.npz'),**samples)
    (ROOT/(label+'_force.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
    print('RAIL GAUGE',label,result['physics']['rail_joint'],result['measurements'],flush=True)


if __name__=='__main__':
    run_suite([(label,5,False) for label in PROFILES],configure,benchmark)
