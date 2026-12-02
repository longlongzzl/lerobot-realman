"""Paired physical and reward tests of cabinet ballast and footprint with frozen actors."""
import copy
import hashlib
import itertools
import json
import random
import xml.etree.ElementTree as ET

import imageio.v2 as imageio
import numpy as np
import torch

import drawer_v24_env
from physical import Physical, ROOT, front_action, front_policy
from scene import ArticulationBuilder, Score, free_cabinet, live_grip, make_scene, mapping_error, pose_delta, root_pose


N = 32
SEEDS = (761101, 761102)
CONFIGS = ((5, False), (1, False), (15, False), (5, True), (15, True))
POLICIES = ('v44', 'hold', 'finetuned')
ENV_CLASS = drawer_v24_env.RM75OpenUpperDrawerV24Env
ORIGINAL_LOAD = ENV_CLASS._load_scene
ORIGINAL_BUILD = ArticulationBuilder.build
ASSET = ENV_CLASS.DOOR_URDF


def bigger_asset():
    xml = ET.parse(ASSET)
    frame = xml.find("./link[@name='frame']")
    # The drawer handle is on +Y. Keep the front face, rail and handle at their native positions.
    for center, size in [
        ((-.074375, .05425, .056), (.02975, .1085, .112)),
        (( .074375, .05425, .056), (.02975, .1085, .112)),
        ((0., -.027125, .056), (.1785, .05425, .112)),
    ]:
        for kind in ('visual', 'collision'):
            part = ET.SubElement(frame, kind)
            ET.SubElement(part, 'origin', xyz=' '.join(map(str, center)))
            ET.SubElement(ET.SubElement(part, 'geometry'), 'box', size=' '.join(map(str, size)))
            if kind == 'visual':
                ET.SubElement(part, 'material', name='cabinet_white')
    target = ASSET.with_name('drawer_larger_cabinet.urdf')
    xml.write(target, encoding='utf-8', xml_declaration=True)
    return target


def set_physics(mass, asset):
    ArticulationBuilder.build = ORIGINAL_BUILD
    ENV_CLASS._load_scene = ORIGINAL_LOAD
    ENV_CLASS.DOOR_URDF = asset
    free_cabinet(mass)


def physical_readback(p, mass, large):
    assert not torch.as_tensor(p.b.door.fixed_root_link).any()
    arts = p.b.door._objs
    assert len(arts) == N
    totals = [sum(link.mass for link in art.links) for art in arts]
    np.testing.assert_allclose(totals, mass, rtol=0, atol=2e-4)
    root = arts[0].root
    low, high = [], []
    for shape in root.get_collision_shapes():
        center = np.array(shape.local_pose.p)
        half = np.array(shape.half_size)
        low.append(center-half)
        high.append(center+half)
    lo, hi = np.min(low, axis=0), np.max(high, axis=0)
    dims = hi-lo
    np.testing.assert_allclose(dims, (.1785,.16275,.112) if large else (.119,.1085,.112), atol=2e-5, rtol=0)
    p.frame = torch.tensor(list(itertools.product(*zip(lo, hi))), dtype=torch.float32, device=p.device)
    joint=p.b.door_joint
    drive={}
    for prop in ('friction','damping','stiffness'):
        values=torch.as_tensor(getattr(joint,prop))
        assert (values-values.flatten()[0]).abs().max()<1e-6
        drive[prop]=float(values.flatten()[0])
    return dict(mass_kg=totals[0], shell_mass_kg=root.mass, nonroot_mass_kg=totals[0]-root.mass,
                collision_size_m=dims.tolist(), local_center_of_mass=root.cmass_local_pose.p.tolist(),
                root_inertia=root.inertia.tolist(), free_root=True,rail_joint=drive)


@torch.no_grad()
def run_suite(cases, configure_case, benchmark=None):
    set_physics(5, ASSET)
    env = make_scene(N, record=True)
    obs, _ = env.reset(seed=SEEDS[0])
    b = env.unwrapped
    appearance = copy.deepcopy(b._appearance_rng.bit_generator.state)
    actor = front_policy(env, obs)
    native_head = copy.deepcopy(actor.actor_mean.state_dict())
    tuned_head = torch.load(ROOT/'comparison_current_delta.pt', map_location='cuda', weights_only=True)
    references = {}
    for label, mass, large in cases:
        configure_case(label,mass,large)
        if benchmark is not None:
            benchmark(env,label)
        for seed in SEEDS:
            for policy in POLICIES:
                torch.manual_seed(seed)
                np.random.seed(seed)
                random.seed(seed)
                b._appearance_rng.bit_generator.state = copy.deepcopy(appearance)
                obs, info = env.reset(seed=seed, options={'reconfigure':True})
                p = Physical(env)
                physics = physical_readback(p, mass, large)
                actor.actor_mean.load_state_dict(tuned_head if policy=='finetuned' else native_head)
                start = torch.cat((b.agent.robot.qpos, root_pose(p), b.door.qpos, b._return_qpos,
                                   b._get_handle_query_pos()), dim=1).cpu().numpy()
                reference = references.setdefault(seed, start)
                np.testing.assert_allclose(start, reference, rtol=0, atol=2e-5)
                score = Score(p)
                ret = torch.zeros(N, device=p.device)
                motion_cost = torch.zeros_like(ret)
                frames, clip_metrics = [], []
                at_open = torch.zeros(N,dtype=torch.bool,device=p.device)
                first_grasp = torch.full((N,), 241, dtype=torch.long,device=p.device)
                for t in range(240):
                    action = torch.zeros((N,8),device=p.device) if policy=='hold' else front_action(actor,obs,info)
                    prev = score.prev_base.clone()
                    before = live_grip(p)
                    obs, native, _, _, info = env.step(action)
                    p.max_mapping_error = torch.maximum(p.max_mapping_error,mapping_error(p,before,action))
                    was_open = score.opened.clone()
                    m, post, cost = score.step(p,info)
                    first_grasp = torch.where((first_grasp==241)&score.grasp,t+1,first_grasp)
                    at_open |= score.opened & ~was_open & ~score.moved
                    if t < 192:
                        pre = native.reshape(-1)-cost-.2*(b._drawer_velocity().abs()/.12-1).clamp(0,4)
                        reward = torch.where(score.opened,1.2+post,pre)+.30*(score.hold>=10).float()
                        pos = root_pose(p)
                        dist, ang = pose_delta(pos,score.origin)
                        lift = (pos[:,2]-score.origin[:,2]).clamp_min(0)
                        speed = (pos[:,:3]-prev).norm(dim=1)*20
                        motion = (.16+.55)*(dist/.010).clamp(max=5)+.18*(lift/.005).clamp(max=5)
                        motion += .08*(ang/.05236).clamp(max=5)+.30*(speed/.05).clamp(max=4)
                        motion += .45*(ang/.05236).clamp(max=4)+.45*(lift/.005).clamp(max=4)
                        assert (cost>=motion-1e-4).all()
                        ret += .99**t*reward
                        motion_cost += .99**t*motion
                    if seed==SEEDS[0] and policy=='v44' and t%5==0:
                        frames.append(b.render_rgb_array()[0,:,:,:3].byte().cpu().numpy().copy())
                        for obj in b._hidden_objects:obj.hide_visual()
                        clip_metrics.append([t+1,float(m['ext'][0])*1000,float(score.peaks['base'][0])*1000])
                assert float(p.max_mapping_error)<2e-5 and torch.isfinite(ret).all()
                key=f'cabinet_{label}_{seed}_{policy}'
                fields=dict(grasp=score.grasp,opened=score.opened,opened_before_disturbance=at_open,
                            opened_without_disturbance=score.opened & ~score.moved,home=score.hold>=10,
                            moved=score.moved,peak_displacement_mm=1000*score.peaks['base'],
                            peak_angle_deg=score.peaks['angle']*180/np.pi,first_grasp=first_grasp,
                            discounted_return=ret,discounted_cabinet_motion_cost=motion_cost)
                np.savez_compressed(ROOT/(key+'.npz'),start=start,**{k:v.cpu().numpy() for k,v in fields.items()})
                if frames:
                    imageio.mimwrite(ROOT/(key+'.mp4'),frames,fps=4,codec='libx264',ffmpeg_params=['-threads','1'])
                data=dict(condition=label,seed=seed,policy=policy,n=N,physics=physics,clip_metrics=clip_metrics,
                          grip_mapping_error_rad=float(p.max_mapping_error),goal_threshold_steps=10)
                (ROOT/(key+'.json')).write_text(json.dumps(data,allow_nan=False))
                receipt=dict(healthy=True,kind='completed frozen-policy physics evaluation',method=key,
                             scene_transitions=N*240,source=key+'.npz',source_hash=hashlib.sha256((ROOT/(key+'.npz')).read_bytes()).hexdigest())
                with (ROOT/'health.jsonl').open('a') as f:f.write(json.dumps(receipt)+'\n')
                print(key,'grasp',int(score.grasp.sum()),'moved',int(score.moved.sum()),'return',float(ret.mean()),flush=True)
    env.close()


def main():
    wide=bigger_asset()
    cases=[(('large' if large else 'original')+'_'+str(mass)+'kg',mass,large) for mass,large in CONFIGS]
    run_suite(cases,lambda label,mass,large: set_physics(mass,wide if large else ASSET))


if __name__=='__main__':
    main()
