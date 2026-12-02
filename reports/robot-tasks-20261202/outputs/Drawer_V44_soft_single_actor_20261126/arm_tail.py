"""Compare the native arm and two execution guards; keep every stress-test frame."""
import copy
import hashlib
import json
import random
import sys

import imageio.v2 as imageio
import numpy as np
import torch

from arm_execution import EndPull, bounded_arm_action
from physical import Physical, ROOT, front_action, front_policy
from scene import Score, free_cabinet, live_grip, make_scene, mapping_error, root_pose


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def receipt(key,path,n,steps):
    with (ROOT/'health.jsonl').open('a') as f:
        f.write(json.dumps(dict(healthy=True,kind='completed simulator evaluation',method=key,
                                scene_transitions=n*steps,source=path.name,
                                source_hash=hashlib.sha256(path.read_bytes()).hexdigest()))+'\n')


@torch.no_grad()
def calibrate(env,actor,appearance):
    # Only prefixes ending in an actual grasp and a 6 cm opening on the original fixed cabinet.
    selected=[]
    counts=[]
    for seed in (762201,762202):
        seed_all(seed);env.unwrapped._appearance_rng.bit_generator.state=copy.deepcopy(appearance)
        obs,info=env.reset(seed=seed,options={'reconfigure':True})
        p=Physical(env);b=p.b;home=b._return_qpos.clone()
        assert torch.as_tensor(b.door.fixed_root_link).all()
        series=[(b.agent.robot.qpos[:,:7]-home).cpu().numpy()]
        targets=[(p.arm._target_qpos-home).cpu().numpy()]
        seen=torch.zeros(32,dtype=torch.bool,device=b.device)
        when=np.full(32,121)
        for t in range(120):
            obs,_,_,_,info=env.step(front_action(actor,obs,info))
            seen |= info['handle_grasped']
            opened=(seen & (b._drawer_extension()>=.06)).cpu().numpy()
            when[(when==121)&opened]=t+1
            series.append((b.agent.robot.qpos[:,:7]-home).cpu().numpy())
            targets.append((p.arm._target_qpos-home).cpu().numpy())
        valid=when<=120
        use=(np.arange(121)[:,None]<=when[None,:])&valid[None,:]
        selected.extend([np.stack(series)[use],np.stack(targets)[use]])
        counts.append(int(valid.sum()))
        file=ROOT/f'arm_calibration_{seed}.npz'
        np.savez_compressed(file,measured=np.stack(series),target=np.stack(targets),first_open=when)
        receipt('calibration_'+str(seed),file,32,120)
    values=np.concatenate(selected)
    assert min(counts)>0 and np.isfinite(values).all()
    bounds=np.stack((values.min(0)-.12,values.max(0)+.12))
    (ROOT/'arm_bounds.json').write_text(json.dumps(dict(calibration_seeds=[762201,762202],opened=counts,
        low=bounds[0].tolist(),high=bounds[1].tolist(),margin_rad=.12,tracking_limit_rad=.12),indent=2))
    return bounds


@torch.no_grad()
def main(scene, v42=False, replay_lane=None):
    brake=scene=='free_endpull'
    extra=scene=='free_envelope' or brake
    if extra:scene='free'
    if scene=='free':free_cabinet(5.)
    seed_all(761101)
    env=make_scene(32,record=True);obs,_=env.reset(seed=761101)
    b=env.unwrapped
    appearance=copy.deepcopy(b._appearance_rng.bit_generator.state)
    actor=front_policy(env,obs)
    if v42:
        weight=ROOT/'v42_final.pt'
        assert hashlib.sha256(weight.read_bytes()).hexdigest()=='26153c4162b6498caaf1130386a16b8bb32883925caa0d244ba981245836a734'
        actor.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True), strict=True)
    if scene=='fixed' and not v42:
        calibrate(env,actor,appearance)
    bounds=None
    modes=('native',)
    if not v42:
        config=json.loads((ROOT/'arm_bounds.json').read_text())
        bounds=torch.tensor([config['low'],config['high']],device=b.device)
        modes=(('endpull',) if brake else ('envelope',)) if extra else (('native',) if scene=='fixed' else ('native','tracking','workspace'))
    for seed in ((761101,761102) if replay_lane is None else (761101,)):
        for mode in modes:
            seed_all(seed);b._appearance_rng.bit_generator.state=copy.deepcopy(appearance)
            obs,info=env.reset(seed=seed,options={'reconfigure':True})
            p=Physical(env);score=Score(p);home=b._return_qpos.clone()
            assert bool(torch.as_tensor(b.door.fixed_root_link).all())==(scene=='fixed')
            start=torch.cat((b.agent.robot.qpos,root_pose(p),home,b._get_handle_query_pos()),1).cpu().numpy()
            origin=b.agent.robot.pose.p.clone()
            initial_tcp=b.agent.tcp_pos.clone()
            init_target=p.arm._target_qpos.clone()
            finish=EndPull(b.agent.robot.qpos[:,:7])
            records={};frames=[];sensor_frames=[]
            for t in range(240):
                raw=front_action(actor,obs,info)
                target=p.arm._target_qpos.clone()
                grip=live_grip(p)
                if mode=='endpull':
                    action=finish.apply(raw,target,b.agent.robot.qpos[:,:7],home,bounds,grip,info['handle_grasped'],b._drawer_extension())
                else:
                    action=bounded_arm_action(raw,target,b.agent.robot.qpos[:,:7],home,bounds,mode)
                obs,_,terminated,truncated,info=env.step(action)
                p.max_mapping_error=torch.maximum(p.max_mapping_error,mapping_error(p,grip,action))
                m,_,_=score.step(p,info)
                assert torch.allclose(p.arm._target_qpos,target+.05*action[:,:7].clamp(-1,1),atol=2e-5,rtol=0)
                row=dict(raw=raw,action=action,q=b.agent.robot.qpos[:,:7],target=p.arm._target_qpos,
                         qvel=b.agent.robot.qvel[:,:7],tcp=b.agent.tcp_pos,robot_base=b.agent.robot.pose.p-origin,
                         cabinet=root_pose(p),extension=m['ext'],gap=m['gap'],force=m['force'],clear=m['clear'],
                         grasp=info['handle_grasped'],opened=score.opened,released=score.released,home_hold=score.hold,
                         moved=score.moved,ever_grasp=score.grasp,strict_bad=score.bad,terminated=terminated,
                         truncated=truncated,legacy_success=info['success'],legacy_fail=info.get('fail',torch.zeros_like(terminated)),
                         handle_dist=m['dist'],end_reason=finish.reason)
                for k,v in row.items():records.setdefault(k,[]).append(v.detach().cpu().numpy().copy())
                if seed==761101 and t%4==0:
                    lane=0 if replay_lane is None else replay_lane
                    frames.append(b.render_rgb_array()[lane,:,:,:3].byte().cpu().numpy().copy())
                    if replay_lane is not None:
                        rgb=obs['rgb_0'][lane,:,:,:3]
                        if rgb.is_floating_point() and rgb.amax()<=1:
                            rgb=255*rgb
                        assert rgb.amin()>=0 and rgb.amax()<=255
                        sensor_frames.append(rgb.byte().cpu().numpy().copy())
                    for obj in b._hidden_objects:obj.hide_visual()
            assert float(p.max_mapping_error)<2e-5
            key=f'arm_{scene}_{mode}_{seed}'
            if v42:key='arm_v42_'+scene+'_native_'+str(seed)
            if replay_lane is not None:key=f'arm_v42_{scene}_replay{replay_lane}_{seed}'
            path=ROOT/(key+'.npz')
            np.savez_compressed(path,start=start,home=home.cpu().numpy(),initial_tcp=initial_tcp.cpu().numpy(),
                initial_target=init_target.cpu().numpy(),**{k:np.stack(v) for k,v in records.items()})
            if frames:imageio.mimwrite(ROOT/(key+'.mp4'),frames,fps=5,codec='libx264',ffmpeg_params=['-threads','1'])
            if sensor_frames:imageio.mimwrite(ROOT/(key+'_sensor.mp4'),sensor_frames,fps=5,codec='libx264',ffmpeg_params=['-threads','1'])
            if brake or replay_lane is not None:
                with (ROOT/'health.jsonl').open('a') as journal:
                    windows=((1,120),(121,240)) if brake else ((1,80),(81,160),(161,240))
                    for first,last in windows:
                        journal.write(json.dumps(dict(healthy=True,kind='completed recorded evaluation window',method=key,
                            first_control=first,last_control=last,scene_transitions=32*(last-first+1),source=path.name,
                            source_hash=hashlib.sha256(path.read_bytes()).hexdigest()))+'\n')
            else:
                receipt(key,path,32,240)
            print(key,'grasp',int(score.grasp.sum()),'home',int((score.hold>=10).sum()),'final q error',float(m['error'].median()),flush=True)
    env.close()


if __name__=='__main__':
    assert sys.argv[1] in ('fixed','free','free_envelope','free_endpull')
    args=sys.argv[2:]
    assert args in ([],['v42'],['v42','replay4'])
    main(sys.argv[1],v42=bool(args),replay_lane=4 if 'replay4' in args else None)
