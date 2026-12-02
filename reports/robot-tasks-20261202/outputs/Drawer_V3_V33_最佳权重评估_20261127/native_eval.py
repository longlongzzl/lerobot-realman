"""Frozen-policy replays using each archived task's geometry, actor and native grasp detector."""
from pathlib import Path
import hashlib
import json
import random
import sys
import importlib

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper

ROOT=Path(__file__).resolve().parent
SEEDS=(761101,761102)
N=32


def imports(model):
    folder=ROOT/model
    sys.path.insert(0,str(folder))
    if model=='v3':
        task=importlib.import_module('RM75_open_upper_drawer').RM75OpenUpperDrawerEnv
        # The archived adapter uses a package-qualified import. Bind its local archived implementation.
        from types import ModuleType
        pkg=ModuleType('lerobot_sim2real');pkg.__path__=[]
        rl=ModuleType('lerobot_sim2real.rl');rl.__path__=[]
        pkg.rl=rl
        sys.modules[pkg.__name__]=pkg
        sys.modules[rl.__name__]=rl
        impl=importlib.import_module('ppo_rgb_drawer_impl')
        sys.modules['lerobot_sim2real.rl.ppo_rgb_drawer_impl']=impl
        rl.ppo_rgb_drawer_impl=impl
        agent=importlib.import_module('ppo_rgb_drawer')
        env_id='RM75OpenUpperDrawer-v1'
    else:
        task=importlib.import_module('drawer_v24_env').RM75OpenUpperDrawerV24Env
        agent=importlib.import_module('drawer_ppo_v24')
        env_id='RM75OpenUpperDrawer-v24'
    assert Path(sys.modules[task.__module__].__file__).resolve().parent==folder
    assert Path(sys.modules[agent.Agent.__module__].__file__).resolve().parent==folder
    return task,agent,env_id


def cpu(t):
    return t.detach().cpu().numpy().copy()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)


def sensor_frame(obs):
    rgb=obs['rgb_0'][...,:3]
    if rgb.is_floating_point() and rgb.max()<=1:rgb=rgb*255
    return cpu(rgb.byte())


def first(mask):
    idx=np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


@torch.inference_mode()
def evaluate(model,contact_variant=None):
    task,module,env_id=imports(model)
    if contact_variant=='posts':
        task.DOOR_URDF=ROOT/'v3/drawer_asset/with_posts.urdf'
    unique='ArchivedDrawer'+model.upper()+'-v0'
    register_env(unique,max_episode_steps=120)(task)
    selection=json.loads((ROOT/'selection.json').read_text())[model]
    weight=ROOT/model/'policy.pt'
    assert sha(weight)==selection['sha256']
    cfg=json.loads((ROOT/model/'drawer_env_config.json').read_text())
    paths=json.loads((ROOT/'env_config.json').read_text())
    for key in ('background_images_dir','greenscreen_overlay_path','table_texture_dir','sim_config'):cfg[key]=paths[key]
    cfg['human_render_camera_configs']=dict(width=320,height=224,fov=.85,pose=sapien_utils.look_at([.62,-.44,.54],[.16,.19,.23]))
    seed_all(SEEDS[0])
    env=gym.make(unique,num_envs=N,domain_randomization=True,obs_mode='rgb+segmentation',
                 render_mode='rgb_array',reward_mode='normalized_dense',control_mode='pd_joint_target_delta_pos',
                 sim_backend='physx_cuda',reconfiguration_freq=1 if model=='v3' else 0,**cfg)
    env=Flatten_Multi_RGBDObservationWrapper(env,rgb=True,depth=False,state=True)
    b=env.unwrapped
    assert type(b) is task and torch.as_tensor(b.door.fixed_root_link).all() and b.control_freq==20
    agent=None
    for seed in SEEDS:
        seed_all(seed)
        obs,info=env.reset(seed=seed,options={'reconfigure':True})
        if agent is None:
            agent=module.Agent('softmax',2.,env,sample_obs=obs,net_type='4',choice=10,tcl_choice=1,
                device=b.device,z_detach=False,private_dim=9,search_entropy=0.,act_type=1,
                critic_use_pi=True,roi_keys=('gripper','handle')).to(b.device)
            agent.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True)
            agent.requires_grad_(False).eval()
        prefix=f'rollout_{model}_{seed}' if contact_variant is None else f'rollout_{model}_{contact_variant}_{seed}'
        initial_q=cpu(b.agent.robot.qpos); initial_root=cpu(info['cabinet_pose']);initial_handle=cpu(info['handle_pos'])
        assert not info['handle_grasped'].any() and info['drawer_extension'].abs().max()<.005
        init_dist=cpu(info['pad_mid_to_handle_dist'])
        assert init_dist.min()>.05
        records={};side=[];sensor=[];times=[]
        if contact_variant is not None:
            from contact_probe import ContactProbe
            probe=ContactProbe(b)
        def frame(t):
            side.append(cpu(b.render_rgb_array()[...,:3].byte()))
            for hidden in b._hidden_objects:hidden.hide_visual()
            sensor.append(sensor_frame(obs));times.append(t)
        frame(0)
        for t in range(1,121):
            inputs=dict(obs)
            if model=='v33':
                for k in ('gripper','handle'):inputs['roi_bbox_0_'+k]=info['roi_bbox_0_'+k]
            action=agent.get_action(inputs,private_state=module.get_infos(env_id,info),deterministic=True,alpha=1.)
            obs,reward,_,trunc,info=env.step(action)
            if contact_variant is not None:probe.finish_control()
            assert bool(trunc.all())==(t==120)
            row=dict(action=action,grasp=info['handle_grasped'],extension=info['drawer_extension'],
                     success=info['success'],dist=info['pad_mid_to_handle_dist'],tcp=b.agent.tcp_pos,
                     q=b.agent.robot.qpos,reward=reward)
            for key,val in row.items():records.setdefault(key,[]).append(cpu(val))
            if t%2==0:frame(t)
        data={k:np.stack(v) for k,v in records.items()}
        assert all(np.isfinite(v).all() for v in data.values())
        pulled=(data['grasp'] & (data['extension']>=.060))
        grasp=data['grasp'].any(0)
        retained=pulled[-1]
        picks={'first':0,'opened':first(retained),'missed':first(~pulled.any(0))}
        if picks['opened'] is None:picks['opened']=first(pulled.any(0))
        p=ROOT/(prefix+'.npz')
        np.savez_compressed(p,initial_q=initial_q,initial_root=initial_root,initial_handle=initial_handle,
            initial_dist=init_dist,frame_ticks=times,**data)
        if contact_variant is not None:
            probe.finish_episode(ROOT/(prefix+'_contacts.npz'))
            if seed==761101:picks['previously_shown']=1
        for i in sorted({n for n in picks.values() if n is not None}):
            for label,view in [('side',side),('sensor',sensor)]:
                imageio.mimwrite(ROOT/f'{prefix}_lane{i}_{label}.mp4',[a[i] for a in view],fps=10,
                    codec='libx264',macro_block_size=None,ffmpeg_params=['-threads','1'])
        (ROOT/(prefix+'.json')).write_text(json.dumps(dict(model=model,checkpoint_sha256=sha(weight),seed=seed,
            count=N,horizon=120,control_hz=20,grasp=int(grasp.sum()),pulled=int(pulled.any(0).sum()),
            end_pulled=int(retained.sum()),video_lanes=picks,archive_sha256=sha(p)),indent=2))
        with (ROOT/'health.jsonl').open('a') as fp:
            fp.write(json.dumps(dict(healthy=True,kind='completed frozen policy evaluation',model=model,seed=seed,
                 scene_transitions=N*120,source=p.name,source_hash=sha(p)))+'\n')
        print(model,seed,'grasp',grasp.sum(),'pull',pulled.any(0).sum(),flush=True)
        del side,sensor
    env.close()


if __name__=='__main__':
    model=sys.argv[1]
    assert model in ('v3','v33')
    if '--preflight' in sys.argv:imports(model)
    else:
        option=sys.argv[2] if len(sys.argv)>2 else None
        assert option in (None,'native','posts')
        evaluate(model,option)
