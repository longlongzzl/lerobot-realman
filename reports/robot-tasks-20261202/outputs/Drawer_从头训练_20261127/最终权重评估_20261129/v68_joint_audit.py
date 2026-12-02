"""Read-only V68b replay in its archived V68 environment."""
import json
from pathlib import Path
import random
import time
import gymnasium as gym
import numpy as np
import torch
from mani_skill.utils.registration import register_env
from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper
from drawer_v68_env import RM75OpenUpperDrawerV68Env
from drawer_ppo_v24 import Agent,get_infos
from arm_action_limit import limit_arm_action

ROOT=Path(__file__).resolve().parent


@torch.inference_mode()
def main():
    register_env('DrawerV68JointAudit-v0',max_episode_steps=120)(RM75OpenUpperDrawerV68Env)
    cfg=json.loads((ROOT/'std_env_config.json').read_text())
    native_paths=json.loads((ROOT/'env_config.json').read_text())
    for key in ('background_images_dir','greenscreen_overlay_path','table_texture_dir'):
        cfg[key]=native_paths[key]
    env=gym.make('DrawerV68JointAudit-v0',num_envs=32,obs_mode='rgb+segmentation',
                 reward_mode='normalized_dense',render_mode='sensors',reconfiguration_freq=0,
                 control_mode='pd_joint_target_delta_pos',sim_backend='physx_cuda',**cfg)
    env=Flatten_Multi_RGBDObservationWrapper(env,rgb=True,depth=False,state=True)
    b=env.unwrapped
    assert type(b) is RM75OpenUpperDrawerV68Env
    agent=None
    for seed in (1,23):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        obs,info=env.reset(seed=seed,options={'reconfigure':True})
        if agent is None:
            agent=Agent(None,.2,env,sample_obs=obs,net_type='4',choice=10,tcl_choice=1,device=b.device,
                        z_detach=False,private_dim=9,search_entropy=0.,act_type=1,critic_use_pi=True,
                        roi_keys=('gripper','handle')).to(b.device)
            agent.load_state_dict(torch.load(ROOT/'final.pt',map_location=b.device,weights_only=True),strict=True)
            agent.eval()
        start=b.agent.robot.qpos[:,:7].clone()
        errors=[]; signals=[]
        for _ in range(120):
            inputs=dict(obs)
            for key in ('gripper','handle'):
                inputs['roi_bbox_0_'+key]=info['roi_bbox_0_'+key]
            action=agent.get_action(inputs,get_infos('RM75OpenUpperDrawer-v24',info),deterministic=True,alpha=1.)
            obs,_,_,_,info=env.step(limit_arm_action(action,.8))
            error=(b.agent.robot.qpos[:,:7]-b.rest_qpos[:7]).abs()
            torch.testing.assert_close(error,info['rest_joint_err'])
            errors.append(error)
            signals.append(torch.stack([info[k].float() for k in ('release_seen','released_clear','arm_home',
                'forbidden_contact','drawer_intact','success_once','handle_grasped','drawer_extension')],dim=-1))
        e=torch.stack(errors);s=torch.stack(signals)
        assert torch.isfinite(e).all() and torch.isfinite(s).all()
        np.savez_compressed(ROOT/f'joints_{seed}.npz',error=e.cpu().numpy(),signals=s.cpu().numpy(),
                            rest=b.rest_qpos[:7].cpu().numpy(),start=start.cpu().numpy())
        with (ROOT/'health.jsonl').open('a') as f:
            f.write(json.dumps(dict(healthy=True,seed=seed,controls=3840,time=time.time()))+'\n')
        print('joint audit',seed,'released',int(s[:,:,0].any(0).sum()),'home',int(s[:,:,5].any(0).sum()),flush=True)
    env.close()


if __name__=='__main__':
    main()
