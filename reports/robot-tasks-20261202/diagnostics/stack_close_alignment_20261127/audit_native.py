"""Measure deterministic grasp failure and one close-command intervention with frozen weights."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
ART = ROOT/'artifacts'
NUM_ENVS = 32
HORIZON = 320
FIELDS = ('raw_gripper','applied_gripper','closure','pad_distance_m','tcp_distance_m',
          'pad_gap_m','left_force_n','right_force_n','grasp','bilateral','touching_table',
          'lift_4cm','lift_bilateral_10','in_grasp_region','override','clearance_m','reward')


def json_file(path, value):
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def telemetry(torch, base, info):
    left_pad = base.agent.finger1_pad.pose.p
    right_pad = base.agent.finger2_pad.pose.p
    delta = base.cube_a.pose.p - .5 * (left_pad + right_pad)
    pad_dist = delta.norm(dim=-1)
    gap = (right_pad-left_pad).norm(dim=-1)
    axial = (delta * (right_pad-left_pad)).sum(-1).abs() / gap.clamp_min(1e-6)
    between = (pad_dist<=.022) & (axial<=gap*.5) & ~info['touching_table']
    tcp_dist = (base.cube_a.pose.p-base.agent.tcp.pose.p).norm(dim=-1)
    forces = [base.scene.get_pairwise_contact_forces(link,base.cube_a).norm(dim=-1)
              for link in (base.agent.finger1_link,base.agent.finger2_link)]
    closure = (info['episode_gripper_qpos'].mean(-1)/.91).clamp(0,1)
    return pad_dist,tcp_dist,gap,forces,closure,between


def run_batch(torch, np, env, agent, mode, seed, override_closure):
    from eval_trial_outcomes import reset_seed
    base = env.unwrapped
    obs, info, physical, initial_rgb = reset_seed(torch,np,env,mode,seed)
    remaining = torch.zeros(NUM_ENVS,device=base.device,dtype=torch.long)
    used = torch.zeros_like(remaining,dtype=torch.bool)
    fresh_hold = torch.zeros_like(remaining)
    frames = []
    lift_streak = torch.zeros_like(fresh_hold)
    for step in range(HORIZON):
        assert not Path(os.environ['OURS_STOP_FILE']).exists(),'dispatcher resource stop'
        pad, tcp, gap, forces, closure, region = telemetry(torch,base,info)
        action = agent.get_action(obs,None,deterministic=True)
        assert bool(torch.isfinite(action).all())
        raw = action[:,-1].clone()
        if override_closure:
            trigger = region & (closure<.9) & ~used & ~info['is_cubeA_grasped']
            remaining = torch.where(trigger,torch.full_like(remaining,12),remaining)
            used |= trigger
        forced = remaining>0
        applied = torch.where(forced,torch.full_like(raw, .85),raw)
        action[:,-1] = applied
        obs, reward, terminated, truncated, info = env.step(action)
        assert not bool(terminated.any()) and bool((truncated==(step+1==HORIZON)).all())
        remaining = (remaining-1).clamp_min(0)
        fresh_hold = torch.where(info['grasp_bilateral_contact'],fresh_hold+1,0)
        clean_lift = info['grasp_bilateral_contact'] & (info['episode_cube_clearance'] >= .04)
        lift_streak = torch.where(clean_lift, lift_streak + 1, 0)
        # Geometric quantities and forces are observed before action. Grasp and
        # lift below are measured after that action, along with the native reward.
        features = (raw,applied.clamp(-1,1),closure,pad,tcp,gap,*forces,info['is_cubeA_grasped'],
                    info['grasp_bilateral_contact'],info['touching_table'],
                    info['is_cubeA_grasped'] & info['is_cubeA_lifted'],lift_streak>=10,
                    region,forced,info['episode_cube_clearance'],reward)
        frames.append(torch.stack(features,dim=-1).cpu().numpy())
    assert bool((info['episode']['episode_len']==HORIZON).all())
    label = 'close_once' if override_closure else 'policy'
    values = np.stack(frames)
    np.savez_compressed(ART/f'{mode}_{seed}_{label}.npz',values=values,fields=np.asarray(FIELDS))
    stat = summarize(np,values)
    stat.update(mode=mode,seed=seed,condition=label,initial_rgb_sha256=initial_rgb,
                physical_start_sha256=hashlib.sha256(physical.numpy().tobytes()).hexdigest(),
                stack_end=int((info['placed_after_release'] & info['cubeA_is_stable']).sum()),
                stack_home_end=int(info['success'].sum()))
    json_file(ART/f'{mode}_{seed}_{label}.json',stat)
    print('GRASP_AUDIT_BATCH '+json.dumps(stat),flush=True)
    return stat


def summarize(np, values):
    def field(name):
        return values[:,:,FIELDS.index(name)]
    d=field('pad_distance_m')
    raw=field('raw_gripper')
    closure=field('closure')
    region=field('in_grasp_region')>.5
    near=d<=.022
    grasp=field('grasp')>.5
    pair=field('bilateral')>.5
    active=field('override')>.5
    def percentiles(arr):
        return [round(float(x),5) for x in np.quantile(arr,[0,.1,.5,.9,1])] if arr.size else []
    def ever(pred):
        return int(pred.any(axis=0).sum())
    def streak_max(mask):
        streak=np.zeros(NUM_ENVS,dtype=int)
        peak=streak.copy()
        for step in mask:
            streak=np.where(step,streak+1,0)
            peak=np.maximum(peak,streak)
        return peak
    return dict(episodes=NUM_ENVS,frames=int(raw.size),distances_cm=dict(
                    best_by_episode=percentiles(d.min(axis=0)*100),last=percentiles(d[-1]*100)),
                raw_action=percentiles(raw),open_saturation_fraction=float((raw<=-1).mean()),
                close_saturation_fraction=float((raw>=1).mean()),
                closure_fraction=percentiles(closure),end_closure_fraction=percentiles(closure[-1]),
                episodes_within_45mm=ever(d<=.045),episodes_within_22mm=ever(near),
                episodes_in_grasp_region=ever(region),region_frames=int(region.sum()),
                raw_action_within_22mm=percentiles(raw[near]),raw_action_in_region=percentiles(raw[region]),
                episodes_with_raw_close_in_region=ever((raw>0)&region),
                episodes_with_override=ever(active),override_controls=int(active.sum()),
                any_grasp=ever(grasp),bilateral_ever=ever(pair),bilateral_5=int((streak_max(pair)>=5).sum()),
                grasped_lift_4cm=ever(field('lift_4cm')>.5),bilateral_lift_10=ever(field('lift_bilateral_10')>.5),
                one_finger_touch=ever((field('left_force_n')>=.05) | (field('right_force_n')>=.05)),
                closing_over_half=ever(closure>.5),
                closing_over_half_after_20=ever(closure[20:]>.5),
                closing_over_half_near=ever((closure>.5)&near))


def main():
    import numpy as np
    import torch
    import gymnasium as gym
    from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
    import background_cache
    import gpu_query_a4_reference
    import runtime_install
    import terminal_telemetry
    from resume_scene_asset_order import install_reference_scene_order

    started=time.time()
    spec=json.loads((ROOT/'AUDIT_SPEC.json').read_text())
    checkpoint=ROOT/'input_checkpoint.pt'
    assert sha(checkpoint)==spec['checkpoint_sha256']
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    gpu_query_a4_reference.install()
    background_cache.install(ART/'background_cache.jsonl')
    install_reference_scene_order()
    empty=ROOT/'inputs/heldout_empty.pt'
    assert sha(empty)==spec['empty_bank_sha256']
    task=runtime_install.install(empty)
    cls=sys.modules['stack_cube_5cm_v44_source'].RM75StackCubeEnv
    terminal_telemetry.install(cls)
    env=gym.make(task,num_envs=NUM_ENVS,obs_mode='rgb+segmentation',render_mode='all',
                 sim_backend='physx_cuda',control_mode='pd_joint_target_delta_pos',
                 max_episode_steps=HORIZON,reconfiguration_freq=1,
                 **json.loads((ROOT/'env_kwargs.json').read_text()))
    cfg=env.unwrapped.agent.controller.controllers['gripper'].config
    assert cfg.lower==0 and cfg.upper==.91 and not cfg.use_delta and not cfg.use_target
    assert env.unwrapped.control_freq==20 and list(env.unwrapped._sensors)==['base_camera']
    env=Flatten_Multi_RGBDObservationWrapper(env,rgb=True,depth=False,state=True)
    env=ManiSkillVectorEnv(env,NUM_ENVS,ignore_terminations=True,record_metrics=True,auto_reset=False)
    module_spec=importlib.util.spec_from_file_location('frozen_stack_audit_actor',ROOT/'trainer_parent.py')
    model=importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name]=model
    module_spec.loader.exec_module(model)
    obs,_=env.reset(seed=41000,options={'reconfigure':True})
    from action_domain import stable_agent_class
    agent=stable_agent_class(model.Agent)('softmax',.2,env,sample_obs=obs,net_type='4',choice=10,tcl_choice=5,
                      device='cuda',z_detach=0,private_dim=21,search_entropy=1,act_type=1,
                      critic_use_pi=1,roi_keys=('gripper','cube_a','cube_b')).to('cuda')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['step']==spec['model_steps'] and state['iteration']==244
    agent.load_state_dict(state['agent'],strict=True)
    agent.eval()
    agent.requires_grad_(False)
    launch=json.loads((Path(os.environ['STACK_ABS_HOME_QUEUE_ROOT'])/(spec['id']+'.launch.json')).read_text())
    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'],text=True)
    bound={gpu.strip() for gpu,pid in (line.split(',') for line in output.splitlines())
           if pid.strip()==str(os.getpid())}
    assert bound=={launch['gpu_uuid']}
    records=[]
    with torch.no_grad():
        for seed in spec['seeds']:
            mode = 'normal'
            print('GRASP_AUDIT_START',mode,seed,flush=True)
            pair=[run_batch(torch,np,env,agent,mode,seed,force) for force in (False,True)]
            assert pair[0]['physical_start_sha256']==pair[1]['physical_start_sha256'],mode
            records.extend(pair)
    env.close()
    torch.cuda.synchronize()
    report=dict(passed=True,id=spec['id'],task_version=task,episodes=128,
                controls=4*NUM_ENVS*HORIZON,training_steps=0,optimizer_steps=0,checkpoint_sha256=sha(checkpoint),
                comparison='Single 12-control closure intervention when the cube enters the gripper capture region',
                records=records)
    assert report['checkpoint_sha256']==spec['checkpoint_sha256']
    native=ART/'REPORT.json'
    json_file(native,report)
    receipt={key:report[key] for key in ('id','passed','task_version','episodes','optimizer_steps','training_steps','checkpoint_sha256')}
    receipt.update(schema_version='short-evaluation-v1',native_report=str(native),native_report_sha256=sha(native),
                   started=started,finished=time.time(),executor_pids=[os.getpid()])
    json_file(ROOT/'evaluation_receipt.json',receipt)


if __name__=='__main__':
    code=0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        code=1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)

