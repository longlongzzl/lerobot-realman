"""No-posture ablation, transient contact/reset regression and V20 replay."""
import os, sys, pathlib, json, subprocess, random, time, hashlib
project=pathlib.Path('/myhome/lpy/lerobot-sim2real')
stage=project/'.codex_stage/drawer_v23_v18_finetune';sys.path.insert(0,str(stage))
rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
free=[r for r in [[int(x.strip()) for x in s.split(',')] for s in rows.splitlines()] if r[2]<500 and r[3]<10 and r[1]>20000]
assert free,'No idle GPU; do not disturb other work'
gpu=free[0][0];os.environ['CUDA_VISIBLE_DEVICES']=str(gpu);os.environ['OMP_NUM_THREADS']='4'
import numpy as np
import torch
import gymnasium as gym
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.18)
from drawer_v23_env import RM75OpenUpperDrawerV23Env as V23
from posture_reward import posture_reward_terms
from wrist_posture import outward_wrist_terms
from drawer_ppo_v23 import PPOArgs, Agent, get_infos
from drawer_ppo_impl_v23 import Flatten_Multi_RGBDObservationWrapper, ManiSkillVectorEnv

def emit(name,value):
    print(json.dumps({'kind':'text','name':name,'data':json.dumps(value,indent=2)}),flush=True)

for key in ('wrist_posture_penalty','wrist_posture_bonus'):
    for value in (-1.,1.,float('nan'),float('inf')):
        try:
            V23.__init__(None, **{key:value})
        except ValueError:
            pass
        else:
            raise AssertionError('Posture weights must stay zero in V23')

N=32;random.seed(1);np.random.seed(1);torch.manual_seed(1)
cfg=json.loads((stage/'drawer_env_config.json').read_text())
cfg['background_images_dir']=str(project/'.codex_stage/drawer_v9/backgrounds')
env=gym.make('RM75OpenUpperDrawer-v23',num_envs=N,obs_mode='rgb+segmentation',reward_mode='normalized_dense',
    control_mode='pd_joint_target_delta_pos',sim_backend='physx_cuda',render_mode='all',reconfiguration_freq=0,**cfg)
b=env.unwrapped;obs,info=env.reset(seed=1)
assert list(b._roi_registry)==['gripper','handle'] and get_infos('RM75OpenUpperDrawer-v23',info).shape==(N,9)
assert not PPOArgs().partial_reset and not PPOArgs().eval_partial_reset
assert b.contact_penalty_raw==24 and b.wrist_posture_penalty==0 and b.wrist_posture_bonus==0 and 'fail' not in info
fingers={link.name for link in b.gripper_links};posts={b.left_handle_post.name,b.right_handle_post.name}
assert not any(robot.name in fingers and target.name in posts for _,robot,target in b._strict_pairs)

zero=torch.zeros((N,8),device=b.device);idx=torch.arange(N,device=b.device)
synthetic=torch.stack([(idx%8 & (1<<bit))!=0 for bit in range(3)])
real_query=b._read_forbidden_contact_events;calls=[0]
def transient():
    calls[0]+=1
    return synthetic if calls[0]==1 else torch.zeros_like(synthetic)
b._read_forbidden_contact_events=transient
obs,reward,terminated,truncated,info=env.step(zero)
assert calls[0]==b._sim_steps_per_control and not terminated.any() and not truncated.any()
assert torch.equal(info['forbidden_contact'],synthetic.any(0))
assert torch.equal(info['forbidden_contact_penalty_raw'],24*synthetic.any(0).float())
assert (info['wrist_posture_bonus_raw'][synthetic.any(0)]==0).all()
assert torch.allclose(reward,(info['reward_v1_raw']+info['reward_wrist_posture']+info['reward_collision_penalty'])/12,atol=1e-6)
b._read_forbidden_contact_events=lambda:torch.zeros_like(synthetic)
obs,reward,terminated,truncated,info=env.step(zero)
assert (b.elapsed_steps==2).all() and not terminated.any() and not truncated.any()
assert not info['forbidden_contact'].any() and info['forbidden_contact_penalty_raw'].sum()==0
assert torch.equal(info['forbidden_contact_once'],synthetic.any(0))
b.success_once.fill_(True)
assert b.get_info()['success_once'].all()

checks=[]
for success in (False,True):
    for grasped in (False,True):
        for pose_cost,pose_bonus in ((6.,0.),(0.,2.),(float('nan'),float('nan'))):
            sample=dict(info)
            sample['success']=torch.full((N,),success,dtype=torch.bool,device=b.device)
            sample['handle_grasped']=torch.full((N,),grasped,dtype=torch.bool,device=b.device)
            sample['forbidden_arm_drawer_contact']=synthetic[0]
            sample['gripper_crossbar_contact']=synthetic[1];sample['gripper_body_contact']=synthetic[2]
            sample['forbidden_contact']=synthetic.any(0)
            sample['arm_contact_this_step']=synthetic[0]
            sample['forbidden_contact_once']=torch.ones(N,dtype=torch.bool,device=b.device)
            # Match evaluate(): legacy endpoint cost must describe the synthetic
            # endpoint flags before V20 replaces it with the substep cost.
            sample['forbidden_contact_penalty_raw']=torch.maximum(2*synthetic[0].float(),torch.maximum(synthetic[1].float(),2*synthetic[2].float()))
            sample['wrist_posture_penalty_raw']=torch.full((N,),pose_cost,device=b.device)
            sample['wrist_posture_bonus_raw']=pose_bonus*(~synthetic.any(0)).float()
            best=b.best_drawer_extension.clone();paid=b._grasp_bonus_paid.clone()
            new=V23.compute_dense_reward(b,obs,zero,sample)
            b.best_drawer_extension.copy_(best);b._grasp_bonus_paid.copy_(paid)
            expected=sample['reward_v1_raw']-24*synthetic.any(0).float()
            assert (sample['reward_wrist_posture']==0).all()
            assert (sample['wrist_posture_penalty_raw']==0).all() and (sample['wrist_posture_bonus_raw']==0).all()
            assert torch.isfinite(new).all()
            assert torch.allclose(new,expected,atol=1e-6),dict(success=success,grasped=grasped,pose_cost=pose_cost,error=(new-expected).tolist())
            if success: assert (new[synthetic.any(0)]<=-12).all()
            checks.append(dict(success=success,grasped=grasped,input_pose_cost=str(pose_cost),input_pose_bonus=str(pose_bonus),passed=True))
b._strict_step_contacts.fill_(True);b._strict_episode_contacts.fill_(True)
b.wrist_outward_success_once.fill_(True)
selected=torch.tensor([0,3],device=b.device);other=torch.ones(N,dtype=torch.bool,device=b.device);other[selected]=False
env.reset(options={'env_idx':selected})
assert not b._strict_episode_contacts[:,selected].any() and b._strict_episode_contacts[:,other].all()
assert not b.wrist_outward_success_once[selected].any() and b.wrist_outward_success_once[other].all()
b._read_forbidden_contact_events=real_query
obs,info=env.reset(seed=1)
assert not info['forbidden_contact_once'].any() and not info['wrist_outward_success_once'].any()
emit('no_posture_reward_regression.json',dict(passed=True,checks=checks,collision_combinations=8,
    transient_substep_contact_detected=True,collision_never_terminates=True,
    clear_next_step_recovers_reward=True,past_contact_does_not_cancel_native_success=True,
    green_posts_allowed=True,partial_and_full_reset=True,no_double_penalty=True,
    nonzero_posture_config_rejected=True,posture_cannot_affect_reward_even_with_poisoned_info=True))

env=Flatten_Multi_RGBDObservationWrapper(env,rgb=True,depth=False,state=True)
env=ManiSkillVectorEnv(env,N,ignore_terminations=True,record_metrics=True)
obs,info=env.reset(seed=1);args=PPOArgs()
agent=Agent(args.method,args.sigma,env,sample_obs=obs,net_type='4',choice=10,tcl_choice=args.tcl_choice,
    device=torch.device('cuda'),z_detach=0,private_dim=9,search_entropy=args.search_entropy,
    act_type=1,critic_use_pi=1,roi_keys=['gripper','handle']).to('cuda')
with torch.no_grad():agent.get_action_and_value(obs,private_obs=get_infos('RM75OpenUpperDrawer-v23',info),alpha=0.)
checkpoint=project/'runs/OpenUpperDrawer_v18_outward_wrist_gpu3_1/final_ckpt.pt'
digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
assert digest=='d0c238701719a260287a88b8bbaacc7ef5ba674c78b95302c656747baa1346ef'
agent.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True),strict=True);agent.eval()
prior_contact=torch.zeros(N,dtype=torch.bool,device=b.device);later_open=torch.zeros_like(prior_contact)
contact_frames=0;final_events=0;max_error=0.;began=time.monotonic()
totals={key:0. for key in ('v1','v20_rescored','v21_rescored','v23','collision','positive_pose','negative_pose')}
for step in range(120):
    with torch.no_grad():
        action=agent.get_action(obs,private_state=get_infos('RM75OpenUpperDrawer-v23',info),deterministic=True,alpha=1.)
        obs,reward,terminated,truncated,info=env.step(action)
    measured=info.get('final_info',info)
    assert torch.isfinite(reward).all() and torch.isfinite(b.agent.robot.qpos).all() and not terminated.any()
    expected=(measured['reward_v1_raw']+measured['reward_wrist_posture']+measured['reward_collision_penalty'])/12
    error=float((reward-expected).abs().max());max_error=max(max_error,error);assert error<1e-6
    assert torch.equal(measured['forbidden_contact_penalty_raw'],24*measured['forbidden_contact'].float())
    assert (measured['reward_wrist_posture']==0).all() and (measured['wrist_posture_penalty_raw']==0).all()
    assert (measured['wrist_posture_bonus_raw']==0).all()
    assert (measured['wrist_posture_bonus_raw'][measured['forbidden_contact']]==0).all()
    old_target=np.sin(np.deg2rad(10.))
    old_active=((.12-measured['pad_mid_to_handle_dist'])/.06).clamp(0.,1.)
    old_cost=2*old_active*((old_target-measured['wrist_outward_fraction'])/(old_target+.5)).clamp(0.,1.)
    values=dict(v1=measured['reward_v1_raw'],
        v20_rescored=measured['reward_v1_raw']-12*measured['forbidden_contact'].float()-old_cost,
        v21_rescored=measured['reward_v1_raw']-24*measured['forbidden_contact'].float()
            -6*measured['wrist_posture_active']*((old_target-measured['wrist_outward_fraction'])/(old_target+1)).clamp(0.,1.)
            +2*measured['wrist_posture_active']*(measured['wrist_outward_fraction']/old_target).clamp(0.,1.)*(~measured['forbidden_contact']).float(),
        v23=measured['reward_v23_final_raw'],collision=measured['reward_collision_penalty'],
        positive_pose=measured['reward_wrist_positive'],negative_pose=measured['reward_wrist_negative'])
    for key,value in values.items():totals[key]+=float(value.sum())
    later_open |= prior_contact & measured['success'];prior_contact |= measured['forbidden_contact']
    contact_frames+=int(measured['forbidden_contact'].sum())
    if step<119:
        assert not truncated.any() and 'final_info' not in info and (b.elapsed_steps==step+1).all()
    else:
        assert truncated.all() and info['_final_info'].all()
        assert (measured['episode']['episode_len']==120).all() and (b.elapsed_steps==0).all()
        final_events+=int(info['_final_info'].sum())
    if step%40==0:print('V23_FULL_EPISODE_REPLAY',step,flush=True)
counts={key:int(measured[key].sum()) for key in ('success_once','handle_grasped_once','forbidden_contact_once',
    'arm_contact_once','crossbar_contact_once','gripper_body_contact_once','collision_free_success_once',
    'wrist_outward_grasp_once','wrist_outward_success_once','outward_clean_success_once')}
assert counts['success_once']>=8 and counts['handle_grasped_once']>=16,counts
assert final_events==N
summary=dict(passed=True,gpu=gpu,checkpoint=str(checkpoint),checkpoint_sha256=digest,seed=1,envs=N,steps=120,
    strict_checkpoint_load=True,all_finite=True,episode_counts=counts,all_episode_lengths=120,
    early_resets=0,horizon_resets=final_events,opened_after_prior_contact=int(later_open.sum()),
    contact_frame_fraction=contact_frames/(N*120),posture_reward_zero_at_every_step=True,mean_raw_per_step={k:v/(N*120) for k,v in totals.items()},
    reward_identity_max_error=max_error,seconds=time.monotonic()-began,training_started=False,
    note='Frozen V18 final policy and paired reward rescoring, NOT learned V23 results.')
emit('validation_v23.json',summary)
print('V23_VALIDATION_PASSED',json.dumps(summary),flush=True)
env.close();sys.stdout.flush();os._exit(0)
