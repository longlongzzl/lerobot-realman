"""End-to-end random Ours PPO, one actor controls all eight coordinates."""
import hashlib
import json
import math
import time
from pathlib import Path
import gymnasium as gym
import torch
from physical import ROOT,ENV,read
from curriculum import DrawerCurriculum
from scene import free_cabinet
import drawer_ppo_impl_v24 as impl
from drawer_ppo_v24 import train,PPOArgs


def save_health(iteration,steps,count,kl,loss,agent,valid_samples):
    row=dict(iteration=iteration,training_steps=steps,optimizer_steps=count,kl=float(kl),policy_loss=float(loss),
             valid_workspace_samples=valid_samples,
             time=time.time(),healthy=count>0 and math.isfinite(float(kl)) and math.isfinite(float(loss)))
    with (ROOT/'health.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    if iteration==1 or iteration%8==0:
        tmp=ROOT/'latest.tmp'
        torch.save(agent.state_dict(),tmp)
        tmp.replace(ROOT/'latest.pt')
    if iteration<=3 or iteration%16==0:print('ACTUAL_PPO',row,flush=True)
    assert row['healthy'],row


def record_unusable_rollout(iteration,steps,valid_samples):
    assert 0<=valid_samples<2
    row=dict(iteration=iteration,training_steps=steps,valid_workspace_samples=valid_samples,
             optimizer_steps=0,healthy=False,reason='insufficient_valid_workspace_samples',
             kl=None,policy_loss=None,time=time.time())
    with (ROOT/'health.jsonl').open('a') as f:
        f.write(json.dumps(row)+'\n')
    print('SKIPPED_PPO_ROLLOUT',row,flush=True)


def init_audit(agent):
    contract=read('RUN_CONTRACT.json')
    if contract.get('checkpoint'):
        (ROOT/'initialization.json').write_text(json.dumps(dict(checkpoint=contract['checkpoint'],
            sha256=contract['checkpoint_sha256'],source_iteration=contract['resume_iteration'],
            optimizer_restored=False),indent=2))
        return
    grasp_only=contract.get('objective')=='stable_grasp'
    with torch.no_grad():
        agent.actor_logstd[:,-1].fill_(-1.4)
        if grasp_only and contract.get('initial_jaw_drive_rad') is not None:
            agent.actor_mean[-1].bias[-1].fill_(contract['initial_jaw_drive_rad']/.455-1)
    keys=('actor_mean','critic','feature_net')
    hashes={name:hashlib.sha256(b''.join(t.detach().contiguous().cpu().numpy().tobytes()
            for k,t in agent.state_dict().items() if k.startswith(name))).hexdigest() for name in keys}
    assert len(set(hashes.values()))==3
    (ROOT/'initialization.json').write_text(json.dumps(dict(seed=714302,checkpoint=None,hashes=hashes,
             actor_trainable=all(t.requires_grad for t in agent.actor_mean.parameters()),
             initial_jaw_bias=float(agent.actor_mean[-1].bias[-1].detach()),
             initial_grip_sigma=float(agent.actor_logstd[0,-1].exp())),indent=2))


def install_native_ppo_hooks():
    # Use the project implementation for rollout, GAE, visual/ROI training and optimization.
    # Both rollout and update use the same likelihood of the executed absolute jaw command.
    import inspect
    from grip_executed_density import executed_joint_log_prob
    impl.executed_joint_log_prob=executed_joint_log_prob
    import textwrap
    method=textwrap.dedent(inspect.getsource(impl.Agent.get_action_and_value))
    needle='probs.log_prob(action).sum(1)'
    assert method.count(needle)==1
    local={}
    exec(compile(method.replace(needle,'executed_joint_log_prob(probs,action)'),'<executed grip density>','exec'),impl.__dict__,local)
    impl.Agent.get_action_and_value=local['get_action_and_value']
    impl.audit_initialize=init_audit
    impl.audit_health=save_health
    impl.record_unusable_rollout=record_unusable_rollout
    source=inspect.getsource(impl.train)
    # Keep the full LR and ROI schedules when comparing an early checkpoint.
    contract=read('RUN_CONTRACT.json')
    cap=contract['training_cap_per_arm']
    offset=contract.get('resume_iteration',0)
    rounds,remainder=divmod(cap,128*160)
    assert not remainder and 1<=rounds<=2048
    if rounds<2048:
        loop='for iteration in range(1, args.num_iterations + 1):'
        assert source.count(loop)==1
        source=source.replace(loop,f'for iteration in range({offset+1}, min(args.num_iterations, {offset+rounds}) + 1):')
    if offset:
        assert source.count('    global_step = 0\n')==1
        source=source.replace('    global_step = 0\n',f'    global_step = {offset*128*160}\n')
    changes={
        '    if args.checkpoint:\n':'    audit_initialize(agent)\n    if args.checkpoint:\n',
        '        for step in range(0, args.num_steps):':'        valid_workspace=torch.zeros_like(rewards,dtype=torch.bool)\n        for step in range(0, args.num_steps):\n            valid_workspace[step]=~infos["workspace_failure"]',
        '            next_done = torch.logical_or(terminations, truncations).to(torch.float32)':
            '            workspace_failure=infos.get("final_info",infos)["workspace_failure"]\n            next_done=(terminations|truncations|workspace_failure).float()',
        'terminal_bootstrap(terminal_values, terminations[done_mask])':'terminal_bootstrap(terminal_values, (terminations|workspace_failure)[done_mask])',
        '        b_inds = np.arange(args.batch_size)':('        b_inds = np.flatnonzero(valid_workspace.flatten().cpu().numpy())\n'
            '        if len(b_inds)<2:\n            record_unusable_rollout(iteration,global_step,len(b_inds))\n            continue'),
        'for start in range(0, args.batch_size, args.minibatch_size):':'for start in range(0, len(b_inds), args.minibatch_size):',
        '                mb_advantages = b_advantages[mb_inds]':'                if len(mb_inds)<2:continue\n                mb_advantages = b_advantages[mb_inds]',
        '        agent.eval()\n        if iteration % args.eval_freq':'        updates_this_round=0\n        agent.eval()\n        if iteration % args.eval_freq',
        '                optimizer.step()':'                optimizer.step()\n                updates_this_round+=1',
        '        print("SPS:",':'        audit_health(iteration,global_step,updates_this_round,approx_kl,pg_loss,agent,len(b_inds))\n        print("SPS:",',
    }
    for old,new in changes.items():
        assert source.count(old)==1,old
        source=source.replace(old,new)
    old_condition='if iteration % args.eval_freq == 1:'
    assert source.count(old_condition)==1
    source=source.replace(old_condition,f'if iteration in (5,17,{offset+1}) or iteration % args.eval_freq == 1:')
    exec(compile(source,'<audited Ours PPO>','exec'),impl.__dict__)
    original=impl.Logger.add_scalar
    def log(self,tag,value,step):
        if tag.startswith('train/') and step%20480:return
        return original(self,tag,value,step)
    impl.Logger.add_scalar=log


def make_args():
    cfg=read('env_config.json')
    cfg['max_episode_steps']=320
    args=PPOArgs(env_id=ENV,env_kwargs=cfg,exp_name='fresh_clean_drawer',seed=714302,
                 checkpoint=read('RUN_CONTRACT.json').get('checkpoint'),tcl_weight=0.,total_timesteps=128*160*2048,num_envs=128,num_eval_envs=32,
                 num_steps=160,num_eval_steps=320,eval_freq=64,reconfiguration_freq=1,eval_reconfiguration_freq=1,
                 learning_rate=6e-5,update_epochs=4,num_minibatches=32,target_kl=.035,anneal_lr=False,
                 fixed_eval_seed=741913,act_type=1,track=False,capture_video=False,save_model=True,
                 render_mode='sensors',alpha=.2,end_alpha=.2)
    args.net_type='4'
    args.choice=10
    args.use_attn=1
    args.z_detach=0
    args.critic_use_pi=1
    return args


def main():
    checkpoint=read('RUN_CONTRACT.json').get('checkpoint')
    if checkpoint:
        assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()==read('RUN_CONTRACT.json')['checkpoint_sha256']
    else:
        assert not any(ROOT.glob('*.pt')), 'fresh experiment requires an empty checkpoint directory'
    free_cabinet(5.)
    wrapper=DrawerCurriculum
    if read('RUN_CONTRACT.json').get('objective')=='stable_grasp':
        from grasp_only import StableGrasp
        wrapper=StableGrasp
    original=gym.make
    def make(task,*args,**kwargs):
        env=original(task,*args,**kwargs)
        return wrapper(env) if task==ENV else env
    gym.make=make
    install_native_ppo_hooks()
    train(make_args())


if __name__=='__main__':
    main()

