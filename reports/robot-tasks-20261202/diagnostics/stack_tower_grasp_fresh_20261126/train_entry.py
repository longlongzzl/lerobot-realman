"""Stack grasp-first run with fresh random parameters and empty Adam."""
import hashlib,importlib.util,json,os,random,sys,time,traceback,math,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent
A=R/'artifacts';A.mkdir(exist_ok=True)

def atomic(p,data):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2));t.replace(p)

def adapt_trainer(text):
    media='                                      use_video=True,'
    assert text.count(media)==1
    text=text.replace(media,'                                      use_video=False,')
    flush='        _stack_flush(logger, global_step, iteration, agent, optimizer, approx_kl, args.max_grad_norm, clipfracs, args.update_epochs * args.num_minibatches, args)'
    assert text.count(flush)==1
    text=text.replace(flush,flush+'\n        _stack_checkpoint_probe(agent, eval_envs, iteration, args.num_iterations)')
    # Keep the reference alpha schedule during the bounded prefix.
    start = text.index('        if iteration < args.alpha')
    end = text.index('        #', start)
    schedule = text[start:end].replace('args.num_iterations', '_REFERENCE_ALPHA_ROUNDS')
    return text[:start] + schedule + text[end:]

def main():
    import numpy as np
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    spec=json.loads((R/'EXPERIMENT.json').read_text())
    cap=spec['authorized_model_step_cap']
    assert spec['initialization']=='random_model_empty_adam' and spec['parent_checkpoint'] is None
    batch=spec['batch']
    assert batch['planned_model_steps']==batch['rounds']*128*96<=cap
    assert batch['max_optimizer_updates']==batch['rounds']*32*8
    assert hashlib.sha256((R/'stack_grasp_reward.py').read_bytes()).hexdigest()==spec['reward_sha256']
    qualification=json.loads((R/'TRAINING_QUALIFICATION.json').read_text())
    actual_native=qualification['native_reset_qualified']
    if qualification.get('runtime_native_report'):
        report=json.loads((R/qualification['runtime_native_report']).read_text())
        actual_native=report['passed'] and report['rebuilds']>=8
    assert qualification['passed'] and qualification['inherited_dr_review_passed'] and actual_native
    memory_smoke=os.environ.get('STACK_ABS_HOME_PHASE')=='memory_smoke20'
    bounded_trial=os.environ.get('STACK_ABS_HOME_PHASE')=='bounded_trial73'
    assert qualification['training_memory_smoke_qualified'] or ((memory_smoke or bounded_trial) and qualification['reference_bootstrap_reviewed'])
    assert not (R/'inputs/absolute_init.pt').exists()
    assert not (A/'resume.pt').exists(), 'fresh ticket cannot load a resume checkpoint'
    os.environ.update(STACK_GRIPPER='abs',STACK_LIGHT='std',STACK_LOG=str(A/'iterations.jsonl'),
         STACK_ACTOR_LR='3e-4',STACK_CRITIC_WARM='0',STACK_WARM_BASE='1',STACK_BOUND_C='0',
         STACK_LOGSTD_G='',STACK_SAVE_EVERY='0',STACK_SEG_ITERS='0')
    sys.path[:0]=[str(R),str(R/'env/source'),str(R/'env/scripts')]
    import background_cache
    background_cache.install(A/'background_cache.jsonl')
    import runtime_install
    task_id=runtime_install.install(R/'inputs/train_bank.pt')
    import terminal_telemetry
    terminal_telemetry.install(sys.modules['stack_cube_5cm_v44_source'].RM75StackCubeEnv,evaluation_only=True)
    print('STACK_ABS_RETRY_HOME_CONTRACT '+json.dumps(dict(task_version='RM75StackTowerGrasp-v1',
          gripper='absolute',home_required=True,actual_arm_l2=.2,actual_arm_speed=.2,
          home_consecutive_controls=10,horizon=320,curriculum=[.5,.3,.2])),flush=True)
    import gymnasium as gym
    make=gym.make
    def create(env_id,*args,**kwargs):
        kwargs['max_episode_steps']=320
        env=make(task_id if env_id=='RM75StackCube-v1' else env_id,*args,**kwargs)
        # ManiSkill replaces Gym's TimeLimit; its outer EnvSpec can have no
        # horizon. Check the active truncation wrapper used by the vector env.
        from mani_skill.utils.gym_utils import find_max_episode_steps_value
        horizon=find_max_episode_steps_value(env)
        assert horizon==320,('active TimeLimit horizon',horizon)
        atomic(A/('HORIZON_%s.json'%kwargs.get('num_envs')),dict(
            active_max_episode_steps=horizon,
            gym_spec_max_episode_steps=env.spec.max_episode_steps,
            num_envs=kwargs.get('num_envs')))
        env.unwrapped._new_curriculum=kwargs.get('num_envs')==128
        return env
    gym.make=create
    source=R/'trainer_parent.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='8b1b1197ebe92ed7c5492b1b18bd87ec248b917606d56367b356d05cb8b1af96'
    text=adapt_trainer(source.read_text())
    import types
    m=types.ModuleType('stack_abs_home_ppo');m.__file__=str(source);sys.modules[m.__name__]=m
    m._REFERENCE_ALPHA_ROUNDS=10000000//(128*96)
    exec(compile(text,str(source),'exec'),m.__dict__)
    from action_domain import GRIPPER_STD_FLOOR, stable_agent_class
    m.Agent=stable_agent_class(m.Agent)
    original_agent_init=m.Agent.__init__
    def agent_init(self,*args,**kwargs):
        original_agent_init(self,*args,**kwargs)
        self._qualification_obs=kwargs['sample_obs']
    m.Agent.__init__=agent_init
    ledger_path=A/'BUDGET.json'
    planned=int(spec['batch']['planned_model_steps'])
    ledger=json.loads(ledger_path.read_text())
    assert ledger['authorized_model_step_cap']==cap
    assert ledger['charged_model_steps']==ledger['completed_model_steps']==ledger['actual_optimizer_updates']==0
    assert not ledger['attempts']
    counters=dict(training_calls_attempted=0,training_calls_returned=0,evaluation_calls_attempted=0,
                  evaluation_calls_returned=0,training_transition_attempts=0,evaluation_transition_attempts=0)
    native_step=m.ManiSkillVectorEnv.step
    sampled=torch.zeros(4,device='cuda',dtype=torch.int64)
    def measured_step(env,action):
        n=len(action);kind='training' if n==128 else 'evaluation'
        counters[kind+'_calls_attempted']+=1
        counters[kind+'_transition_attempts']+=n
        try:
            result=native_step(env,action)
            counters[kind+'_calls_returned']+=1
            if n==128:
                gripper=action[:,-1]
                sampled.add_(torch.stack([(gripper>0).sum(),(gripper<0).sum(),
                                          (gripper>=1).sum(),(gripper<=-1).sum()]))
            final=result[-1].get('final_info')
            if final is not None:
                length=final['episode']['episode_len']
                assert bool((length==320).all()),('episode was cut below320',length.tolist())
                state=result[-1]['final_private_state']
                expected=runtime_install.stack_private_info(final)
                assert state is not None and state.shape==(n,21)
                assert torch.equal(state,expected),'terminal critic state must use pre-reset poses'
                atomic(A/('TERMINAL_PRIVATE_%s.json'%n),dict(passed=True,
                    shape=list(state.shape),episode_length=320,source='pre-reset final_info poses'))
            return result
        finally:
            atomic(A/'ENVIRONMENT_COUNTS.json',counters)
    m.ManiSkillVectorEnv.step=measured_step
    resume=A/'resume.pt'
    def zero_kl(agent):
        state=(torch.get_rng_state(),torch.cuda.get_rng_state_all(),np.random.get_state(),random.getstate())
        obs=agent._qualification_obs
        private=torch.zeros((128,21),device='cuda')
        with torch.no_grad():
            action,old,*_=agent.get_action_and_value(obs,private_obs=private,alpha=0.)
            _,new,*_=agent.get_action_and_value(obs,action=action,private_obs=private,alpha=0.)
            error=float((old-new).abs().max())
        torch.set_rng_state(state[0]);torch.cuda.set_rng_state_all(state[1])
        np.random.set_state(state[2]);random.setstate(state[3])
        assert error<1e-4,('zero-update logprob discrepancy',error)
        mean=agent._action_domain_last_mean
        std=float(agent.actor_logstd[0,-1].detach().exp())
        assert bool((mean.abs()<=1).all()) and std>=GRIPPER_STD_FLOOR-1e-6
        assert bool((action[:,-1]>0).any()) and bool((action[:,-1]<0).any())
        atomic(A/'ACTION_DOMAIN.json',dict(mean_min=float(mean.min()),mean_max=float(mean.max()),
              effective_gripper_std=std,closing_samples=int((action[:,-1]>0).sum()),
              opening_samples=int((action[:,-1]<0).sum()),samples=len(action)))
        atomic(A/'ZERO_UPDATE_KL.json',dict(max_abs_logprob_difference=error,optimizer_updates=0,
              scope='same initial observation, same actions, restored RNG; actual actor/PPO logprob route'))
        if os.environ.get('STACK_ABS_HOME_QUEUE_ROOT'):
            launch=Path(os.environ['STACK_ABS_HOME_QUEUE_ROOT'])/(os.environ['STACK_ABS_HOME_JOB_ID']+'.launch.json')
            expected=json.loads(launch.read_text())['gpu_uuid']
            gpu_rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
            own=[r.split(',')[0].strip() for r in gpu_rows.splitlines() if r.split(',')[1].strip()==str(os.getpid())]
            assert own and set(own)=={expected},('actual training GPU differs from canonical lease',own,expected)
            atomic(A/'TRAINING_GPU_BINDING.json',dict(passed=True,pid=os.getpid(),gpu_uuids=own))
        del agent._qualification_obs
    def start_random(agent,optimizer,args):
        assert args.checkpoint is None and not resume.exists()
        assert not optimizer.state, 'fresh Adam must be empty'
        state = {key:value.detach().cpu() for key,value in agent.state_dict().items()}
        assert all(bool(torch.isfinite(value).all()) for value in state.values())
        model0=A/'random_model0.pt'
        with model0.open('xb') as stream:
            torch.save(state,stream)
        atomic(A/'RANDOM_INIT.json',dict(parent_checkpoint=None,seed=args.seed,model_steps=0,adam_states=0,
               tensors=len(state),sha256=hashlib.sha256(model0.read_bytes()).hexdigest()))
        zero_kl(agent)
        return 1
    m._stack_resume=start_random
    native_lr=m._stack_set_lr
    round_clock=[None]
    def begin(optimizer,iteration,args):
        round_clock[0]=time.monotonic()
        native_lr(optimizer,iteration,args)
        assert all(group['lr']==args.learning_rate for group in optimizer.param_groups)
        sampled.zero_()
        assert ledger['charged_model_steps']+args.batch_size<=cap
        ledger['charged_model_steps']+=args.batch_size
        ledger['attempts'].append(dict(iteration=iteration,charged=args.batch_size,at=time.time()))
        atomic(ledger_path,ledger)
    m._stack_set_lr=begin
    def pause_if_requested(iteration,target):
        stop=Path(os.environ.get('OURS_STOP_FILE',str(R/'stop_request.json')))
        if stop.exists() and iteration<target:
            sidecar=json.loads(resume.with_suffix('.pt.json').read_text())
            atomic(R/'SAFE_PAUSED.json',dict(step=sidecar['step'],checkpoint_sha256=sidecar['sha256'],
                  stop_sha256=hashlib.sha256(stop.read_bytes()).hexdigest(),at=time.time(),
                  reason='original resource stop honored at complete optimizer/checkpoint/ledger boundary'))
            sys.stdout.flush();sys.stderr.flush();os._exit(0)
    def save(agent,optimizer,iteration,args):
        assert all(bool(torch.isfinite(p).all()) for p in agent.parameters()), 'nonfinite model'
        step=iteration*args.batch_size
        ledger['completed_model_steps']=step;ledger['completed_iterations']=iteration
        st=dict(agent=agent.state_dict(),optimizer=optimizer.state_dict(),iteration=iteration,step=step,
                rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),
                rng_np=np.random.get_state(),rng_py=random.getstate(),budget=dict(ledger))
        tmp=resume.with_suffix('.tmp');torch.save(st,tmp);tmp.replace(resume)
        atomic(ledger_path,ledger)
        digest=hashlib.sha256(resume.read_bytes()).hexdigest()
        atomic(resume.with_suffix('.pt.json'),dict(sha256=digest,step=step,iteration=iteration))
        if iteration==20:
            atomic(A/'MEMORY_SMOKE_COMPLETE.json',dict(completed_iterations=20,
                   completed_model_steps=step,charged_model_steps=ledger['charged_model_steps'],
                   original_total_plan_iterations=spec['batch']['rounds'],remaining_model_steps=planned-step,
                   reason='planned in-budget memory checkpoint; full trial continues under original guard',
                   scientific_acceptance=False))
            if memory_smoke:
                sys.stdout.flush();sys.stderr.flush();os._exit(0)
        pause_if_requested(iteration,args.num_iterations)
    m._stack_ckpt_seg=save
    import continuation_scores
    def checkpoint_probe(agent,env,iteration,target):
        if iteration==target:
            atomic(A/'FINAL_MODEL_READY.json',dict(model_steps=planned,charged=ledger['charged_model_steps'],
                  optimizer_updates=ledger['actual_optimizer_updates']))
        try:
            continuation_scores.probe(agent,env,iteration,0,target)
        except RuntimeError:
            pause_if_requested(iteration,target)
            raise
        pause_if_requested(iteration,target)
    m._stack_checkpoint_probe=checkpoint_probe
    flush=m._stack_flush
    def report(*args,**kwargs):
        actual=m._STACK['n_upd']
        cfg=args[-1]
        expected=cfg.update_epochs*cfg.num_minibatches
        closing,opening,full_close,full_open=sampled.tolist()
        finite=all(bool(torch.isfinite(p).all()) for p in args[3].parameters())
        grad_finite=all(math.isfinite(float(v)) for v in m._STACK['g_total'])
        kl_finite=math.isfinite(float(args[5]))
        elapsed=time.monotonic()-round_clock[0]
        health=dict(iteration=int(args[2]),step=int(args[1]),actual=actual,planned=expected,
             healthy=bool(finite and grad_finite and kl_finite and actual>=.5*expected),model_finite=finite,
             gradient_finite=grad_finite,kl_finite=kl_finite,
             sps=cfg.batch_size/elapsed,elapsed_seconds=elapsed,
             opening_samples=opening,closing_samples=closing,full_open_samples=full_open,
             full_close_samples=full_close,actor_lr=args[4].param_groups[0]['lr'],
             effective_gripper_std=float(args[3].actor_logstd[0,-1].detach().exp()),
             definition='actual optimizer updates>=50% planned and finite model; no outer-loop stop or LR change')
        with (R/'health.jsonl').open('a') as f:f.write(json.dumps(health)+'\n')
        ledger['actual_optimizer_updates']+=actual
        atomic(ledger_path,ledger)
        return flush(*args,**kwargs)
    m._stack_flush=report
    cfg=m.PPOArgs()
    settings=dict(env_id='RM75StackCube-v1',num_envs=128,num_steps=96,num_eval_envs=32,
       num_eval_steps=320,total_timesteps=planned,update_epochs=8,num_minibatches=32,
       learning_rate=3e-4,target_kl=.2,gamma=.95,gae_lambda=.95,
       alpha=.2,end_alpha=.4,sigma=.2,tcl_weight=1.,tcl_choice=5,search_entropy=1,
       act_type=1,net_type='4',choice=10,use_attn=1,z_detach=0,critic_use_pi=1,
       control_mode='pd_joint_target_delta_pos',seed=spec['training_seed'],partial_reset=False,
       eval_partial_reset=False,reconfiguration_freq=5,eval_reconfiguration_freq=1,
       capture_video=False,save_model=False,eval_freq=1,track=False,
       checkpoint=None,anneal_lr=False,finite_horizon_gae=False,exp_name='stack_tower_grasp_fresh')
    for k,v in settings.items():setattr(cfg,k,v)
    cfg.env_kwargs=json.loads((R/'env_kwargs.json').read_text())
    atomic(A/'TRAIN_CONFIG.json',dict(settings,env_kwargs=cfg.env_kwargs))
    m.train(cfg)
    assert ledger['completed_model_steps']==planned
    atomic(A/'TRAINING_COMPLETE.json',dict(model_steps=planned,charged=ledger['charged_model_steps'],
          optimizer_updates=ledger['actual_optimizer_updates'],scientific_acceptance=False,
          independent_normal_start_evaluation_pending=False))

if __name__=='__main__':
    code=0
    try:main()
    except BaseException as e:
        atomic(A/'TRAINING_FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),automatic_retry=False))
        traceback.print_exc();code=1
    sys.stdout.flush();sys.stderr.flush();os._exit(code)
