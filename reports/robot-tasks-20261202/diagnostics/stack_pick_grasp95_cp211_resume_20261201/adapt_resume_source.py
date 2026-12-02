"""Apply the resume hooks to the pinned Stack trainer."""
def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Nonunique trainer anchor: {old!r}")
    return text.replace(old, new)


def continuation_source(text):
    text=change(text, '"""Stack grasp-first run with fresh random parameters and empty Adam."""',
                      '"""Continue the pinned Stack policy, optimizer and training schedules."""')
    text=change(text,"    # Keep the reference alpha schedule during the bounded prefix.",
                     """    text = text.replace("next_obs, infos = envs.reset(seed=args.seed)",
                        "next_obs, infos = envs.reset(seed=_CONTINUATION_SCENE_SEED)", 1)
    # Keep the original cumulative alpha schedule.""")
    text=change(text,"    assert spec['initialization']=='random_model_empty_adam' and spec['parent_checkpoint'] is None",
                     """    from resume_state import ORIGIN, PARENT_SHA, PARENT_UPDATES, read_parent, restore
    assert spec['initialization']=='resume_full_adam_rng'
    assert spec['parent_checkpoint']==PARENT_SHA and spec['origin_iteration']==ORIGIN""")
    text=change(text,"    m._REFERENCE_ALPHA_ROUNDS=125829120//(128*320)",
                     """    m._REFERENCE_ALPHA_ROUNDS=125829120//(128*320)
    m._CONTINUATION_SCENE_SEED=spec['continuation_scene_seed']""")
    text=change(text,"    assert ledger['charged_model_steps']==ledger['completed_model_steps']==ledger['actual_optimizer_updates']==0\n    assert not ledger['attempts']",
                     """    assert ledger['charged_model_steps']==(ORIGIN+1)*128*320
    assert ledger['completed_model_steps']==ORIGIN*128*320
    assert ledger['completed_iterations']==ORIGIN and ledger['actual_optimizer_updates']==PARENT_UPDATES
    assert len(ledger['attempts'])==ORIGIN+1
    assert ledger['attempts'][-1]['iteration']==ORIGIN+1""")
    text=change(text,"        assert bool((action[:,-1]>0).any()) and bool((action[:,-1]<0).any())",
                     "        assert bool(torch.isfinite(action).all())")
    text=change(text,"scope='same initial observation, same actions, restored RNG; actual actor/PPO logprob route'",
                     "scope='same resume observation, same actions, restored RNG; actual actor/PPO logprob route'")
    start=text.index("    def start_random(")
    end=text.index("    native_lr=m._stack_set_lr",start)
    text=text[:start]+"""    def start_resume(agent,optimizer,args):
        assert args.checkpoint is None and not resume.exists() and not optimizer.state
        parent=read_parent(R/'inputs/resume_parent.pt')
        assert all(parent['budget'][k]==ledger[k] for k in ('completed_model_steps',
                                                              'actual_optimizer_updates'))
        assert parent['budget']['attempts']==ledger['attempts'][:-1]
        assert parent['budget']['charged_model_steps']+args.batch_size==ledger['charged_model_steps']
        restore(parent,agent,optimizer)
        zero_kl(agent)
        atomic(A/'RESUME_INIT.json',dict(parent_checkpoint=PARENT_SHA,seed=args.seed,
               scene_seed=spec['continuation_scene_seed'],scene_state_recreated=True,model_steps=parent['step'],
               completed_iterations=ORIGIN,next_iteration=ORIGIN+1,optimizer_updates=PARENT_UPDATES,
               model_tensors=len(parent['agent']),adam_states=len(parent['optimizer']['state']),
               model_exact=True,adam_exact=True,rng_states_restored=4))
        return ORIGIN+1
    m._stack_resume=start_resume
"""+text[end:]
    text=change(text,"continuation_scores.probe(agent,env,iteration,0,target)",
                     "continuation_scores.probe(agent,env,iteration,ORIGIN,target)")
    text=change(text,"exp_name='stack_pick_grasp95_fresh'","exp_name='stack_pick_grasp95_resume_cp211'")
    return text

