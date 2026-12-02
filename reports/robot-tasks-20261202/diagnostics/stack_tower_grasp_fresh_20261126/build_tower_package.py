"""Build a fresh Stack trial from the pinned Stack and Tower sources."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
SCRATCH = PROJECT / "tmp/stack_abs_retry_home_20261111"
PREVIOUS = ROOT.parent / "stack_grasp_capture_fresh_20261125"
TOWER = (ROOT.parent / "tower_stackcube_literal_restore_20261116/recovery_r2/recovery_r3"
         / "clean_grasp_visual_v16/transport_research_20261122/phase_handoff_candidate")
BATCH = 128 * 96
UPDATES = 32 * 8


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Source anchor not unique: {old!r}")
    return text.replace(old, new)


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()


def main(rounds):
    with tarfile.open(SCRATCH / "stack_grasp_capture_fresh_package.tar") as package:
        bundle = {member.name: package.extractfile(member).read()
                  for member in package if member.isfile()}
    manifest = json.loads(bundle.pop("SOURCE_MANIFEST.json"))
    assert manifest == {name: hashlib.sha256(data).hexdigest() for name, data in bundle.items()}

    bundle["stack_grasp_reward.py"] = (ROOT / "stack_grasp_reward.py").read_bytes()
    bundle["preflight_reference.py"] = (ROOT / "preflight_reference.py").read_bytes()
    for name in ("action_domain.py", "lift_geometry.py"):
        bundle[name] = (TOWER / name).read_bytes()
    for name in ("runtime_install.py", "train_entry.py"):
        bundle[name] = bundle[name].replace(b"RM75StackGraspCapture-v1", b"RM75StackTowerGrasp-v1")

    train = bundle["train_entry.py"].decode()
    start = train.index("    loop='    for iteration")
    end = train.index("    flush=", start)
    train = train[:start] + train[end:]
    train = edit(train, "    return text\n", """    # Keep the reference alpha schedule during the bounded prefix.
    start = text.index('        if iteration < args.alpha')
    end = text.index('        #', start)
    schedule = text[start:end].replace('args.num_iterations', '_REFERENCE_ALPHA_ROUNDS')
    return text[:start] + schedule + text[end:]
""")
    train = edit(train, "    assert cap==3000000 and spec['batch']['planned_model_steps']==73*40960",
                 """    batch=spec['batch']
    assert batch['planned_model_steps']==batch['rounds']*128*96<=cap
    assert batch['max_optimizer_updates']==batch['rounds']*32*8""")
    train = edit(train, "STACK_ACTOR_LR='3e-5',STACK_CRITIC_WARM='2'", "STACK_ACTOR_LR='3e-4',STACK_CRITIC_WARM='0'")
    train = edit(train, "    m._stack_scene_seed=runtime_install.reconfigure_seed",
                 "    m._REFERENCE_ALPHA_ROUNDS=10000000//(128*96)")
    train = edit(train, "    original_agent_init=m.Agent.__init__",
                 """    from action_domain import GRIPPER_STD_FLOOR, stable_agent_class
    m.Agent=stable_agent_class(m.Agent)
    original_agent_init=m.Agent.__init__""")
    train = edit(train, "    native_step=m.ManiSkillVectorEnv.step", """    native_step=m.ManiSkillVectorEnv.step
    sampled=torch.zeros(4,device='cuda',dtype=torch.int64)""")
    train = edit(train, "            counters[kind+'_calls_returned']+=1", """            counters[kind+'_calls_returned']+=1
            if n==128:
                gripper=action[:,-1]
                sampled.add_(torch.stack([(gripper>0).sum(),(gripper<0).sum(),
                                          (gripper>=1).sum(),(gripper<=-1).sum()]))""")
    train = edit(train, "        assert error<1e-4,('zero-update logprob discrepancy',error)",
                 """        assert error<1e-4,('zero-update logprob discrepancy',error)
        mean=agent._action_domain_last_mean
        std=float(agent.actor_logstd[0,-1].detach().exp())
        assert bool((mean.abs()<=1).all()) and std>=GRIPPER_STD_FLOOR-1e-6
        assert bool((action[:,-1]>0).any()) and bool((action[:,-1]<0).any())
        atomic(A/'ACTION_DOMAIN.json',dict(mean_min=float(mean.min()),mean_max=float(mean.max()),
              effective_gripper_std=std,closing_samples=int((action[:,-1]>0).sum()),
              opening_samples=int((action[:,-1]<0).sum()),samples=len(action)))""")
    train = edit(train, "        native_lr(optimizer,iteration,args)", """        native_lr(optimizer,iteration,args)
        assert all(group['lr']==args.learning_rate for group in optimizer.param_groups)
        sampled.zero_()""")
    train = edit(train, "        actual=m._STACK['n_upd'];expected=kwargs.get('n_expected') or 320",
                 """        actual=m._STACK['n_upd']
        cfg=args[-1]
        expected=cfg.update_epochs*cfg.num_minibatches
        closing,opening,full_close,full_open=sampled.tolist()""")
    train = edit(train, "             sps=40960/elapsed,elapsed_seconds=elapsed,",
                 """             sps=cfg.batch_size/elapsed,elapsed_seconds=elapsed,
             opening_samples=opening,closing_samples=closing,full_open_samples=full_open,
             full_close_samples=full_close,actor_lr=args[4].param_groups[0]['lr'],
             effective_gripper_std=float(args[3].actor_logstd[0,-1].detach().exp()),""")
    train = edit(train, "    settings=dict(env_id='RM75StackCube-v1',num_envs=128,num_steps=320,num_eval_envs=32,",
                 "    settings=dict(env_id='RM75StackCube-v1',num_envs=128,num_steps=96,num_eval_envs=32,")
    train = edit(train, "num_eval_steps=320,total_timesteps=planned,update_epochs=8,num_minibatches=40,",
                 "num_eval_steps=320,total_timesteps=planned,update_epochs=8,num_minibatches=32,")
    train = edit(train, "eval_partial_reset=False,reconfiguration_freq=2,eval_reconfiguration_freq=1,",
                 "eval_partial_reset=False,reconfiguration_freq=5,eval_reconfiguration_freq=1,")
    train = edit(train, "checkpoint=None,exp_name='stack_grasp_capture_fresh'",
                 "checkpoint=None,anneal_lr=False,finite_horizon_gae=False,exp_name='stack_tower_grasp_fresh'")
    bundle["train_entry.py"] = train.encode()

    native = bundle["native_entry.py"].decode()
    native = edit(native, "    assert not bool(u.get_info()['lift_ever'].any()), 'reset cannot provide a qualified lift'",
                  "    assert not bool(u.get_info()['grasp_bilateral_contact'].any()), 'normal reset starts without a grasp'")
    native = edit(native, "    from stack_grasp_reward import acquisition_terms\n", "")
    native = edit(native, "('grasp_bilateral_streak','lift_bilateral_streak','grasp_event','lift_event')",
                  "('grasp_bilateral_contact','grasp_pad_distance')")
    start = native.index("        _,closed_credit=")
    end = native.index("        q.append(", start)
    native = native[:start] + """        expected=u.compute_dense_reward(obs=None,action=action,info=info)/8
        assert torch.allclose(reward.flatten(),expected,atol=1e-6)
        measured_capture.append(dict(pad_min=float(distances.min()),pad_max=float(distances.max()),
                                     normalized_reward_verified=True))
""" + native[end:]
    bundle["native_entry.py"] = native.encode()

    evaluate = bundle["eval_trial_outcomes.py"].decode()
    evaluate = edit(evaluate, "'bilateral_hold_5', 'bilateral_lift_hold_10',",
                    "'bilateral_hold_3', 'bilateral_hold_5', 'bilateral_lift_hold_10',")
    evaluate = edit(evaluate, "    count_held = torch.zeros_like(first['held_5'])", """    count_held = torch.zeros_like(first['held_5'])
    grasp_streak = torch.zeros_like(count_held)
    lift_streak = torch.zeros_like(count_held)""")
    evaluate = edit(evaluate, """        first_step(first['bilateral_hold_5'], info['grasp_bilateral_streak'] >= 5, step)
        first_step(first['bilateral_lift_hold_10'], info['lift_bilateral_streak'] >= 10, step)""",
                    """        from lift_geometry import bottom_clearance
        bilateral = info['grasp_bilateral_contact']
        cube = env.unwrapped.cube_a
        clearance = bottom_clearance(cube.pose, env.unwrapped.cube_half_sizes)
        grasp_streak = torch.where(bilateral, grasp_streak + 1, 0)
        lift_streak = torch.where(bilateral & (clearance >= .04), lift_streak + 1, 0)
        first_step(first['bilateral_hold_3'], grasp_streak >= 3, step)
        first_step(first['bilateral_hold_5'], grasp_streak >= 5, step)
        first_step(first['bilateral_lift_hold_10'], lift_streak >= 10, step)""")
    evaluate = edit(evaluate, "(info['lift_bilateral_streak']>=10)", "(lift_streak>=10)")
    bundle["eval_trial_outcomes.py"] = evaluate.encode()
    evaluation = bundle["continuation_scores.py"].decode().replace("40960", "(128*96)")
    evaluation = edit(evaluation, "    final = iteration == target", """    final = iteration == target
    final_seeds = 1 if target <= 3 else 8""")
    evaluation = edit(evaluation, "41009 if final", "41001+final_seeds if final")
    evaluation = edit(evaluation, "42009)", "42001+final_seeds)")
    evaluation = edit(evaluation, "== 256", "== 32*final_seeds")
    bundle["continuation_scores.py"] = evaluation.encode()

    spec = json.loads(bundle["EXPERIMENT.json"])
    spec.update(
        task_version="RM75StackTowerGrasp-v1",
        authorized_model_step_cap=rounds*BATCH,
        batch=dict(num_envs=128, rollout=96, rounds=rounds, planned_model_steps=rounds*BATCH,
                   minibatch_size=384, num_minibatches=32, update_epochs=8, max_optimizer_updates=rounds*UPDATES),
        reward_sha256=hashlib.sha256(bundle["stack_grasp_reward.py"]).hexdigest(),
        experiment_design="Tower lower-pair reward and action domain on Stack. Retain both curricula and HOME.",
        authorization=dict(user_instruction="改；前序要求重新训练、不续训",
                           initial_training_cap=rounds*BATCH, reason="Fresh Tower-aligned change verification"),
    )
    bundle["EXPERIMENT.json"] = json_bytes(spec)
    assert {name for name in bundle if name.endswith(".pt")} == {
        "inputs/train_bank.pt", "inputs/heldout_empty.pt", "inputs/placed_bank.pt"}
    for name, data in bundle.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    bundle["SOURCE_MANIFEST.json"] = json_bytes(
        {name: hashlib.sha256(data).hexdigest() for name, data in bundle.items()})
    with tarfile.open(SCRATCH / "stack_tower_grasp_fresh_package.tar", "w") as package:
        for name, data in bundle.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            package.addfile(member, io.BytesIO(data))
    for name in ("EXPERIMENT.json", "train_entry.py", "native_entry.py", "eval_trial_outcomes.py",
                 "continuation_scores.py", "runtime_install.py", "action_domain.py"):
        (ROOT / name).write_bytes(bundle[name])
    print(json.dumps(dict(files=len(bundle), rounds=rounds, steps=rounds*BATCH, parameters="fresh")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--rounds", type=int, choices=range(1, 245), default=3, metavar="1..244")
    main(cli.parse_args().rounds)
