"""Build the isolated Stack grasp-only experiment from the pinned aligned Stack package."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
TMP = ROOT.parents[1] / "tmp/stack_abs_retry_home_20261111"
BATCH = 128 * 320
TASK = "RM75StackPickGraspOnly-v1"
TRAINER_REFERENCE_STEPS = 125829120


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Source anchor not unique: {old!r}")
    return source.replace(old, new)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def edit_train(train):
    train = replace(train,"batch['rounds']*128*96<=cap","batch['rounds']*128*320<=cap")
    train = replace(train,"batch['rounds']*32*8","batch['rounds']*16*8")
    train = replace(train,"STACK_ACTOR_LR='3e-4'","STACK_ACTOR_LR='1e-4'")
    train = replace(train,"env.unwrapped._new_curriculum=kwargs.get('num_envs')==128",
                    "env.unwrapped._new_curriculum=False")
    train = replace(train,"curriculum=[.5,.3,.2]","curriculum=[1.,0.,0.]")
    train = replace(train,"gripper='absolute',home_required=True",
                    "gripper='absolute',home_required=False")
    train = replace(train,"10000000//(128*96)",f"{TRAINER_REFERENCE_STEPS}//(128*320)")
    train = replace(train,"num_envs=128,num_steps=96,num_eval_envs=32",
                    "num_envs=128,num_steps=320,num_eval_envs=32")
    train = replace(train,"update_epochs=8,num_minibatches=32","update_epochs=8,num_minibatches=16")
    train = replace(train,"learning_rate=3e-4,target_kl=.2,gamma=.95,gae_lambda=.95",
                    "learning_rate=1e-4,target_kl=.05,gamma=.99,gae_lambda=.95")
    train = replace(train,"eval_partial_reset=False,reconfiguration_freq=5","eval_partial_reset=False,reconfiguration_freq=10")
    train = replace(train,"exp_name='stack_capture_aligned_fresh'","exp_name='stack_pick_grasp95_fresh'")
    anchor="""    text=text.replace(flush,flush+'\\n        _stack_checkpoint_probe(agent, eval_envs, iteration, args.num_iterations)')"""
    train = replace(train,anchor,anchor[:-1]+"""+'\\n        if _stack_grasp_target_met(): break')""")
    train = replace(train,"    import continuation_scores\n    def checkpoint_probe",
                    """    import continuation_scores
    target_passed=False
    m._stack_grasp_target_met=lambda: target_passed
    def checkpoint_probe""")
    train = replace(train,"        if iteration==target:\n            atomic(A/'FINAL_MODEL_READY.json'",
                    """        nonlocal target_passed
        if iteration==target:
            atomic(A/'FINAL_MODEL_READY.json'""")
    train = replace(train,"            continuation_scores.probe(agent,env,iteration,0,target)",
                    """            score=continuation_scores.probe(agent,env,iteration,0,target)
            if score:
                n=score['totals']['normal']
                if not iteration==target and 100*n['bilateral_lift_hold_10']>=95*n['episodes']:
                    score=continuation_scores.probe(agent,env,iteration,0,target,confirm=True)
                    n=score['totals']['normal']
                if n['episodes']==256 and n['bilateral_lift_hold_10']>=244:
                    target_passed=True
                    atomic(A/'FINAL_EVALUATION.json',score)
                    atomic(A/'GRASP95_REACHED.json',dict(checkpoint=score['checkpoint'],episodes=256,
                           lifts=n['bilateral_lift_hold_10'],criterion='physical bilateral hold and lowest cube corner >=4cm for 10 controls'))""")
    train = replace(train,"    assert ledger['completed_model_steps']==planned\n    atomic(A/'TRAINING_COMPLETE.json',dict(model_steps=planned",
                    """    assert target_passed or ledger['completed_model_steps']==planned
    atomic(A/'TRAINING_COMPLETE.json',dict(model_steps=ledger['completed_model_steps'],target_grasp95_reached=target_passed""")
    return train


def main(budget):
    with tarfile.open(TMP / "stack_capture_aligned_train_package.tar") as z:
        files = {m.name: z.extractfile(m).read() for m in z if m.isfile()}
    pins = json.loads(files.pop("SOURCE_MANIFEST.json"))
    assert pins == {name: sha(data) for name, data in files.items()}
    original = json.loads((ROOT/"PICK_REFERENCE.json").read_bytes())
    reward = (ROOT/"pick_reference_reflong_grasp_reward.py").read_bytes()
    assert sha(reward)==original["reflong_grasp_reward.py"]
    files["reflong_grasp_reward.py"]=reward
    files["pick_grasp_stage.py"]=(ROOT/"pick_grasp_stage.py").read_bytes()
    for name in ("runtime_install.py","train_entry.py"):
        files[name]=files[name].replace(b"RM75StackCaptureAlignedEpisodeHome-v1",TASK.encode())
    runtime=files["runtime_install.py"].decode()
    runtime=replace(runtime,"    stack_grasp_reward.install(base)",
                    "    stack_grasp_reward.install(base)\n    import pick_grasp_stage\n    pick_grasp_stage.install(base)")
    files["runtime_install.py"]=runtime.encode()
    native=files["native_entry.py"].decode()
    native=replace(native,"info=info)/8","info=info)/6")
    files["native_entry.py"]=native.encode()
    files["train_entry.py"]=edit_train(files["train_entry.py"].decode()).encode()
    eval_=files["continuation_scores.py"].decode().replace("(128*96)","(128*320)")
    eval_=replace(eval_,"def probe(agent, env, iteration, origin, target):","def probe(agent, env, iteration, origin, target, *, confirm=False):")
    eval_=replace(eval_,"    if not startup and iteration != target","    if not confirm and not startup and iteration != target")
    eval_=replace(eval_,"    final = iteration == target","    final = iteration == target or confirm")
    eval_=replace(eval_,"    cases = {'normal': range(41001, 41001+final_seeds if final else 41002 if startup else 41005)}",
                  "    cases = {'normal': range(45101, 45101+final_seeds) if final else range(41001, 41002 if startup else 41005)}")
    eval_=replace(eval_,"    scoring.save(path,result)", """    if confirm:
        path = OUT/f'confirmation_{iteration}.json'
    scoring.save(path,result)""")
    eval_=eval_.rstrip()+"\n    return result\n"
    files["continuation_scores.py"]=eval_.encode()
    cpu=files["preflight_reference.py"].decode()
    cpu=replace(cpu,"    verify_box_route()", "    verify_box_route()\n    from pick_grasp_stage import verify\n    verify()")
    cpu=replace(cpu,"predicted_box_route=True,","predicted_box_route=True, pick_reward_and_events=True,")
    files["preflight_reference.py"]=cpu.encode()
    spec=json.loads(files["EXPERIMENT.json"])
    rounds=budget//BATCH
    spec.pop('home', None)
    spec.update(task_version=TASK, training_seed=1, initialization="random_model_empty_adam",parent_checkpoint=None,
                authorized_model_step_cap=budget,training_scope="natural Stack starts; Pick grasp/lift reward until phase target",
                curriculum=dict(normal=1.,empty_closed=0.,placed_away_from_home=0.),
                phase_target=dict(episodes=256,min_passed=244,height_m=.04,consecutive_controls=10,
                                  validation_scene_seeds=list(range(45101,45109))),
                reward_reference_sha256=sha(reward),reference_use="reward and PPO recipe; no policy weights",
                authorization=dict(authorized=True,user_instruction="参考一下pick 先把抓取成功率学到95%",
                                   reason="Use unspent controls of the existing 30M Stack budget for grasp-only"),
                experiment_design="Stack scene and camera, original Pick grip and lift rewards, absolute gripper; no placement or HOME reward in this phase")
    spec["batch"].update(rollout=320,rounds=rounds,planned_model_steps=rounds*BATCH,minibatch_size=BATCH//16,
                         num_minibatches=16,max_optimizer_updates=rounds*16*8)
    files["EXPERIMENT.json"]=json.dumps(spec,ensure_ascii=False,indent=2).encode()
    assert {name for name in files if name.endswith(".pt")} == {
        "inputs/placed_bank.pt","inputs/train_bank.pt","inputs/heldout_empty.pt"}
    for n,v in files.items():
        if n.endswith(".py"):
            compile(v,n,"exec")
    files["SOURCE_MANIFEST.json"]=json.dumps({k:sha(v) for k,v in files.items()},indent=2).encode()
    with tarfile.open(TMP / "stack_pick_grasp95_package.tar","w") as z:
        for name,body in files.items():
            m=tarfile.TarInfo(name)
            m.size=len(body)
            z.addfile(m,io.BytesIO(body))
    (ROOT/"EXPERIMENT.json").write_bytes(files["EXPERIMENT.json"])
    print(json.dumps(dict(rounds=rounds,planned=rounds*BATCH,cap=budget,reward_sha256=sha(reward))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("budget",type=int)
    main(parser.parse_args().budget)

