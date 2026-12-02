"""Bounded visual PPO transfer for the full-table raised-home pouring task (7001)."""
import ast
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HISTORY = Path("/home/lpy/claude_exp/pour_round22_near_20261027")
PARENT = HISTORY.parent / "pour_round19_dist_20261026/train/P3_dist"
OUTPUT = Path(os.environ["POUR_OUTPUT"])
SEED = 261202
EVAL_SEED = 261211
LANES, EVAL_LANES, STEPS, ROUNDS = 32, 16, 75, 96
sys.path.insert(1, str(HISTORY))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(name, record):
    p = OUTPUT / name
    temp = p.with_suffix(".temp")
    temp.write_text(json.dumps(record, indent=2, default=str))
    temp.replace(p)

def append(name, record):
    with (OUTPUT / name).open("a") as f:
        print(json.dumps(record, default=str), file=f)
    print(name, record, flush=True)

def prepare():
    import torch
    import RM75_pour_water_desk as task
    import abs_gripper
    import background_cache
    import cup_penalty24
    import reset_material18
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ["STACK_GRIPPER"] = "abs"
    abs_gripper.install()
    reset_material18.install(task)
    cup_penalty24.install(task, c_touch=1., c_push=.1)
    # The approved scene uses the robot's original physical grip pads (mu=2).
    background_cache.R = ROOT
    background_cache.install()
    config = json.loads((PARENT / "run_manifest.json").read_text())["args"]
    kw = ast.literal_eval(config["env_kwargs"])
    kw.pop("layout", None)
    kw["reward_mode"] = "normalized_dense"
    ck = PARENT / "best_ckpt.pt"
    assert sha(ck) == "12c8d54e498c9f7ed5acf05e0f6b06c87d898226e84202ff64ba92e95b41e991"
    return task, kw, ck

def check_reset(u, info):
    import torch
    import full_table_layout as table
    import RM75_pour_water_desk as task
    device = u.device
    expected = torch.tensor(task.HOME_RAISED_QPOS, device=device).expand_as(u.agent.robot.qpos[:, :7])
    assert torch.allclose(u.agent.robot.qpos[:, :7], expected, atol=1e-4, rtol=0)
    bottle, cup = u.bottle.pose, u.holder.pose
    center = bottle.p.new_tensor(task.DESK_CENTER)
    yaw = center.new_tensor(task.DESK_YAW)
    eb, ec, gap = table.placement_clearances(table.rotate(bottle.p[:,:2]-center, -yaw),
        table.rotate(cup.p[:,:2]-center, -yaw), 2*torch.atan2(bottle.q[:,3], bottle.q[:,0])-yaw)
    assert min(eb.min(), ec.min()) >= table.EDGE_MARGIN-1e-5 and gap.min() >= table.MIN_GAP-1e-5
    assert not info["is_grasped"].any()
    g = u.agent.controller.controllers["gripper"].config
    assert not g.use_delta and not g.use_target and g.lower == 0 and g.upper == .91
    return {"min_object_gap_m": float(gap.min()), "hand_distance_m":[float(info["grasp_center_dist"].min()),float(info["grasp_center_dist"].max())]}

def smoke(task, kw):
    import gymnasium as gym
    import torch
    raw = gym.make(task.HOME_ID, num_envs=LANES, obs_mode="rgb+segmentation",
        control_mode="pd_joint_target_delta_pos", sim_backend="physx_cuda", reconfiguration_freq=0, **kw)
    u = raw.unwrapped
    previous = None
    records = []
    for k in range(8):
        _, info = raw.reset(seed=SEED+1000+k, options={"reconfigure":True})
        report = task.manifest(raw)
        assert all(report["checks"].values()), report["checks"]
        assert report["background_images"] == 40670
        materials = {x["name"]:(x["roughness"],x["specular"]) for x in u._material18_readback}
        if previous is not None:
            assert materials.keys()==previous.keys() and all(v!=previous[key] for key,v in materials.items())
        previous = materials
        check = check_reset(u,info)
        action = torch.zeros((LANES,8),device=u.device)
        action[:,-1] = -1
        for _ in range(3):
            _,reward,te,tr,info = raw.step(action)
            assert torch.isfinite(reward).all() and not (te|tr).any()
        assert not info["cup_touch24"].any() and not info["cup_push24"].any()
        saved = u.agent.robot.qpos[1:].clone()
        bpos = u.bottle.pose.p[1:].clone()
        raw.reset(options={"env_idx":torch.tensor([0],device=u.device)})
        assert torch.equal(saved,u.agent.robot.qpos[1:]) and torch.equal(bpos,u.bottle.pose.p[1:])
        import subprocess
        app_rows = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True)
        used = sum(int(l.split(",")[1]) for l in app_rows.splitlines() if l.split(",")[0].strip()==str(os.getpid()))
        records.append(dict(k=k, materials=len(materials), dr=report["checks"],process_vram_mib=used, **check))
        write_json("preflight.json", records)
        print("RESET_OK",records[-1],flush=True)
    mem=[r["process_vram_mib"] for r in records[-4:]]
    assert max(mem)-min(mem)<=256 and abs(mem[-1]-mem[0])<200,mem
    print("NATIVE_PREFLIGHT_PASS", flush=True)
    torch.cuda.synchronize()
    sys.stdout.flush()
    os._exit(0)

def evaluate(agent, env, task, step):
    import torch
    # Explicit control of the global Torch stream keeps the paired layouts reproducible.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.no_grad():
        torch.manual_seed(EVAL_SEED)
        obs, info = env.reset(seed=EVAL_SEED,options={"reconfigure":True})
        u=env.unwrapped
        reset=check_reset(u, info)
        initial=torch.cat((info["bottle_pose"],info["holder_pose"]),-1).cpu().numpy().tobytes()
        live=torch.ones(EVAL_LANES,device=u.device,dtype=torch.bool)
        flags={k:torch.zeros_like(live) for k in ("grasp","lift","over_rim","tilt","in_holder","settled","touch","success")}
        best = info["grasp_center_dist"].clone()
        end = best.clone()
        bilateral = torch.zeros_like(live)
        peak=torch.zeros_like(live,dtype=torch.int64)
        for _ in range(300):
            action=agent.get_action(obs,private_state=task.private_info(task.HOME_ID,info),deterministic=True)
            obs,_,te,tr,info=env.step(action)
            terminal=info.get("final_info")
            done=te|tr
            def value(key):
                v=info[key]
                if terminal is None:
                    return v
                mask=info["_final_info"].reshape((-1,)+(1,)*(v.ndim-1))
                return torch.where(mask,terminal[key],v)
            from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix
            bottle,holder=value("bottle_pose"),value("holder_pose")
            rot=quaternion_to_matrix(holder[:,3:])
            mouth=bottle[:,:3]+.145*quaternion_to_matrix(bottle[:,3:])[:,:,2]
            relative=torch.bmm((mouth-holder[:,:3]).unsqueeze(1),rot).squeeze(1)
            held=value("stable_grasp")
            tests=dict(grasp=held,lift=held&(value("bottle_clearance")>=.05),
                over_rim=held&(relative[:,:2].norm(dim=-1)<u.holder_capture_radius)&(relative[:,2]>u.holder_height),
                tilt=held&(value("bottle_tilt")<=-.5),in_holder=value("balls_in_holder")>=1,
                settled=value("balls_settled")>=1,touch=value("cup_touch24")>0,success=value("success"))
            for k,v in tests.items():
                flags[k] |= live & v
            peak=torch.maximum(peak,torch.where(live,value("balls_settled").long(),0))
            d = value("grasp_center_dist")
            best = torch.where(live, torch.minimum(best,d), best)
            end = torch.where(live,d,end)
            bilateral |= live & (value("normal_force_left")>.2) & (value("normal_force_right")>.2)
            live &= ~done
            if not live.any(): break
        assert not live.any()
        row=dict(policy_steps=step,episodes=EVAL_LANES,seed=EVAL_SEED,layout_sha=hashlib.sha256(initial).hexdigest(),
            **reset,**{k:int(v.sum()) for k,v in flags.items()},clean_success=int((flags["success"]&~flags["touch"]).sum()),
            peak_settled=peak.tolist(), within50=int((best<=.05).sum()), bilateral=int(bilateral.sum()), closest_m=best.tolist(), end_m=end.tolist())
        append("evaluation.jsonl",row)

def train(task, kw, ck):
    import torch
    import ppo_parent19 as ppo
    source=Path(ppo.__file__)
    assert sha(source)=="0c278ad5b447fdd36d0157051d52d3324e53a5693391c4c2a9100603347266d3"
    code=source.read_text()
    def replace(old,new):
        nonlocal code
        assert code.count(old)==1,old
        code=code.replace(old,new)
    saved=torch.load(ck,map_location="cpu",weights_only=True)
    assert saved["iteration"]==72 and saved["policy_steps"]==172800
    assert all(torch.isfinite(t).all() for t in saved["model"].values())
    assert all(torch.isfinite(t).all() for state in saved["optimizer"]["state"].values() for t in state.values() if torch.is_tensor(t))
    opt_steps=max(int(st["step"]) for st in saved["optimizer"]["state"].values())
    assert opt_steps==3456
    replace("agent.load_state_dict(torch.load(args.checkpoint))",
            'agent.load_state_dict(_resume["model"],strict=True)\n        optimizer.load_state_dict(_resume["optimizer"])\n        for group in optimizer.param_groups: group["lr"] = args.learning_rate\n        assert all(group["lr"]==2.5e-5 for group in optimizer.param_groups)')
    replace("    global_step = 0","    global_step = 172800")
    replace("for iteration in range(1, args.num_iterations + 1):","for iteration in range(73, args.num_iterations + 1):")
    write_json("resume.json",dict(checkpoint=str(ck),sha=sha(ck),start_step=172800,first_iteration=73,adam=opt_steps,
                                 new_rollout_seed=SEED,remaining_steps=57600,learning_rate=2.5e-5,restored=["model","optimizer"]))
    # Replace default aggregate evaluation with terminal-aware paired episodes at matched seeds.
    replace("if iteration % args.eval_freq == 1:", "if iteration == 73: run_eval(agent,eval_envs,global_step)\n        if False:")
    replace('infos["final_private_state"] = next_private_state[done_mask]',
            'infos["final_private_state"] = get_infos(args.env_id, infos["final_info"])[done_mask]')
    replace('        for step in range(0, args.num_steps):\n',
            '        if iteration > 73 and (iteration-1) % 12 == 0:\n            next_obs, infos = envs.reset(options={"reconfigure":True})\n            next_done.zero_()\n        for step in range(0, args.num_steps):\n')
    replace('        print("SPS:",', '        on_update(iteration,global_step,agent,optimizer,float(approx_kl),eval_envs)\n        print("SPS:",')
    ns=ppo.__dict__
    count=opt_steps
    replace("    envs.close()\n    if logger is not None: logger.close()", 
            '    if logger is not None: logger.close()\n    torch.cuda.synchronize()\n    print("PILOT_FINISHED",flush=True)\n    os._exit(0)')
    def on_update(it,steps,agent,opt,kl,evalenv):
        nonlocal count
        adam=max(int(s["step"]) for s in opt.state.values() if "step" in s)
        assert adam>count and math.isfinite(kl)
        count=adam
        append("updates.jsonl",dict(iteration=it,policy_steps=steps,adam_steps=adam,approx_kl=kl))
        if it==1 or it%12==0:
            temp=OUTPUT/"latest.tmp"
            torch.save(dict(model=agent.state_dict(),optimizer=opt.state_dict(),policy_steps=steps,iteration=it),temp)
            temp.replace(OUTPUT/"latest.pt")
        if it%24==0:
            agent.eval()
            evaluate(agent,evalenv,task,steps)
    exec(compile(code,str(source), "exec"), ns)
    ns.update(_resume=saved,get_infos=task.private_info,run_eval=lambda a,e,s:evaluate(a,e,task,s),on_update=on_update)
    args=ppo.PPOArgs()
    for k,v in dict(exp_name="pour_home",seed=SEED,env_id=task.HOME_ID,env_kwargs=kw,
        control_mode="pd_joint_target_delta_pos",net_type="4",use_attn=1,choice=10,tcl_choice=1,z_detach=0,
        critic_use_pi=1,tcl_weight=0.,num_envs=LANES,num_eval_envs=EVAL_LANES,num_steps=STEPS,
        num_eval_steps=300,total_timesteps=ROUNDS*LANES*STEPS,num_minibatches=12,update_epochs=4,
        gamma=.99,gae_lambda=.95,ent_coef=.005,target_kl=.05,learning_rate=2.5e-5,anneal_lr=False,
        reconfiguration_freq=0,eval_reconfiguration_freq=0,partial_reset=True,eval_partial_reset=True,
        track=False,capture_video=False,save_model=True,checkpoint=str(ck)).items():
        setattr(args,k,v)
    write_json("run_manifest.json",dict(args=vars(args),pid=os.getpid(),parent_sha=sha(ck),
       ppo_sha=sha(source),launcher_sha=sha(Path(__file__)),task_sha=sha(Path(task.__file__)),layout_sha=sha(ROOT/"full_table_layout.py"),
       training_start="home, full table, all episodes",eval_seed=EVAL_SEED,control_budget=LANES*STEPS*(ROUNDS-72),total_budget_including_parent=LANES*STEPS*ROUNDS))
    os.chdir(OUTPUT)
    ns["train"](args)
    print("PILOT_FINISHED",flush=True)

if __name__=="__main__":
    t,kw,ck=prepare()
    if sys.argv[1]=="preflight": smoke(t,kw)
    else: train(t,kw,ck)
