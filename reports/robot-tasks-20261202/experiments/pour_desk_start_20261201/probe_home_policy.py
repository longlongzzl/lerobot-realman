"""Replay a frozen pilot checkpoint to measure why a grasp was missed."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent

def diagnostic(cp, out):
    import gymnasium as gym
    import numpy as np
    import torch
    import train_home_policy as hp
    task, kwargs, _ = hp.prepare()
    import ppo_parent19 as p
    cp_data=torch.load(cp,map_location="cpu",weights_only=True)
    assert cp_data["policy_steps"]==57600
    raw=gym.make(task.HOME_ID,num_envs=hp.EVAL_LANES,obs_mode="rgb+segmentation",control_mode="pd_joint_target_delta_pos",
                 sim_backend="physx_cuda",reconfiguration_freq=0,**kwargs)
    flat=p.Flatten_Multi_RGBDObservationWrapper(raw,rgb=True,depth=False,state=True)
    torch.manual_seed(hp.EVAL_SEED)
    obs,info=flat.reset(seed=hp.EVAL_SEED,options={"reconfigure":True})
    u=raw.unwrapped
    initial=torch.cat((info["bottle_pose"],info["holder_pose"]),-1).cpu().numpy().tobytes()
    digest=hashlib.sha256(initial).hexdigest()
    expected=json.loads((cp.parent/"evaluation.jsonl").read_text().splitlines()[1])
    assert digest==expected["layout_sha"],digest
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        agent=p.Agent("softmax",2.,flat,sample_obs=obs,net_type="4",choice=10,tcl_choice=1,device=u.device,
            z_detach=0,private_dim=task.private_info(task.HOME_ID,info).shape[-1],search_entropy=0,act_type=0,
            critic_use_pi=1,roi_keys=p._resolve_roi_keys(info,"4")).to(u.device)
    agent.load_state_dict(cp_data["model"],strict=True)
    agent.eval()
    n=hp.EVAL_LANES
    best=info["grasp_center_dist"].clone()
    start=best.clone()
    gap_nearest=info["grasp_gap"].clone()
    step_nearest=torch.zeros(n,dtype=torch.long,device=u.device)
    min_gap=gap_nearest.clone()
    first_close=torch.full_like(best,float("inf"))
    live=torch.ones(n,dtype=torch.bool,device=u.device)
    flags={k:torch.zeros_like(live) for k in ("left","right","both","grasp","stable","fell","first_close")}
    for step in range(1,301):
        with torch.no_grad():
            act=agent.get_action(obs,private_state=task.private_info(task.HOME_ID,info),deterministic=True)
        obs,_,te,tr,info=flat.step(act)
        dist=info["grasp_center_dist"]
        gap=info["grasp_gap"]
        improved=live&(dist<best)
        gap_nearest=torch.where(improved,gap,gap_nearest)
        step_nearest=torch.where(improved,step,step_nearest)
        best=torch.where(improved,dist,best)
        min_gap=torch.where(live,torch.minimum(gap,min_gap),min_gap)
        # 55 mm is the widest dimension of the upright bottle's bounding rectangle.
        close=live & (gap < .055)
        first_close=torch.where(close & ~flags["first_close"], dist, first_close)
        left=info["normal_force_left"]>.2
        right=info["normal_force_right"]>.2
        for key,v in dict(left=left,right=right,both=left&right,grasp=info["is_grasped"],stable=info["stable_grasp"],
                          fell=info["bottle_down"],first_close=close).items():
            flags[key] |= live & v
        live &= ~(te|tr)
        if not live.any():break
    assert not live.any()
    rows=[]
    for i in range(n):
        rows.append(dict(lane=i,start_m=float(start[i]),closest_m=float(best[i]),step_closest=int(step_nearest[i]),
            gap_at_closest_m=float(gap_nearest[i]),smallest_gap_m=float(min_gap[i]),
            dist_when_gap_first_below_55mm=float(first_close[i]) if flags["first_close"][i] else None,
            **{k:bool(v[i]) for k,v in flags.items()}))
    summary=dict(episodes=n,layout_sha=digest,checkpoint_sha=hp.sha(cp),steps=cp_data["policy_steps"],
        start_median_m=float(np.median(start.cpu().numpy())),closest_median_m=float(np.median(best.cpu().numpy())),
        within_30mm=int((best<=.030).sum()),within_50mm=int((best<=.050).sum()),
        closed_outside_50mm=int((flags["first_close"]&(first_close>.05)).sum()),closed_below_55mm=int(flags["first_close"].sum()),
        simultaneous_contact=int(flags["both"].sum()),stable_grasp=int(flags["stable"].sum()),fell=int(flags["fell"].sum()))
    (out/"approach_diagnosis.json").write_text(json.dumps(dict(summary=summary,cases=rows),indent=2))
    print("APPROACH_DIAGNOSIS",summary,flush=True)
    torch.cuda.synchronize()
    os._exit(0)

def launch(cp):
    from run_home_pilot import smi, LEASES, write
    import run_home_pilot as guard
    # Run on a separate GPU from the ongoing training, with its own smaller budget.
    guard.BUDGET=6500
    main=json.loads((ROOT/"current.json").read_text())
    original=guard.smi
    def other_gpus(fields,table="gpu"):
        data=original(fields,table)
        if table=="gpu" and fields.startswith("index,uuid"):
            return [r for r in data if int(r[0])!=main["gpu_index"]]
        return data
    guard.smi=other_gpus
    record=guard.reserve()
    out=cp.parent/"approach_probe"
    out.mkdir(exist_ok=True)
    lease=LEASES/("gpu%d_pour_home_approach_probe_20261201"%record["gpu_index"])
    lease.mkdir(exist_ok=True)
    record.update(status="running",pid=os.getpid(),task="full-table approach diagnostic",workdir=str(out))
    write(lease/"owner.json",record)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=record["gpu_uuid"],POUR_OUTPUT=str(out),TMPDIR=str(ROOT/"tmp"),
        PYTHONDONTWRITEBYTECODE="1",NO_ALBUMENTATIONS_UPDATE="1",OMP_NUM_THREADS="2",NVIDIA_TF32_OVERRIDE="0")
    try:
        with (out/"worker.log").open("x") as f:
            proc=subprocess.Popen([sys.executable,"-Bu",__file__,"worker",str(cp)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            record["worker_pid"]=proc.pid
            write(lease/"owner.json",record)
            while proc.poll() is None:
                used=sum(int(m) for pid,m in smi("pid,used_memory","compute-apps") if pid==str(proc.pid) and m.isdigit())
                if used>6500:
                    proc.terminate();proc.wait();raise RuntimeError("diagnostic memory exceeded")
                time.sleep(3)
            if proc.returncode!=0:raise RuntimeError(proc.returncode)
    finally:
        write(lease/"owner.json",dict(record,status="idle",worker_pid=None))

if __name__=="__main__":
    cp=Path(sys.argv[2]).resolve()
    if sys.argv[1]=="worker": diagnostic(cp,cp.parent/"approach_probe")
    else: launch(cp)
