"""Compare predicted versus simulation boxes on identical seeded closed-loop evaluations."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def diagnostic(cp, out):
    import gymnasium as gym
    import numpy as np
    import torch
    import train_home_policy as hp
    task, kwargs, _ = hp.prepare()
    import ppo_parent19 as p
    raw = gym.make(task.HOME_ID, num_envs=16, obs_mode="rgb+segmentation",
                   control_mode="pd_joint_target_delta_pos", sim_backend="physx_cuda",
                   reconfiguration_freq=0, **kwargs)
    flat = p.Flatten_Multi_RGBDObservationWrapper(raw, rgb=True, depth=False, state=True)
    u = raw.unwrapped
    prior = ROOT/"out/signed_approach_96/paired_approach_v2/results.json"
    refs = {row["seed"]:row["episodes"]["96_per_frame"] for row in json.loads(prior.read_text())["seeds"]}
    observation = flat.observation
    camera_boxes = {}
    def capture(data):
        camera_boxes.update({k:v.clone() for k,v in data["sensor_data"]["base_camera"]["roi_bboxes"].items()})
        return observation(data)
    flat.observation = capture
    original = u._green_sceen_rgb
    agent = None
    results = {"checkpoint":hp.sha(cp),"scenes":{}}

    def digest(x):
        return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

    for seed, ref in refs.items():
        rows = {}
        for mode in ("predicted","exact"):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            tick = [0]
            def overlay(*args, **kwargs):
                key = seed+400000+1009*tick[0]
                py_state, np_state = random.getstate(), np.random.get_state()
                try:
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        torch.manual_seed(key)
                        random.seed(key)
                        np.random.seed(key)
                        return original(*args, **kwargs)
                finally:
                    random.setstate(py_state)
                    np.random.set_state(np_state)
            u._green_sceen_rgb = overlay
            obs, info = flat.reset(seed=seed,options={"reconfigure":True})
            sha = digest(obs["rgb_0"])
            layout_sha = digest(torch.cat([info["bottle_pose"],info["holder_pose"]],1))
            assert sha==ref["rgb_start"] and layout_sha==ref["layout_sha"], (sha,layout_sha,ref["rgb_start"],ref["layout_sha"])
            if agent is None:
                keys = p._resolve_roi_keys(info,"4")
                agent = p.Agent("softmax",2.,flat,sample_obs=obs,net_type="4",choice=10,tcl_choice=1,
                                device=u.device,z_detach=0,private_dim=task.private_info(task.HOME_ID,info).shape[-1],
                                search_entropy=0,act_type=0,critic_use_pi=1,roi_keys=keys).to(u.device)
                ck = torch.load(cp,map_location="cpu",weights_only=True)
                assert ck["iteration"]==96
                agent.load_state_dict(ck["model"],strict=True)
                agent.eval()
                encoder = agent.feature_net.extractors["rgb_0"]
            def true_boxes(_module,_args,predicted):
                return torch.stack([camera_boxes[k] for k in keys],1).round().to(predicted.dtype)
            handle = encoder.roi_predictor.register_forward_hook(true_boxes) if mode=="exact" else None
            def record(obs):
                with torch.no_grad():
                    a = agent.get_action(obs, private_state=None, deterministic=True)
                boxes = torch.stack([camera_boxes[k] for k in keys],1)
                if mode=="exact":
                    assert torch.equal(encoder.last_pred_bboxes, boxes.round().long())
                attn = encoder.last_attn.flatten(1).float()
                norm_attn = attn / attn.sum(1,keepdim=True).clamp_min(1e-10)
                return a, norm_attn.clone(), encoder.last_roi_mask[:,0].bool().clone()
            a, attn0, union0 = record(obs)
            tick[0]=314
            obs2=flat.observation(u.get_obs())
            a2, attn1, union1 = record(obs2)
            tv=.5*(attn1-attn0).abs().sum(1)
            overlap=(union0 & union1).sum((1,2))/(union0 | union1).sum((1,2)).clamp_min(1)
            probe = dict(attn_total_variation=tv.tolist(),union_repeat_iou=overlap.tolist(),
                         action_mean_abs=(a[:,:7]-a2[:,:7]).abs().mean(1).tolist())
            tick[0]=0
            obs=flat.observation(u.get_obs())
            assert digest(obs["rgb_0"])==sha
            best = info["grasp_center_dist"].clone()
            live = torch.ones_like(best,dtype=torch.bool)
            bilateral=torch.zeros_like(live)
            grasp=torch.zeros_like(live)
            for t in range(1,301):
                with torch.no_grad():
                    act=agent.get_action(obs,private_state=None,deterministic=True)
                if mode=="exact":
                    assert torch.equal(encoder.last_pred_bboxes,torch.stack([camera_boxes[k] for k in keys],1).round().long())
                tick[0]=t
                obs,_,te,tr,info=flat.step(act)
                best=torch.where(live,torch.minimum(best,info["grasp_center_dist"]),best)
                bilateral|=live & (info["normal_force_left"]>.2) & (info["normal_force_right"]>.2)
                grasp|=live & info["is_grasped"]
                live &= ~(te|tr)
                if not live.any():
                    break
            if handle:
                handle.remove()
            rows[mode]=dict(rgb_start=sha,layout_sha=layout_sha,initial_probe=probe,best_m=best.tolist(),
                            bilateral=bilateral.tolist(),grasp=grasp.tolist())
            print("BOX_TEST",seed,mode,int((best<=.05).sum()),int(grasp.sum()),flush=True)
        results["scenes"][str(seed)] = rows
        tmp=out/"box_test.tmp"
        tmp.write_text(json.dumps(results,allow_nan=False,indent=2))
        tmp.replace(out/"box_test.json")
    print("BOX_TEST_FINISHED",flush=True)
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
    out=cp.parent/"oracle_box_evaluation"
    out.mkdir(exist_ok=True)
    lease=LEASES/("gpu%d_pour_oracle_box_evaluation_20261202"%record["gpu_index"])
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
    if sys.argv[1]=="worker": diagnostic(cp,cp.parent/"oracle_box_evaluation")
    else: launch(cp)
