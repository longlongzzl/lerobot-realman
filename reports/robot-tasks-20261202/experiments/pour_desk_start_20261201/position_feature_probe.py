"""Probe a frozen actor at Home, holding out complete scene seeds."""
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
    import torch.nn.functional as F
    from mani_skill.utils.structs.pose import Pose
    import train_home_policy as hp
    task, kwargs, _ = hp.prepare()
    import ppo_parent19 as p
    import full_table_layout as table

    raw = gym.make(task.HOME_ID, num_envs=16, obs_mode="rgb+segmentation",
                   control_mode="pd_joint_target_delta_pos", sim_backend="physx_cuda",
                   reconfiguration_freq=0, **kwargs)
    flat = p.Flatten_Multi_RGBDObservationWrapper(raw, rgb=True, depth=False, state=True)
    u = raw.unwrapped
    agent = None
    features, targets = {}, []
    matched = []
    batch_count, train_count = 48, 32

    def evidence(seed, key):
        # The same random stream is used on both sides of the bottle-only comparison.
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(seed)
                np.random.seed(seed)
                random.seed(seed)
                data = u.get_obs()
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        boxes = data["sensor_data"]["base_camera"]["roi_bboxes"]
        def cxy(box):
            return (box[:,:2]+box[:,2:]).float()/2
        true_image_delta = cxy(boxes["object"])-cxy(boxes["gripper"])
        obs = flat.observation(data)
        cache.clear()
        with torch.no_grad():
            agent.get_action(obs, private_state=None, deterministic=True)
            predicted = enc.last_pred_bboxes.float()
            kept = F.avg_pool2d(enc.last_roi_mask, 8).flatten(1)
            delta = ((predicted[:,key["object"],:2]+predicted[:,key["object"],2:])-
                     (predicted[:,key["gripper"],:2]+predicted[:,key["gripper"],2:]))/2
            views = {"named_pred_centers":delta, "union_grid_16":kept,
                     "pooled_64":cache["pooled"], "actor_input":cache["actor_input"]}
            hand=(u.agent.finger1_pad.pose.p+u.agent.finger2_pad.pose.p)/2
            target = torch.stack((u.bottle.pose.p[:,1]-hand[:,1],true_image_delta[:,1]),1)
            return {k:v.detach().cpu().numpy().copy() for k,v in views.items()},target.cpu().numpy().copy()

    for b in range(batch_count):
        seed=740001+39*b
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        obs,info=flat.reset(seed=seed,options={"reconfigure":True})
        if agent is None:
            keys=p._resolve_roi_keys(info,"4")
            key={name:i for i,name in enumerate(keys)}
            agent=p.Agent("softmax",2.,flat,sample_obs=obs,net_type="4",choice=10,tcl_choice=1,
                          device=u.device,z_detach=0,private_dim=task.private_info(task.HOME_ID,info).shape[-1],
                          search_entropy=0,act_type=0,critic_use_pi=1,roi_keys=keys).to(u.device)
            payload=torch.load(cp,map_location="cpu",weights_only=True)
            agent.load_state_dict(payload["model"],strict=True)
            agent.eval()
            enc=agent.feature_net.extractors["rgb_0"]
            cache={}
            def save_input(name):
                def hook(_module,args):
                    cache[name]=args[0].detach()
                return hook
            agent.actor_mean.register_forward_pre_hook(save_input("actor_input"))
            enc.attn_encoder.proj.register_forward_pre_hook(save_input("pooled"))
        a,y=evidence(seed+90000,key)
        for k,v in a.items():
            features.setdefault(k,[]).append(v)
        targets.append(y)
        if b>=train_count:
            # Move just the bottle and its contents to the farthest valid candidate.
            bp,bq=u.bottle.pose.p.clone(),u.bottle.pose.q.clone()
            cup=u.holder.pose.p.clone()
            origin=bp.new_tensor(task.DESK_CENTER)
            yaw=bp.new_tensor(task.DESK_YAW)
            old=table.rotate(bp[:,:2]-origin,-yaw)
            c=table.rotate(cup[:,:2]-origin,-yaw)
            angle=2*torch.atan2(bq[:,3],bq[:,0])-yaw
            options=[]
            scores=[]
            for x in (-.165,-.11,0.,.11,.165):
                for v in (-.075,0.,.075):
                    pt=bp.new_tensor([x,v]).expand_as(old)
                    eb,ec,gap=table.placement_clearances(pt,c,angle)
                    ok=(eb>=table.EDGE_MARGIN)&(ec>=table.EDGE_MARGIN-1e-5)&(gap>=table.MIN_GAP)
                    scores.append(torch.where(ok,(pt-old).norm(dim=1),-1.))
                    options.append(pt)
            score,idx=torch.stack(scores,1).max(1)
            assert (score>.10).all()
            new=torch.stack(options,1)[torch.arange(len(bp),device=u.device),idx]
            delta=torch.zeros_like(bp)
            delta[:,:2]=table.rotate(new,yaw)+origin-bp[:,:2]
            for actor in (u.bottle,*u.balls):
                actor.set_pose(Pose.create_from_pq(actor.pose.p.clone()+delta,actor.pose.q.clone(),device=u.device))
            u.scene._gpu_apply_all()
            u.scene._gpu_fetch_all()
            other,yb=evidence(seed+90000,key)
            matched.append((other,yb))
        if (b+1)%8==0:
            print("SCENE_BATCHES", b+1,flush=True)

    raw_target=np.concatenate(targets).astype(np.float64)
    cut=16*train_count
    train_y,test_y=raw_target[:cut],raw_target[cut:]
    paired_y=np.concatenate([y for _,y in matched]).astype(np.float64)
    names=["physical_lateral_m","image_horizontal_px"]
    def assess(pred,actual):
        result={}
        for j,name in enumerate(names):
            positive=actual[:,j]>0
            classification=pred[:,j]>0
            result[name]=dict(mae=float(np.abs(actual[:,j]-pred[:,j]).mean()),
                balanced_accuracy=float(.5*((classification==positive)[positive].mean()+
                                            (classification==positive)[~positive].mean())),
                positive=int(positive.sum()),n=len(positive))
        return result
    manifest=dict(checkpoint=hp.sha(cp),iteration=payload["iteration"],seed_rule="740001 + 39*batch",
                  training_scenes=cut,held_out=len(test_y),ridge_per_sample=.05,
                  constant=assess(np.broadcast_to(train_y.mean(0),test_y.shape),test_y),stages={})
    for k,rows in features.items():
        all_x=np.concatenate(rows).astype(np.float64)
        a,b=all_x[:cut],all_x[cut:]
        mean=a.mean(0)
        std=a.std(0)
        active=std>1e-5
        x=(a[:,active]-mean[active])/std[active]
        test_x=(b[:,active]-mean[active])/std[active]
        other=np.concatenate([s[k] for s,_ in matched]).astype(np.float64)
        other_x=(other[:,active]-mean[active])/std[active]
        yt=train_y.mean(0)
        w=np.linalg.solve(x.T@x+.05*len(x)*np.eye(x.shape[1]),x.T@(train_y-yt))
        pred=test_x@w+yt
        pred2=other_x@w+yt
        crossed=(test_y[:,0]*paired_y[:,0]<0)&(np.minimum(np.abs(test_y[:,0]),np.abs(paired_y[:,0]))>=.03)
        ysign=np.sign(paired_y[:,0]-test_y[:,0])
        pair_correct=((pred[crossed,0]*test_y[crossed,0]>0)&(pred2[crossed,0]*paired_y[crossed,0]>0))
        manifest["stages"][k]=dict(dim=all_x.shape[1],active=int(active.sum()),original=assess(pred,test_y),
            shifted=assess(pred2,paired_y),pair_order_correct=int(((pred2[:,0]-pred[:,0])*ysign>0).sum()),
            pair_count=len(ysign),straddling_both_correct=int(pair_correct.sum()),straddling_count=int(crossed.sum()))
    (out/"probe.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
    print("PROBE_FINISHED",flush=True)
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
    out=cp.parent/"position_feature_probe"
    out.mkdir(exist_ok=True)
    lease=LEASES/("gpu%d_pour_position_feature_probe_20261202"%record["gpu_index"])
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
    if sys.argv[1]=="worker": diagnostic(cp,cp.parent/"position_feature_probe")
    else: launch(cp)
