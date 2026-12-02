"""Paired bottle relocation at Home. Frozen-policy inference and native PD motion only."""
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def diagnostic(cp, out):
    import gymnasium as gym
    import numpy as np
    import torch
    from mani_skill.utils.structs.pose import Pose
    import train_home_policy as hp
    task, kwargs, _ = hp.prepare()
    import ppo_parent19 as p
    import full_table_layout as layout
    import ik_search11
    n = 16
    raw = gym.make(task.HOME_ID, num_envs=n, obs_mode="rgb+segmentation",
                   control_mode="pd_joint_target_delta_pos", sim_backend="physx_cuda",
                   reconfiguration_freq=0, **kwargs)
    flat = p.Flatten_Multi_RGBDObservationWrapper(raw, rgb=True, depth=False, state=True)
    u = raw.unwrapped
    dev = u.device
    paths = [cp, ROOT / "out/signed_resume_72_to_96/latest.pt"]
    results = dict(checkpoints={str(path):hp.sha(path) for path in paths}, seeds=[])
    agents = {}
    sampler = u._sample_object_poses

    def hand():
        return (u.agent.finger1_pad.pose.p + u.agent.finger2_pad.pose.p) * .5

    def relocate(actors, offset):
        for actor, pos, quat in actors:
            actor.set_pose(Pose.create_from_pq(pos + offset, quat, device=dev))
        u.scene._gpu_apply_all()
        u.scene._gpu_fetch_all()


    native_overlay=u._green_sceen_rgb
    def overlay_at(key):
        def render(*args, **kwargs):
            python_state=random.getstate()
            numpy_state=np.random.get_state()
            try:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(key)
                    random.seed(key)
                    np.random.seed(key)
                    return native_overlay(*args, **kwargs)
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
        return render

    def capture(keys):
        data = u.get_obs()
        cam = data["sensor_data"]["base_camera"]
        boxes = torch.stack([cam["roi_bboxes"][k].clone() for k in keys], dim=1)
        seg = cam["segmentation"][...,0]
        mask = seg == u.bottle.per_scene_id.to(seg.device).view(-1,1,1)
        obs = {k:v.clone() for k,v in flat.observation(data).items()}
        return obs, boxes, mask

    def infer(agent, frame, priv, override=False):
        obs, gt, bottle = frame
        enc = agent.feature_net.extractors["rgb_0"]
        head = enc.roi_predictor
        def exact(_module, _args, output):
            return gt.round().to(dtype=output.dtype)
        hook = head.register_forward_hook(exact) if override else None
        try:
            cmd = agent.get_action(obs, private_state=priv, deterministic=True)
            box = enc.last_pred_bboxes.clone()
            keep = enc.last_roi_mask[:,0].bool()
            pixels = bottle.sum((1,2))
            fraction = (keep & bottle).sum((1,2)) / pixels.clamp_min(1)
            return cmd.clone(), box, fraction
        finally:
            if hook:
                hook.remove()

    def xyz_servo(kin, target, direction):
        q = u.agent.robot.qpos[:,:7].float()
        center = hand()
        tf, j = kin.forward(q, True)
        local = tf[:,:3,:3].transpose(1,2) @ (center-tf[:,:3,3]).unsqueeze(-1)
        jac = j[:,:3,:]/10 + torch.einsum("nijk,nj->nik",j[:,3:,:].reshape(-1,3,3,7),local.squeeze(-1))
        error = direction*(target-center)
        error = error * (.012/error.norm(dim=-1,keepdim=True).clamp_min(.012))
        dq = jac.transpose(1,2) @ torch.linalg.solve(jac@jac.transpose(1,2)+.001*torch.eye(3,device=dev),error.unsqueeze(-1))
        act = torch.zeros((n,8),device=dev)
        act[:,:7]=((q+dq.squeeze(-1)-u.agent.controller.controllers["arm"]._target_qpos)/.05).clamp(-1,1)
        act[:,-1]=-1
        return act

    def cpu(t):
        return t.detach().cpu().tolist()

    def center(box):
        return (box[:,:2]+box[:,2:])*.5

    def iou(x,y):
        inter=(torch.minimum(x[:,2:],y[:,2:])-torch.maximum(x[:,:2],y[:,:2])).clamp_min(0).prod(1)
        return inter/((x[:,2:]-x[:,:2]).prod(1)+(y[:,2:]-y[:,:2]).prod(1)-inter).clamp_min(1)

    for seed in (hp.EVAL_SEED, hp.EVAL_SEED+17, hp.EVAL_SEED+31):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        u._sample_object_poses=sampler
        obs, info = flat.reset(seed=seed, options={"reconfigure":True})
        priv=task.private_info(task.HOME_ID,info)
        keys = p._resolve_roi_keys(info,"4")
        ob = keys.index("object")
        if not agents:
            for path in paths:
                agent = p.Agent("softmax",2.,flat,sample_obs=obs,net_type="4",choice=10,tcl_choice=1,
                                device=dev,z_detach=0,private_dim=priv.shape[-1],search_entropy=0,
                                act_type=0,critic_use_pi=1,roi_keys=keys).to(dev)
                payload=torch.load(path,map_location="cpu",weights_only=True)
                agent.load_state_dict(payload["model"],strict=True)
                agent.eval()
                agents[str(payload["iteration"])]=agent
        bp,bq=u.bottle.pose.p.clone(),u.bottle.pose.q.clone()
        hp0,hq=u.holder.pose.p.clone(),u.holder.pose.q.clone()
        off=bp.new_tensor(task.DESK_CENTER)
        yaw=bp.new_tensor(task.DESK_YAW)
        local_a=layout.rotate(bp[:,:2]-off,-yaw)
        local_c=layout.rotate(hp0[:,:2]-off,-yaw)
        angle=2*torch.atan2(bq[:,3],bq[:,0])-yaw
        choices=[]
        scores=[]
        for x in (-.165,-.13,-.08,0.,.08,.13,.165):
            for y in (-.075,-.04,0.,.04,.075):
                v=bp.new_tensor([x,y]).expand_as(local_a)
                eb,ec,gap=layout.placement_clearances(v,local_c,angle)
                good=(eb>=layout.EDGE_MARGIN)&(ec>=layout.EDGE_MARGIN-1e-5)&(gap>=layout.MIN_GAP)
                choices.append(v)
                scores.append(torch.where(good,(v-local_a).norm(dim=-1),-1.))
        scores=torch.stack(scores,dim=1)
        val,idx=scores.max(1)
        assert (val>.10).all(),val
        local_b=torch.stack(choices,1)[torch.arange(n,device=dev),idx]
        bp_b=bp.clone()
        bp_b[:,:2]=layout.rotate(local_b,yaw)+off
        moved=[(a,a.pose.p.clone(),a.pose.q.clone()) for a in [u.bottle,*u.balls]]
        u._green_sceen_rgb=overlay_at(seed+400000)
        a=capture(keys)
        u._green_sceen_rgb=overlay_at(seed+500000)
        a_noise=capture(keys)
        u._green_sceen_rgb=overlay_at(seed+400000)
        relocate(moved,bp_b-bp)
        b=capture(keys)
        u._green_sceen_rgb=overlay_at(seed+500000)
        b_noise=capture(keys)
        u._green_sceen_rgb=overlay_at(seed+400000)
        relocate(moved,torch.zeros_like(bp))
        repeat=capture(keys)
        def pixdiff(f,g):
            return (f[0]["rgb_0"].float()-g[0]["rgb_0"].float()).abs().mean((1,2,3))
        gt_a=a[1][:,ob].float()
        gt_b=b[1][:,ob].float()
        rec=dict(seed=seed,keys=list(keys),bottle_a=cpu(bp),bottle_b=cpu(bp_b),cup=cpu(hp0),
                 hand=cpu(hand()),rgb_dtype=str(a[0]["rgb_0"].dtype),rgb_range=[float(a[0]["rgb_0"].min()),float(a[0]["rgb_0"].max())],
                 state_max_delta=float((a[0]["state"]-b[0]["state"]).abs().max()),
                 rgb_repeat=cpu(pixdiff(a,repeat)),rgb_switch=cpu(pixdiff(a,b)),
                 gt_move_px=cpu((center(gt_a)-center(gt_b)).norm(dim=1)),gt_a=cpu(gt_a),gt_b=cpu(gt_b),
                 pixels_a=cpu(a[2].sum((1,2))),pixels_b=cpu(b[2].sum((1,2))),models={},motion={})
        def maskboxerr(frame):
            mask=frame[2]
            H,W=mask.shape[-2:]
            yy,xx=torch.meshgrid(torch.arange(H,device=dev),torch.arange(W,device=dev),indexing="ij")
            y0=torch.where(mask,yy,H).amin((1,2))-3; x0=torch.where(mask,xx,W).amin((1,2))-3
            y1=torch.where(mask,yy,-1).amax((1,2))+3; x1=torch.where(mask,xx,-1).amax((1,2))+3
            tight=torch.stack([y0.clamp(0,H),x0.clamp(0,W),y1.clamp(0,H),x1.clamp(0,W)],1)
            return cpu((tight-frame[1][:,ob]).abs().amax(1))
        rec["lane_box_err_a"]=maskboxerr(a)
        rec["lane_box_err_b"]=maskboxerr(b)
        rec["rgb_nuisance_a"]=cpu(pixdiff(a,a_noise))
        rec["rgb_nuisance_b"]=cpu(pixdiff(b,b_noise))
        assert max(rec["rgb_repeat"])<.05,rec["rgb_repeat"]
        predictions={}
        with torch.no_grad():
            for key,agent in agents.items():
                aa,px,keep_a=infer(agent,a,priv)
                ab,py,keep_b=infer(agent,b,priv)
                ar,_,_=infer(agent,repeat,priv)
                an,pn,_=infer(agent,a_noise,priv)
                bn,qn,_=infer(agent,b_noise,priv)
                ga,_,_=infer(agent,a,priv,True)
                gb,_,_=infer(agent,b,priv,True)
                px,py=px[:,ob].float(),py[:,ob].float()
                rec["models"][key]=dict(actions_a=cpu(aa),actions_b=cpu(ab),repeat_max=float((ar-aa).abs().max()),
                    pred_a=cpu(px),pred_b=cpu(py),actions_noise_a=cpu(an),actions_noise_b=cpu(bn),pred_noise_a=cpu(pn[:,ob]),pred_noise_b=cpu(qn[:,ob]),pred_move_px=cpu((center(px)-center(py)).norm(dim=1)),
                    iou_a=cpu(iou(px,gt_a)),iou_b=cpu(iou(py,gt_b)),keep_a=cpu(keep_a),keep_b=cpu(keep_b),
                    gt_actions_a=cpu(ga),gt_actions_b=cpu(gb))
                predictions[key]=(aa,ab)
        u._green_sceen_rgb=native_overlay
        for which, position in (("a",bp),("b",bp_b)):
            def fixed(n_local):
                assert n_local==n
                return position.clone(),bq.clone(),hp0.clone(),hq.clone()
            u._sample_object_poses=fixed
            modes=[(key+"_"+src,acts[j]) for key,acts in predictions.items() for j,src in enumerate(("a","b"))]
            if which=="a":
                modes += [("toward",None),("away",None)]
            for name,cmd in modes:
                torch.manual_seed(seed)
                _,i=flat.reset(seed=seed,options={"reconfigure":False})
                assert (u.bottle.pose.p-position).abs().max()<.0001
                start=hand().clone()
                target=position.clone()
                target[:,2]+=.09
                initial=i["grasp_center_dist"].clone()
                prev=initial.clone()
                total=torch.zeros_like(prev)
                done=torch.zeros_like(prev,dtype=torch.bool)
                touched=torch.zeros_like(done)
                kin=ik_search11.gpu_kin(u,dev) if cmd is None else None
                for t in range(6):
                    action=cmd if cmd is not None else xyz_servo(kin,target,1 if name=="toward" else -1)
                    _,r,te,tr,i=flat.step(action)
                    d=torch.maximum(i["grasp_center_dist"],(hand()-target).norm(dim=-1))
                    eligible=~(i["grasped_once"]|i["fail"]|i["success"])
                    signed=9*(prev-d)*eligible
                    total+=torch.where(done,0.,r+signed)
                    prev=torch.where(eligible,d,prev)
                    done |= te|tr
                    touched |= i["holder_shift"]>.002
                rec["motion"][which+"_"+name]=dict(displ=cpu(hand()-start),
                    progress_m=cpu(initial-i["grasp_center_dist"]),return6=cpu(total),done=cpu(done),cup_shift2mm=cpu(touched))
        rec["episodes"]={}
        for key,agent in agents.items():
            for behavior in ("per_frame","per_episode"):
                u._sample_object_poses=sampler
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                frame_index=[0]
                def compared_overlay(*args,**kwargs):
                    t=frame_index[0] if behavior=="per_frame" else 0
                    return overlay_at(seed+400000+1009*t)(*args,**kwargs)
                u._green_sceen_rgb=compared_overlay
                obs,i=flat.reset(seed=seed,options={"reconfigure":True})
                first=obs["rgb_0"].contiguous().cpu().numpy().tobytes()
                import hashlib
                signature=hashlib.sha256(first).hexdigest()
                layout_sig=hashlib.sha256(torch.cat([i["bottle_pose"],i["holder_pose"]],1).cpu().numpy().tobytes()).hexdigest()
                best=i["grasp_center_dist"].clone()
                initial=best.clone()
                live=torch.ones(n,dtype=torch.bool,device=dev)
                both=torch.zeros_like(live)
                contact=torch.zeros_like(live)
                end_step=torch.zeros(n,dtype=torch.int,device=dev)
                end_dist=initial.clone()
                for t in range(1,301):
                    frame_index[0]=t
                    with torch.no_grad():
                        act=agent.get_action(obs,private_state=task.private_info(task.HOME_ID,i),deterministic=True)
                    obs,_,te,tr,i=flat.step(act)
                    best=torch.where(live,torch.minimum(best,i["grasp_center_dist"]),best)
                    end_dist=torch.where(live,i["grasp_center_dist"],end_dist)
                    both|=live & (i["normal_force_left"]>.2) & (i["normal_force_right"]>.2)
                    contact|=live & i["is_grasped"]
                    end_step[live]=t
                    live &= ~(te|tr)
                    if not live.any():break
                rec["episodes"][key+"_"+behavior]=dict(layout_sha=layout_sig,rgb_start=signature,
                    start_m=cpu(initial),closest_m=cpu(best),last_m=cpu(end_dist),steps=cpu(end_step),
                    bilateral=cpu(both),grasp=cpu(contact))
                print("EPISODES",seed,key,behavior,int((best<=.05).sum()),flush=True)
        u._green_sceen_rgb=native_overlay
        results["seeds"].append(rec)
        tmp=out/"results.tmp"
        tmp.write_text(json.dumps(results,allow_nan=False))
        tmp.replace(out/"results.json")
        print("PAIRED_SEED",seed,"saved",flush=True)
    print("PAIRED_FINISHED",flush=True)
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
    out=cp.parent/"paired_approach_v2"
    out.mkdir(exist_ok=True)
    lease=LEASES/("gpu%d_pour_paired_approach_v2_20261202"%record["gpu_index"])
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
    if sys.argv[1]=="worker": diagnostic(cp,cp.parent/"paired_approach_v2")
    else: launch(cp)
