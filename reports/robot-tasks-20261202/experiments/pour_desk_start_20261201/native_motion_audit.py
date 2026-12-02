"""Compare passive, policy and feedback-only reaching in the same native scenes."""
import json, subprocess, time
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def diagnostic(cp,out):
    import gymnasium as gym
    import torch
    import train_home_policy as hp
    task,kw,_=hp.prepare()
    import ppo_parent19 as p
    data=torch.load(cp,map_location="cpu",weights_only=True)
    assert data["policy_steps"]==115200
    raw=gym.make(task.HOME_ID,num_envs=16,obs_mode="rgb+segmentation",control_mode="pd_joint_target_delta_pos",sim_backend="physx_cuda",reconfiguration_freq=0,**kw)
    flat=p.Flatten_Multi_RGBDObservationWrapper(raw,rgb=True,depth=False,state=True)
    u=raw.unwrapped
    rows={}
    import ik_search11
    import hashlib
    for mode in ("hold","policy","position_servo"):
        torch.manual_seed(hp.EVAL_SEED)
        obs,i=flat.reset(seed=hp.EVAL_SEED,options={"reconfigure":True})
        sig=hashlib.sha256(torch.cat((i["bottle_pose"],i["holder_pose"]),-1).cpu().numpy().tobytes()).hexdigest()
        expected=json.loads((cp.parent/"evaluation.jsonl").read_text().splitlines()[-1])
        assert sig==expected["layout_sha"]
        if mode=="policy":
            agent=p.Agent("softmax",2.,flat,sample_obs=obs,net_type="4",choice=10,tcl_choice=1,device=u.device,z_detach=0,private_dim=task.private_info(task.HOME_ID,i).shape[-1],search_entropy=0,act_type=0,critic_use_pi=1,roi_keys=p._resolve_roi_keys(i,"4")).to(u.device)
            agent.load_state_dict(data["model"]);agent.eval()
        initial=i["bottle_pose"][:,:3].clone()
        cup=i["holder_pose"][:,:3].clone()
        q0=u.agent.robot.qpos[:,:7].clone()
        point=initial.clone();point[:,2]+=.09
        kin=ik_search11.gpu_kin(u,u.device)
        best=i["grasp_center_dist"].clone()
        live=torch.ones_like(best,dtype=torch.bool)
        history=[]
        ends=[]
        for t in range(1,301):
            a=torch.zeros((16,8),device=u.device);a[:,-1]=-1
            if mode=="policy":
                with torch.no_grad(): a=agent.get_action(obs,private_state=task.private_info(task.HOME_ID,i),deterministic=True)
            elif mode=="position_servo":
                q=u.agent.robot.qpos[:,:7].float()
                center=(u.agent.finger1_pad.pose.p+u.agent.finger2_pad.pose.p)*.5
                tf,j=kin.forward(q,True)
                local=(tf[:,:3,:3].transpose(1,2)@(center-tf[:,:3,3]).unsqueeze(-1))
                jrot=j[:,3:,:].reshape(-1,3,3,7)
                jac=j[:,:3,:]/10+torch.einsum("nijk,nj->nik",jrot,local.squeeze(-1))
                err=(point-center).clamp(-.012,.012)
                delta=jac.transpose(1,2)@torch.linalg.solve(jac@jac.transpose(1,2)+.001*torch.eye(3,device=u.device),err.unsqueeze(-1))
                a[:,:7]=((q+delta.squeeze(-1)-u.agent.controller.controllers["arm"]._target_qpos)/.05).clamp(-1,1)
            obs,r,te,tr,i=flat.step(a)
            dist=i["grasp_center_dist"]
            best=torch.where(live,torch.minimum(best,dist),best)
            if t in (1,2,3,5,10,15,25,50,100,300):
                history.append(dict(t=t,live=int(live.sum()),q_change=float((u.agent.robot.qpos[:,:7]-q0).abs()[live].mean()),arm_action=float(a[live,:7].abs().mean()), dist=float(dist[live].median()),b_z=float(i["bottle_pose"][live,2].median()),c_z=float(i["holder_pose"][live,2].median()),spilled=float(i["balls_spilled"][live].max())))
            for ix in ((te|tr)&live).nonzero().flatten().tolist():
                ends.append(dict(lane=ix,t=t,term=bool(te[ix]),fail=bool(i["fail"][ix]),hard=bool(i["fail_hard"][ix]),down=bool(i["bottle_down"][ix]),spill=float(i["balls_spilled"][ix]),b_z=float(i["bottle_pose"][ix,2]),cup_shift=float(i["holder_shift"][ix])))
            live &= ~(te|tr)
            if not live.any():break
        rows[mode]=dict(ends=ends,history=history,within50=int((best<=.05).sum()),closest=best.tolist())
        (out/"native.json").write_text(json.dumps(rows,indent=2))
        print("AUDIT",mode,rows[mode]["within50"],"duration",sorted(e["t"] for e in ends),"first",ends[:1],"snap",history[:3],flush=True)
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
    out=cp.parent/"native_motion_audit"
    out.mkdir(exist_ok=True)
    lease=LEASES/("gpu%d_pour_native_motion_audit_20261202"%record["gpu_index"])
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
    if sys.argv[1]=="worker": diagnostic(cp,cp.parent/"native_motion_audit")
    else: launch(cp)
