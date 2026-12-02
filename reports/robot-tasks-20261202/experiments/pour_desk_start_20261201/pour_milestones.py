"""Evaluate the original 48 full-table starts and 37 cross-side pairs."""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def measure(agent, flat, out, step):
    import numpy as np
    import torch
    raw = flat.unwrapped
    sampler = raw._sample_object_poses
    overlay = raw._green_sceen_rgb
    original_training_mode = agent.training
    layout_data = ROOT/"out/signed_approach_96/paired_rollout_6/results.json"
    reference = json.loads(layout_data.read_text())["seeds"]
    py_state = random.getstate()
    np_state = np.random.get_state()
    rows = []
    def hand():
        return (raw.agent.finger1_pad.pose.p+raw.agent.finger2_pad.pose.p)*.5
    def digest(t):
        return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()
    try:
        agent.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for ref in reference:
                seed = ref["seed"]
                a = torch.as_tensor(ref["bottle_a"],device=raw.device)
                b = torch.as_tensor(ref["bottle_b"],device=raw.device)
                cup = torch.as_tensor(ref["cup"],device=raw.device)
                trials = {}
                for side,target in (("a",a),("b",b)):
                    def fixed(n):
                        bp,bq,hp,hq=sampler(n)
                        assert torch.allclose(bp,a,atol=1e-5,rtol=0) and torch.allclose(hp,cup,atol=1e-5,rtol=0)
                        return target.clone(),bq,hp,hq
                    tick=[0]
                    def paired_overlay(*args,**kwargs):
                        key=seed+400000+1009*tick[0]
                        ps,ns=random.getstate(),np.random.get_state()
                        try:
                            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                                torch.manual_seed(key)
                                random.seed(key)
                                np.random.seed(key)
                                return overlay(*args,**kwargs)
                        finally:
                            random.setstate(ps)
                            np.random.set_state(ns)
                    raw._sample_object_poses=fixed
                    raw._green_sceen_rgb=paired_overlay
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    obs,info=flat.reset(seed=seed,options={"reconfigure":True})
                    start=hand().clone()
                    identity=digest(torch.cat((raw.camera_mount.pose.raw_pose,raw.agent.robot.qpos,raw.holder.pose.raw_pose),1))
                    assert identity==ref["closed_loop_six"]["96_"+side]["fingerprint"]
                    best=info["grasp_center_dist"].clone()
                    live=torch.ones_like(best,dtype=torch.bool)
                    survived_six=torch.zeros_like(live)
                    grasp=torch.zeros_like(live)
                    success=torch.zeros_like(live)
                    dy=torch.zeros_like(best)
                    for t in range(1,301 if side=="a" else 7):
                        tick[0]=t
                        action=agent.get_action(obs,private_state=None,deterministic=True)
                        obs,_,te,tr,info=flat.step(action)
                        best=torch.where(live,torch.minimum(best,info["grasp_center_dist"]),best)
                        grasp |= live & info["stable_grasp"]
                        success |= live & info["success"]
                        live &= ~(te|tr)
                        if t==6:
                            survived_six=live.clone()
                            dy=hand()[:,1]-start[:,1]
                        if not live.any():
                            break
                    trials[side]=(target[:,1]-start[:,1],dy,survived_six)
                    if side=="a":
                        closest=best.tolist()
                        grasped=grasp.tolist()
                        succeeded=success.tolist()
                ta,da,va=trials["a"]
                tb,db,vb=trials["b"]
                eligible=(ta*tb<0)&(torch.minimum(ta.abs(),tb.abs())>=.03)
                correct=eligible&va&vb&(da*ta>0)&(db*tb>0)
                rows.append(dict(seed=seed,closest_m=closest,ever_stable_grasp=grasped,ever_success=succeeded,
                                 eligible=eligible.tolist(),correct=correct.tolist(),dy_a=da.tolist(),dy_b=db.tolist()))
    finally:
        raw._sample_object_poses=sampler
        raw._green_sceen_rgb=overlay
        agent.train(original_training_mode)
        random.setstate(py_state)
        np.random.set_state(np_state)
    distances=[v for row in rows for v in row["closest_m"]]
    pairs=sum(sum(row["eligible"]) for row in rows)
    assert len(distances)==48 and pairs==37
    result=dict(policy_steps=step,episodes=len(distances),paired_starts=pairs,
                within_5cm=sum(v<=.05 for v in distances),closest_median_cm=float(np.median(distances))*100,
                changed_direction_correctly=sum(sum(row["correct"]) for row in rows),
                stable_grasp=sum(sum(row["ever_stable_grasp"]) for row in rows),
                pour_success=sum(sum(row["ever_success"]) for row in rows),details=rows)
    path=out/("eval_%09d.json"%step)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(path)
    print("MILESTONE", {k:v for k,v in result.items() if k!="details"},flush=True)
    return result
