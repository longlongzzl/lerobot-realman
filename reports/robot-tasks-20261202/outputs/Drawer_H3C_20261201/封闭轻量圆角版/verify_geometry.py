"""Acquire and pull the new handle through motor actions, then check curriculum resets."""
import json
import time
import imageio.v2 as imageio
import numpy as np
import torch

import h3c_env
from printed_mass import TOTAL_KG
from geometry import solve_path
from h3c_train import geometry
from physical import Physical, ROOT
from scene import free_cabinet, make_scene, pose_delta, root_pose


def capture(p, group, seed):
    b=p.b
    def cpu(v):
        return v[0].detach().cpu().numpy().copy()
    return dict(robot_qpos=cpu(b.agent.robot.qpos),robot_pose=cpu(b.agent.robot.pose.raw_pose),
                door_qpos=cpu(b.door.qpos),door_pose=cpu(b.door.pose.raw_pose),
                gripper_drive_target=cpu(p.g._target_qpos[:,p.g.control_joint_indices]),
                home_qpos=cpu(b._return_qpos),group=group,source_bank_pick=seed)


def dump_bank(bank):
    return {key:np.stack([row[key] for row in bank]) for key in bank[0]}


@torch.inference_mode()
def main():
    free_cabinet(TOTAL_KG)
    env=make_scene(1,record=True)
    bank=[]
    results=[]
    for seed in (3,2,4,5,1,6,17,29,43,72,103,149):
        env.reset(seed=seed,options={'reconfigure':True})
        p=Physical(env)
        p.absolute.fill_(True)
        b=p.b
        origin=root_pose(p)
        rest=b.agent.robot.qpos[0,:7].cpu().numpy().copy()
        frames=[]
        trace=[]
        safe=True
        near=None
        grasp=None
        pulled=None
        streak=peak=0
        def tick(goal,drive,phase,rate):
            nonlocal safe,streak,peak
            a=torch.zeros((1,8),device=b.device)
            error=goal-p.arm._target_qpos[0].cpu().numpy()
            a[0,:7]=torch.as_tensor(np.clip(error,-rate,rate)/.05,device=b.device)
            a[0,-1]=drive/.455-1
            _,_,_,_,info=env.step(a)
            shift,tilt=pose_delta(root_pose(p),origin)
            lift=float((root_pose(p)-origin)[0,2])
            safe &= not bool(info['forbidden_contact_once'][0]) and float(shift[0])<=.010 and float(tilt[0])<=np.deg2rad(3) and lift<=.005
            held=bool(info['handle_grasped'][0])
            distance,_,ready=geometry(b)
            streak=streak+1 if safe and held else 0
            peak=max(peak,streak)
            row=dict(phase=phase,gap=float(b._finger_gap()[0]),dist=float(info['pad_mid_to_handle_dist'][0]),
                     ext=float(b._drawer_extension()[0]),held=held,clean=safe,shift=float(shift[0]),streak=streak,
                     ready=float(ready[0]),reach_distance=float(distance[0]),force=float(b._peak_handle_force[0]),
                     forbidden=bool(info['forbidden_contact'][0]))
            trace.append(row)
            if len(trace)%3==0:frames.append(b.render_rgb_array()[0].cpu().numpy()[...,:3].copy())
            return row
        target=float(p.g.qpos[0,p.g.control_joint_indices].item())
        for _ in range(50):
            gap=float(b._finger_gap()[0])
            target=float(np.clip(target+np.clip((gap-.048)*4,-.04,.04),0,.91))
            tick(rest,target,'prepare',.025)
            if abs(gap-.048)<.001:break
        goals,errors=solve_path(p)
        if safe and max(errors)<.008:
            for idx in (2,0):
                for _ in range(100):
                    row=tick(goals[idx],target,'approach',.028)
                    if not safe or np.linalg.norm(b.agent.robot.qpos[0,:7].cpu().numpy()-goals[idx])<.020:break
                if not safe:break
            if safe and row['dist']<.018 and not row['held']:
                near=capture(p,3,seed)
            if safe:
                for _ in range(36):
                    row=tick(goals[0],.91,'close',.018)
                    if streak==20:grasp=capture(p,1,seed)
                    if not safe:break
            if grasp is not None:
                for goal in goals[1:]:
                    for _ in range(50):
                        row=tick(goal,.91,'pull',.009)
                        if not safe or np.linalg.norm(b.agent.robot.qpos[0,:7].cpu().numpy()-goal)<.019:break
                    if not safe:break
        opened=any(r['clean'] and r['held'] and r['ext']>=.060 for r in trace)
        if opened and safe and row['held'] and row['ext']>=.060:
            pulled=capture(p,2,seed)
            for _ in range(24):
                row=tick(goals[-1],0.,'release',.012)
                if not safe or (not row['held'] and row['gap']>=.048 and row['force']<.5):break
            if safe and not row['held']:
                outward,withdraw_err=solve_path(p)
                if max(withdraw_err)<.008:
                    for goal in outward[1:]:
                        for _ in range(28):
                            row=tick(goal,0.,'withdraw',.014)
                            if not safe or np.linalg.norm(b.agent.robot.qpos[0,:7].cpu().numpy()-goal)<.022:break
                        if not safe:break
                    if safe:
                        for _ in range(8):row=tick(outward[-1],0.,'withdraw',.014)
        def clear_out(r):
            return r['clean'] and not r['held'] and r['gap']>=.040 and r['force']<.5 and r['dist']>=.060 and r['ext']>=.060
        withdrawn=len(trace)>=5 and all(clear_out(r) for r in trace[-5:])
        longest_pull=max((r['ext'] for r in trace if r['clean'] and r['held']),default=0.)
        # Qualify the actual settled resets, not merely the poses before capture.
        qualified=[]
        for sample in (near,grasp,pulled):
            if sample is None:continue
            p.bank={k:torch.as_tensor(v,device=b.device) for k,v in dump_bank([sample]).items()}
            p.restore(np.array([0]))
            info=b.get_info()
            kind=sample['group']
            ok=not bool(info['forbidden_contact'][0]) and bool(info['handle_grasped'][0])==(kind in (1,2))
            if kind==2:ok &= float(b._drawer_extension()[0])>=.060
            ok &= float(info['pad_mid_to_handle_dist'][0])<.020
            if ok:
                bank.append(sample)
                qualified.append(kind)
        report=dict(seed=seed,clean_hold_controls=peak,clean_held_pull_mm=1000*longest_pull,
                    clean_open60=opened,withdrawn=withdrawn,qualified=qualified,max_ik_error_mm=1000*max(errors),
                    peak_shift_mm=1000*max(r['shift'] for r in trace),final_phase=trace[-1]['phase'])
        results.append(report)
        (ROOT/'geometry_results.json').write_text(json.dumps(results,indent=2))
        (ROOT/f'trace_{seed}.json').write_text(json.dumps(trace))
        if frames and (opened or seed==3):
            imageio.mimwrite(ROOT/f'script_{seed}.mp4',frames,fps=20/3,codec='libx264',ffmpeg_params=['-threads','1'])
        if bank:np.savez_compressed(ROOT/'validated_bank.npz',**dump_bank(bank))
        with (ROOT/'health.jsonl').open('a') as f:f.write(json.dumps(dict(healthy=True,seed=seed,controls=len(trace),time=time.time()))+'\n')
        print(report,flush=True)
        if sum(3 in r['qualified'] and 1 in r['qualified'] for r in results)>=3 and any(r['withdrawn'] for r in results):break
    env.close()
    assert any(r['clean_open60'] and r['clean_hold_controls']>=20 for r in results),results
    assert all(any(row['group']==g for row in bank) for g in (1,3)),results


if __name__=='__main__':
    main()
