"""Action-only scripted reference on the free cabinet. No policy or bank restores."""
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from scipy.optimize import least_squares
from scene import make_scene, free_cabinet, root_pose, pose_delta
from physical import Physical, ROOT
from grasp_timing import arm_to_handle, approach_progress, retreat_adjustment


def solve_path(p):
    b = p.b
    robot = b.agent.robot
    pin = robot._objs[0].create_pinocchio_model()
    ids = {link.name.split('RM75_')[-1]: i for i, link in enumerate(robot._objs[0].links)}
    inverse = np.linalg.inv(robot.pose.to_transformation_matrix()[0].cpu().numpy())
    box = robot.get_qlimits()[0, :7].cpu().numpy()
    lo, hi = box[:, 0] + .025, box[:, 1] - .025
    handle = b.handle_link.pose.to_transformation_matrix()[0].cpu().numpy()
    center = (handle @ np.array([0., .0275, .02485, 1.]))[:3]
    normal, up = handle[:3, 1], handle[:3, 2]
    qfull = robot.qpos[0].cpu().numpy().copy()
    def solve(offset, seed):
        target = (inverse @ np.r_[center + normal * offset, 1.])[:3]
        def residual(q):
            qfull[:7] = q
            pin.compute_forward_kinematics(qfull)
            l, r, w = [pin.get_link_pose(ids[k]).p for k in ('left_pad','right_pad','gripper_base_link')]
            mid = (l + r) / 2
            jaw, wrist = l - r, w - mid
            return np.r_[10*(mid-target), .35*(jaw/np.linalg.norm(jaw)-inverse[:3,:3]@up),
                         .35*(wrist/np.linalg.norm(wrist)-inverse[:3,:3]@normal)]
        s = least_squares(residual, np.clip(seed,lo,hi), bounds=(lo,hi), diff_step=.001,
                          max_nfev=200, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        return s.x, float(np.linalg.norm(residual(s.x)[:3]) / 10)
    seed = np.array([.51326,-1.42451,.07820,-1.33948,.63514,-1.83474,2.90239])
    goals, errors = [], []
    for offset in (0., .02, .04, .06, .073):
        seed, err = solve(offset, seed)
        goals.append(seed.copy())
        errors.append(err)
    return goals, errors


def main():
    free_cabinet(5.)
    env = make_scene(1, record=True)
    results = []
    for seed in (2,3,4,5,1,6,17,29,43,72,103,149):
        env.reset(seed=seed,options={'reconfigure': True})
        p = Physical(env)
        p.absolute.fill_(True)
        b = p.b
        q = b.agent.robot.qpos[0,:7].cpu().numpy().copy()
        origin = root_pose(p)
        original_handle = b._get_handle_query_pos().clone()
        wrist = b.agent.robot.links_map['gripper_base_link']
        best_distance = arm_to_handle(wrist.pose.to_transformation_matrix(), original_handle)
        previous_distance = best_distance.clone()
        safe = torch.ones_like(best_distance, dtype=torch.bool)
        previous_grasp = b.get_info()['handle_grasped'].clone()
        acquired = torch.zeros_like(previous_grasp)
        rows, frames = [], []
        def tick(goal, grip, phase, rate):
            nonlocal best_distance, previous_distance, previous_grasp, acquired, safe
            delta = goal - p.arm._target_qpos[0].cpu().numpy()
            a = torch.zeros((1,8),device=b.device)
            a[0,:7] = torch.as_tensor(np.clip(delta,-rate,rate)/.05, device=b.device)
            a[0,7] = grip
            _,_,_,_,i = env.step(a)
            ds, angle = pose_delta(root_pose(p),origin)
            lift = (root_pose(p)-origin)[:,2]
            safe &= ~i['forbidden_contact_once'] & (ds<=.010) & (angle<=np.deg2rad(3)) & (lift<=.005)
            distance = arm_to_handle(wrist.pose.to_transformation_matrix(), original_handle)
            eligible = safe & ~previous_grasp & ~i['handle_grasped'] & (phase!='pull')
            retreat = retreat_adjustment(best_distance, previous_distance, distance, eligible & ~acquired)
            best_distance, approach_credit = approach_progress(best_distance, distance, eligible)
            previous_distance = distance
            previous_grasp = i['handle_grasped'].clone()
            acquired |= safe & previous_grasp
            rows.append(dict(phase=phase, gap=float(b._finger_gap()[0]), ext=float(b._drawer_extension()[0]),
                             grasp=bool(i['handle_grasped'][0]), collision=bool(i['forbidden_contact'][0]),
                             base=float(ds[0]), tilt=float(angle[0]), lift=float(lift[0]),
                             arm_distance=float(distance[0]), approach_credit=float((approach_credit+retreat)[0]),
                             retreat_adjustment=float(retreat[0])))
            if len(rows)%3 == 0:
                f=b.render_rgb_array()[0].cpu().numpy()[...,:3]
                frames.append(f)
            return rows[-1]
        # Absolute target selected by measured pad separation, then held during approach.
        target=float(p.g.qpos[0,p.g.control_joint_indices].item())
        for _ in range(55):
            gap=float(b._finger_gap()[0])
            target=float(np.clip(target+np.clip((gap-.035)*4,-.04,.04),0,.91))
            tick(q,target/.455-1,'set_aperture',.025)
            if abs(gap-.035)<.001: break
        goals, errors=solve_path(p)
        if max(errors)<.006:
            for _ in range(120):
                row=tick(goals[0],target/.455-1,'approach',.037)
                if row['collision'] or np.linalg.norm(b.agent.robot.qpos[0,:7].cpu().numpy()-goals[0])<.032: break
            if not any(r['collision'] for r in rows):
                for _ in range(26):
                    tick(goals[0],1.,'close',.025)
                if any(r['grasp'] for r in rows):
                    for goal in goals[1:]:
                        for _ in range(45):
                            row=tick(goal,1.,'pull',.009)
                            if row['collision'] or np.linalg.norm(b.agent.robot.qpos[0,:7].cpu().numpy()-goal)<.024: break
                        if row['collision']:break
        clean=True; streak=0; opened=False
        for r in rows:
            clean &= not r['collision'] and r['base']<=.01 and r['tilt']<=np.deg2rad(3) and r['lift']<=.005
            streak=streak+1 if clean and r['grasp'] and r['ext']>=.06 else 0
            opened |= streak>=3
        summary=dict(seed=seed,clean_open=opened,grasp=any(r['grasp'] for r in rows),
                     max_ext=max(r['ext'] for r in rows),forbidden=any(r['collision'] for r in rows),
                     max_base_mm=1000*max(r['base'] for r in rows),ik_errors_m=errors)
        results.append(summary)
        (ROOT/f'script_{seed}.json').write_text(json.dumps(rows))
        (ROOT/'geometry_results.json').write_text(json.dumps(results,indent=2))
        print('GEOMETRY',summary,flush=True)
        if frames and (opened or seed==2):
            imageio.mimwrite(ROOT/f'script_{seed}.mp4',frames,fps=20/3,codec='libx264',ffmpeg_params=['-threads','1'])
        if opened:break
    env.close()


if __name__=='__main__':
    main()

