"""Compare scripted approaches to an open-gripper hover on the corrected desk."""
import json
import numpy as np
import sapien
from scipy.optimize import least_squares
from preview_start import ARCHIVE, ROOT, add_objects, robot_in_scene, scene_definitions, with_mesh_paths


def arm_indices(robot):
    names = [j.name for j in robot.active_joints]
    return [names.index(f"joint_{i}") for i in range(1, 8)]


def hand_center(robot):
    return np.mean([l.entity.pose.p for l in robot.links if l.name in ("left_pad","right_pad")], axis=0)


def solve(kin, target, reference):
    ids = arm_indices(kin)
    limits = kin.get_qlimits()[ids]
    q = kin.get_qpos()
    def residual(x):
        q[ids] = x
        kin.set_qpos(q)
        # Seven redundant axes, regularized towards previous waypoint.
        return np.r_[hand_center(kin) - target, .006*(x-reference)]
    def jac(x):
        step = 1e-3
        eye = np.eye(7)*step
        return np.stack([(residual(x+h)-residual(x-h))/(2*step) for h in eye], axis=1)
    result = least_squares(residual, reference, jac=jac, bounds=(limits[:,0]+.006, limits[:,1]-.006), max_nfev=80)
    error = np.linalg.norm(residual(result.x)[:3])
    return result.x, float(error)


def trial(settings, kin, bottle_pose, holder_pose, route):
    z = settings["DESK_TOP_Z"]
    scene = sapien.Scene()
    scene.set_timestep(1/240)
    scene.add_ground(0,render=False)
    b = scene.create_actor_builder()
    settings["add_desk_geometry"](b,sapien.physx.PhysxMaterial(.6,.6,0.))
    b.build_static("user_desk")
    robot = robot_in_scene(scene, settings["START_QPOS"])
    bp, hp = bottle_pose.copy(),holder_pose.copy()
    bp[2] = hp[2] = z+.0006
    layout = dict(bottle_center=bp[:2],holder_center=hp[:2])
    bottle, holder = add_objects(scene,z,layout)
    bottle.set_pose(sapien.Pose(bp[:3],bp[3:]))
    holder.set_pose(sapien.Pose(hp[:3],hp[3:]))
    ids = arm_indices(robot)
    names = {l.name for l in robot.links}
    hits = set()
    steps = 0
    def advance():
        nonlocal steps
        for _ in range(12):
            scene.step()
            for c in scene.physx_system.get_contacts():
                pair={body.entity.name for body in c.bodies}
                if pair & names and pair & {"bottle","holder","user_desk"}:
                    if any(np.linalg.norm(p.impulse)*240 > .2 for p in c.points):
                        hits.add(tuple(sorted(pair)))
        steps += 1

    for _ in range(5):
        advance()
    start = hand_center(robot)
    grasp = bp[:3] + [0,0,.09]
    hover = grasp + [0,0,.08]
    high = max(float(hover[2])+.06,float(start[2])+.12)
    waypoints = ([hover] if route == "direct" else
                 [np.r_[start[:2],high], np.r_[hover[:2],high], hover])
    qref = np.array(settings["START_QPOS"])
    command = qref.copy()
    errors = []
    for point in waypoints:
        qref, err = solve(kin,point,qref)
        errors.append(err)
        for _ in range(60):
            command += np.clip(qref-command,-.045,.045)
            measured = robot.get_qpos()[ids]
            command = np.clip(command, measured-.20, measured+.20)
            for j,v in zip(ids,command):
                robot.active_joints[j].set_drive_target(v)
            advance()
            if np.linalg.norm(hand_center(robot)-point) < .010 and np.max(np.abs(command-qref)) < .02:
                break
    for _ in range(4):
        advance()
    endpoint = float(np.linalg.norm(hand_center(robot)-hover))
    drift = [float(np.linalg.norm(o.pose.p-p)) for o,p in ((bottle,bp[:3]),(holder,hp[:3]))]
    return dict(start_distance_m=float(np.linalg.norm(start-grasp)), endpoint_error_m=endpoint,
                grasp_distance_m=float(np.linalg.norm(hand_center(robot)-grasp)),
                ik_errors_m=errors, contact_pairs=sorted(hits), object_drifts_m=drift,
                reached=endpoint<=.015, clean=endpoint<=.015 and not hits and max(drift)<.005,
                control_steps=steps)


def main():
    settings=scene_definitions()
    sapien.physx.set_shape_config(contact_offset=.001, rest_offset=0)
    sapien.physx.set_body_config(solver_position_iterations=16,solver_velocity_iterations=4)
    kin_scene=sapien.Scene()
    kin=robot_in_scene(kin_scene, settings["START_QPOS"])
    history=json.loads((ARCHIVE/"pour/round22/evidence/out/baseline22.json").read_text())
    batches=[r for r in history["rows"] if r["mode"]=="policy"]
    rows=[]
    for r in batches:
        # Use lane zero from every historical seed, identical poses for both arms.
        bp=np.array(r["start"]["bottle_sample"][0]); hp=np.array(r["start"]["holder_sample"][0])
        for route in ("direct","overhead"):
            result=trial(settings,kin,bp,hp,route)
            rows.append(dict(seed=r["seed"],lane=0,route=route,**result))
    summary={}
    for route in ("direct","overhead"):
        subset=[r for r in rows if r["route"]==route]
        summary[route]=dict(n=len(subset),reached=sum(r["reached"] for r in subset),
                            clean=sum(r["clean"] for r in subset),
                            touched_cup=sum(any("holder" in p for p in r["contact_pairs"]) for r in subset),
                            touched_bottle=sum(any("bottle" in p for p in r["contact_pairs"]) for r in subset))
    data=dict(scope="Scripted approach to 8 cm above the grasp point. CPU PhysX, nominal materials, no policy, no particles or grasp.",
              criterion="hand within 15 mm of hover; no robot contact >0.2 N with cup, bottle, or desk; both objects drift <5 mm",
              summary=summary,rows=rows)
    (ROOT/"approach_comparison.json").write_text(json.dumps(data,indent=2))
    print(json.dumps(summary))


if __name__=="__main__":
    with_mesh_paths(main)

