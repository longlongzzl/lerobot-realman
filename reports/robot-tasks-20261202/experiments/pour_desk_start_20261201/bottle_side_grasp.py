"""Plan and physically check an oblique, bottle-side start on the project desk."""
import json
import math
import sys
import numpy as np
import sapien
from scipy.optimize import least_squares
from preview_start import ARCHIVE, ROOT, add_objects, robot_in_scene, scene_definitions, with_mesh_paths
from approach_probe import arm_indices

REST_SIDE = np.deg2rad([45.,0.,0.,-90.,0.,-90.,60.])
def links(robot):
    return {l.name:l for l in robot.links}

def unit(x):
    return x/max(np.linalg.norm(x),1e-12)

def hand(link):
    left=link["left_pad"].entity.pose.p.astype(float)
    right=link["right_pad"].entity.pose.p.astype(float)
    center=(left+right)/2
    jaw=unit(right-left)
    forward=center-link["gripper_base_link"].entity.pose.p
    return center, unit(forward-np.dot(forward,jaw)*jaw), jaw

def fit(fn,initial,lo,hi):
    eye=np.eye(len(initial))*.001
    def jac(x):
        return np.stack([(fn(x+h)-fn(x-h))/.002 for h in eye],axis=1)
    return least_squares(fn,initial,jac=jac,bounds=(lo,hi),max_nfev=120).x

class Planner:
    def __init__(self,robot):
        self.robot=robot
        self.link=links(robot)
        self.ids=arm_indices(robot)
        self.values=robot.get_qpos()
        self.lo,self.hi=robot.get_qlimits()[self.ids].T
        self.lo=self.lo+.01
        self.hi=self.hi-.01

    def frame(self,q):
        self.values[self.ids]=q
        self.robot.set_qpos(self.values)
        return hand(self.link)

    def goal(self,xyz,forward,jaw,ref):
        def residual(q):
            center,d,j=self.frame(q)
            return np.r_[center-xyz,.10*(d-forward),.10*(j-jaw),.001*(q-ref)]
        return fit(residual,ref,self.lo,self.hi)

def configure_hand(scene,robot):
    link=links(robot)
    for j in robot.active_joints:
        arm=j.name.startswith("joint_")
        active=j.name in {"gripper_Right_1_Joint","gripper_Left_1_Joint"}
        j.set_drive_properties(1000 if arm or active else 0, 100 if arm or active else 0,
                               20 if arm else 5)
        j.set_friction(.1 if arm else 1. if active else 0.)
    # Match RM75Robot._after_loading_articulation on the archived 7001 model.
    for name,body in link.items():
        if name.startswith("gripper_") or name in {"link_6","link_7","left_pad","right_pad"}:
            for shape in body.collision_shapes:
                groups=list(shape.get_collision_groups())
                groups[2] |= 1<<31
                shape.set_collision_groups(groups)
    for side in ("Left","Right"):
        support=link[f"gripper_{side}_Support_Link"]
        for shape in support.collision_shapes:
            shape.set_physical_material(sapien.physx.PhysxMaterial(2.,2.,0.))
            shape.patch_radius=.1
            shape.min_patch_radius=.1
        drive=scene.create_drive(link[f"gripper_{side}_2_Link"],sapien.Pose([.0404,.0375,0]),
                                 support,sapien.Pose([-.0141,.017,0]))
        drive.set_limit_x(0,0)
        drive.set_limit_y(0,0)
        drive.set_limit_z(0,0)

def add_water(scene,pose):
    mat=sapien.physx.PhysxMaterial(.05,.04,0)
    for k in range(16):
        b=scene.create_actor_builder()
        delta=[((k%4)-1.5)*.010,((k//4)%2-.5)*.011,.012+(k//8)*.012]
        b.initial_pose=pose*sapien.Pose(delta)
        b.add_sphere_collision(radius=.004,material=mat,density=1000)
        b.build(f"water_{k}")

def one_trial(c,kin,q,forward,jaw,bp,hp,record=False,*,spawn_z=None):
    scene=sapien.Scene()
    scene.set_timestep(1/240)
    scene.add_ground(0,render=record,render_half_size=[2,2],render_material=sapien.render.RenderMaterial(base_color=[.49,.48,.45,1],roughness=.8))
    b=scene.create_actor_builder()
    c["add_desk_geometry"](b,sapien.physx.PhysxMaterial(.6,.6,0))
    b.build_static("desk")
    robot=robot_in_scene(scene,q)
    configure_hand(scene,robot)
    link=links(robot)
    z=c["DESK_TOP_Z"]
    bp=bp.copy(); hp=hp.copy()
    bp[2]=hp[2]=z+.0006 if spawn_z is None else spawn_z
    bottle,holder=add_objects(scene,z,dict(bottle_center=bp[:2],holder_center=hp[:2]))
    bottle.set_pose(sapien.Pose(bp[:3],bp[3:])); holder.set_pose(sapien.Pose(hp[:3],hp[3:]))
    add_water(scene,bottle.pose)
    ids=arm_indices(robot)
    active=[j for j in robot.active_joints if j.name in ("gripper_Left_1_Joint","gripper_Right_1_Joint")]
    target=bp[:3]+[0,0,.09]
    ref=q.copy();command=q.copy()
    hazards=set(); initial_hits=set(); history=[]
    holder_drift=0.
    def step(goal,grip,phase):
        nonlocal command,holder_drift
        measured=robot.get_qpos()[ids]
        command=np.clip(command+np.clip(goal-command,-.045,.045),measured-.20,measured+.20)
        for i,v in zip(ids,command):
            robot.active_joints[i].set_drive_target(v)
        for j in active:
            j.set_drive_target(grip)
        # Record hazards each physics substep. Bilateral grip is checked at the control-step boundary.
        for _ in range(12):
            scene.step()
            forces={s:np.zeros(3) for s in ("Left","Right")}
            for ct in scene.physx_system.get_contacts():
                n0,n1=(x.entity.name for x in ct.bodies)
                pair={n0,n1}
                if not (pair & link.keys() or pair=={"holder","bottle"}):
                    continue
                impulse=sum((pt.impulse for pt in ct.points),start=np.zeros(3))*240
                if np.linalg.norm(impulse)<=.2:
                    continue
                if ("holder" in pair or "desk" in pair) and pair & link.keys() or pair=={"bottle","holder"}:
                    hazards.add(tuple(sorted(pair)))
                if phase=="start" and "bottle" in pair and pair & link.keys():
                    initial_hits.add(tuple(sorted(pair)))
                for side in forces:
                    finger=f"gripper_{side}_Support_Link"
                    if pair=={"bottle",finger}:
                        forces[side]+=impulse if finger==n0 else -impulse
            holder_drift=max(holder_drift,float(np.linalg.norm(holder.pose.p-hp[:3])))
        center,_,jaw_now=hand(link)
        mat=bottle.pose.to_transformation_matrix()
        bottle_axis=mat[:3,2]
        gap=np.linalg.norm(link["right_pad"].entity.pose.p-link["left_pad"].entity.pose.p)
        body_point=bottle.pose.p+.09*bottle_axis
        between=(body_point-link["left_pad"].entity.pose.p)@jaw_now
        f1,f2=forces.values()
        held=(np.linalg.norm(f1)>.2 and np.linalg.norm(f2)>.2 and
              (f1@jaw_now)*(f2@jaw_now)<0 and 0<between<gap<.085 and np.linalg.norm(center-body_point)<.07)
        clearance=float(bottle.pose.p[2]+.145*min(bottle_axis[2],0)-.0275*abs(mat[2,0])-.025*abs(mat[2,1])-z)
        history.append((phase,bool(held),clearance,float(np.linalg.norm(center-body_point)),float(gap)))
        if record:
            scene.update_render()
            camera.take_picture()
            pixels=(np.clip(camera.get_picture("Color")[...,:3],0,1)*255).astype(np.uint8)
            video.send(pixels.tobytes())
    if record:
        from transforms3d.quaternions import mat2quat
        from imageio_ffmpeg import write_frames
        eye=np.array([.72,.26,.53])
        view=unit(np.array([.17,-.068,.23])-eye)
        left=unit(np.cross([0,0,1.],view))
        camera=scene.add_camera("grasp replay",640,480,.75,.01,100)
        camera.set_entity_pose(sapien.Pose(eye,mat2quat(np.column_stack([view,left,np.cross(view,left)]))))
        scene.set_ambient_light([.55]*3)
        scene.add_directional_light([.25,.4,-1],[1.4]*3,shadow=True)
        video=write_frames(str(ROOT/"bottle_side_grasp.mp4"),(640,480),fps=20,codec="libx264",pix_fmt_out="yuv420p",
                           output_params=["-movflags","+faststart"], ffmpeg_log_level="error")
        video.send(None)
    for _ in range(6): step(q,0,"start")
    # Approach the bottle with open fingers, close in place, lift vertically, then hold.
    for distance in (.060,.030,0.):
        point=target-forward*distance
        ref=kin.goal(point,forward,jaw,ref)
        for k in range(36):
            step(ref,0,"approach")
            if k>=4 and np.linalg.norm(hand(link)[0]-point)<.004:break
    for _ in range(22):step(ref,.91,"close")
    for height in (.025,.050,.085):
        point=target+[0,0,height]
        ref=kin.goal(point,forward,jaw,ref)
        for k in range(28):
            step(ref,.91,"lift")
            if k>=3 and np.linalg.norm(hand(link)[0]-point)<.004: break
    for _ in range(14):step(ref,.91,"hold")
    if record:
        video.close()
    last=history[-10:]
    lifted=all(r[1] and r[2]>=.05 for r in last)
    return dict(grasp_then_lift=bool(lifted and not initial_hits and not hazards and holder_drift<=.005),
                initial_clear=not initial_hits, hazards=sorted(hazards),holder_drift_m=holder_drift,
                grasp_steps=sum(r[1] for r in history),final_held_steps=sum(r[1] for r in last),
                final_min_clearance_m=min(r[2] for r in last),steps=len(history),
                close_end=next(r for r in reversed(history) if r[0]=="close"),final=last[-1])

def run():
    c=scene_definitions()
    sapien.physx.set_shape_config(contact_offset=.001,rest_offset=0.)
    sapien.physx.set_body_config(solver_position_iterations=16,solver_velocity_iterations=4)
    scene=sapien.Scene()
    kin=Planner(robot_in_scene(scene,REST_SIDE))
    nominal=np.r_[c["DEFAULT_LAYOUT"]["bottle_center"],c["DESK_TOP_Z"]+.0006+.09]
    q=np.array(c["PRACTICE_QPOS"])
    p,d,j=kin.frame(q)
    assert abs(q[0]-math.pi/4)<1e-6 and np.linalg.norm(p+.10*d-nominal)<.001
    history=json.loads((ARCHIVE/"pour/round22/evidence/out/baseline22.json").read_text())
    batches=[r for r in history["rows"] if r["mode"]=="policy"]
    rows=[]
    for r in batches[:1] if "--one" in sys.argv else batches:
        for lane in ((0,) if "--one" in sys.argv else (0,1)):
            bp=np.array(r["start"]["bottle_sample"][lane])
            hp=np.array(r["start"]["holder_sample"][lane])
            record="--video" in sys.argv and not rows
            row=dict(seed=r["seed"],lane=lane,**one_trial(c,kin,q,d,j,bp,hp,record))
            rows.append(row)
            print(json.dumps(row),flush=True)
    if "--one" not in sys.argv:
        data=dict(qpos=q.tolist(),pad_position=p.tolist(),forward=d.tolist(),jaw_axis=j.tolist(),
                  cases=rows,passed=sum(r["grasp_then_lift"] for r in rows),n=len(rows),
                  criterion="both fingers in opposing contact and bottle clearance >=50 mm for final ten consecutive controls, no cup/desk hazard or initial bottle contact, cup drift <=5 mm",
                  scope="Scripted CPU PhysX; 16 rigid particles; nominal friction/masses; 20 Hz control, 240 Hz physics; no policy.")
        (ROOT/"bottle_side_grasp_check.json").write_text(json.dumps(data,indent=2))
if __name__=="__main__":
    with_mesh_paths(run)

