"""Check the raised-home reset, sampled footprints, physical settling and scripted pickup."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import sapien
import torch
from PIL import Image
from scipy.spatial import ConvexHull

import full_table_layout as table
from preview_start import ROOT, add_objects, camera_image, robot_in_scene, scene_definitions, with_mesh_paths
from approach_probe import arm_indices, hand_center
from bottle_side_grasp import Planner, add_water, configure_hand, one_trial

SEED=261201
N=10000


def world_to_local(xy,center,yaw):
    v=xy-center
    c,s=math.cos(yaw),math.sin(yaw)
    return v @ np.array([[c,-s],[s,c]])


def shapes(bp,bq,hp):
    # Independent world-coordinate corner/segment distances for upright collision footprints.
    yaw=2*np.arctan2(bq[:,3],bq[:,0])
    rot=np.stack((np.cos(yaw),np.sin(yaw)),axis=-1)
    perp=np.stack((-rot[:,1],rot[:,0]),axis=-1)
    corners=np.stack([bp[:,:2]+sx*.0275*rot+sy*.025*perp for sx,sy in [(-1,-1),(1,-1),(1,1),(-1,1)]],axis=1)
    seg=np.roll(corners,-1,axis=1)-corners
    delta=hp[:,None,:2]-corners
    fraction=np.clip((delta*seg).sum(-1)/(seg*seg).sum(-1),0,1)
    nearest=np.linalg.norm(delta-fraction[:,:,None]*seg,axis=-1).min(1)
    return corners,nearest-.0415


def run():
    import trimesh
    import hashlib
    c=scene_definitions()
    q=np.array(c["HOME_RAISED_QPOS"])
    assert np.array_equal(np.round(np.rad2deg(q)),[90,0,0,-65,0,-90,60])
    center=np.array(c["DESK_CENTER"])
    z=c["DESK_TOP_Z"]
    desk_yaw=c["DESK_YAW"]
    rng=torch.Generator().manual_seed(SEED)
    torch.set_num_threads(1)
    bp,bq,hp,hq=[v.numpy() for v in table.sample_poses(N,"cpu",center,desk_yaw,z,generator=rng)]
    corners,gaps=shapes(bp,bq,hp)
    assert gaps.min()>=.03-1e-6
    # Independent mesh support polygon at tabletop height.
    mesh=trimesh.load("assets/desk.glb",force="scene").to_geometry()
    hull=ConvexHull(mesh.vertices[mesh.vertices[:,2]>.096,:2]).equations
    local=world_to_local(corners,center,desk_yaw)
    bottle_margins=-(local@hull[:,:2].T+hull[:,2]).max(axis=(1,2))
    cup_margins=-(world_to_local(hp[:,:2],center,desk_yaw)@hull[:,:2].T+hull[:,2]).max(axis=1)-.0415
    assert min(bottle_margins.min(),cup_margins.min())>0
    def quadrants(xy):
        v=world_to_local(xy,center,desk_yaw)
        return np.bincount(2*(v[:,0]>0)+(v[:,1]>0).astype(int),minlength=4).tolist()
    for single in (bp,hp):
        assert min(quadrants(single[:,:2]))>N*.18

    sapien.physx.set_shape_config(contact_offset=.001,rest_offset=0)
    sapien.physx.set_body_config(solver_position_iterations=16,solver_velocity_iterations=4)
    scene=sapien.Scene()
    scene.set_timestep(1/240)
    b=scene.create_actor_builder()
    c["add_desk_geometry"](b,sapien.physx.PhysxMaterial(.6,.6,0))
    b.build_static("desk")
    scene.add_ground(0,render_half_size=[2,2],render_material=sapien.render.RenderMaterial(base_color=[.49,.48,.45,1],roughness=.8))
    scene.set_ambient_light([.55]*3)
    scene.add_directional_light([.25,.4,-1],[1.4]*3,shadow=True)
    robot=robot_in_scene(scene,q)
    configure_hand(scene,robot)
    initial_q=robot.get_qpos().copy()
    mid=hand_center(robot).copy()
    names={l.name for l in robot.links}
    # Include near-collision and boundary cases in addition to the first 64 samples.
    probes=np.unique(np.r_[np.arange(64),gaps.argmin(),bottle_margins.argmin(),cup_margins.argmin(),
                   np.linalg.norm(bp[:,:2]-mid[:2],axis=1).argmin(),np.linalg.norm(hp[:,:2]-mid[:2],axis=1).argmin()])
    layout=dict(bottle_center=bp[0,:2],holder_center=hp[0,:2])
    bottle,cup=add_objects(scene,z,layout)
    add_water(scene,bottle.pose)
    balls=sorted((e for e in scene.entities if e.name.startswith("water_")),key=lambda e:int(e.name.split("_")[-1]))
    assert len(balls)==16
    def reset_body(obj,pose):
        obj.set_pose(pose)
        body=obj.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        body.set_linear_velocity([0,0,0])
        body.set_angular_velocity([0,0,0])
    view=[]
    drifts=[]
    collisions=[]
    for i in probes:
        robot.set_qpos(initial_q);robot.set_qvel(np.zeros_like(initial_q))
        pose=sapien.Pose(bp[i],bq[i])
        reset_body(bottle,pose)
        reset_body(cup,sapien.Pose(hp[i],hq[i]))
        for k,obj in enumerate(balls):
            offset=[((k%4)-1.5)*.010,((k//4)%2-.5)*.011,.012+(k//8)*.012]
            reset_body(obj,pose*sapien.Pose(offset))
        if i in (0,2,6):
            view.append(camera_image(scene,f"layout{i}",np.array([.91,-.57,.72]),[.17,-.055,.285],.86,(560,480)))
        pairs=set()
        for _ in range(120):
            scene.step()
            for contact in scene.physx_system.get_contacts():
                pair={o.entity.name for o in contact.bodies}
                if (pair & names and pair & {"desk","bottle","holder"}) or pair=={"bottle","holder"}:
                    if any(p.separation<=0 or np.linalg.norm(p.impulse)>1e-8 for p in contact.points):
                        pairs.add(tuple(sorted(pair)))
        drifts.append([float(np.linalg.norm(bottle.pose.p-bp[i])),float(np.linalg.norm(cup.pose.p-hp[i]))])
        if max(drifts[-1])>.005:
            print("DRIFT",int(i),np.round(bp[i],4),np.round(hp[i],4),np.round(bottle.pose.p,4),np.round(cup.pose.p,4),drifts[-1],flush=True)
        if pairs:collisions.append([int(i),sorted(pairs)])
    joined=Image.new("RGB",(view[0].width*len(view),view[0].height))
    for j,im in enumerate(view):joined.paste(im,(im.width*j,0))
    joined.save(ROOT/"home_full_table_preview.jpg",quality=92)
    data=dict(seed=SEED,samples=N,home_deg=[90,0,0,-90,0,-90,60],start_deg=np.rad2deg(q).round(5).tolist(),
              desk_center_m=center.tolist(),pad_midpoint_m=mid.tolist(),pad_to_board_center_xy_m=float(np.linalg.norm(mid[:2]-center)),
              file_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ("RM75_pour_water_desk.py","full_table_layout.py","assets/desk.glb")},
              min_object_edge_gap_m=float(gaps.min()), min_bottle_to_mesh_edge_m=float(bottle_margins.min()),min_cup_to_mesh_edge_m=float(cup_margins.min()),
              bottle_quadrants=quadrants(bp[:,:2]),cup_quadrants=quadrants(hp[:,:2]),bottle_xy_range_m=[bp[:,:2].min(0).tolist(),bp[:,:2].max(0).tolist()],
              cup_xy_range_m=[hp[:,:2].min(0).tolist(),hp[:,:2].max(0).tolist()],
              physics_cases=len(probes),physical_steps=120,physics_dt=1/240,contact_cases=collisions,
              max_bottle_cup_drift_m=np.max(drifts,axis=0).tolist(),cases_over_5mm=int((np.max(drifts,axis=1)>.005).sum()))
    print(json.dumps(data),flush=True)
    if "--settle-only" in sys.argv:
        assert not collisions and data["cases_over_5mm"]==0
        return
    # A transfer test of the previous scripted grasp direction. Keep every sampled case.
    ks=sapien.Scene()
    kin=Planner(robot_in_scene(ks,q))
    _,direction,jaw=kin.frame(c["PRACTICE_QPOS"])
    rows=[]
    for i in range(16):
        row=one_trial(c,kin,q,direction,jaw,np.r_[bp[i],bq[i]],np.r_[hp[i],hq[i]], spawn_z=float(bp[i,2]))
        rows.append(dict(sample=i,bottle_xy=bp[i,:2].tolist(),cup_xy=hp[i,:2].tolist(),**row))
    data["grasp_script"]=dict(n=len(rows),passed=sum(r["grasp_then_lift"] for r in rows),cases=rows)
    (ROOT/"home_full_table_check.json").write_text(json.dumps(data,indent=2))
    print("grasp",data["grasp_script"]["passed"],"/",len(rows),flush=True)
    assert not collisions and data["cases_over_5mm"]==0


if __name__=="__main__":
    with_mesh_paths(run)

