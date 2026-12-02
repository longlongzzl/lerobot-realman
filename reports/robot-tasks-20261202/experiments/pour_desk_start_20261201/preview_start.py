"""Render the nominal free-space reset with local SAPIEN and check the static desk mesh."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import sapien
from PIL import Image
from transforms3d.euler import euler2quat
from transforms3d.quaternions import mat2quat

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
ARCHIVE = PROJECT / "claude_runs_20261023"
ROBOT = PROJECT / "tmp/pusht_pair_migrate22/ms_assets/data/robots/RM75_gripper/RM75-B/urdf"
FILE = ROOT / "RM75_pour_water_desk.py"


def scene_definitions():
    # Load the same desk builder and layout used in the registered GPU environment.
    tree = ast.parse(FILE.read_text(encoding="utf-8"))
    names = {"HOME_RAISED_QPOS", "PRACTICE_QPOS", "START_QPOS", "DESK_CENTER", "DESK_YAW", "DESK_TOP_Z", "DEFAULT_LAYOUT"}
    tree.body = [x for x in tree.body if (isinstance(x, ast.Assign) and x.targets[0].id in names)
                 or (isinstance(x, ast.FunctionDef) and x.name in {"desk_pose","add_desk_geometry"})]
    ns = dict(sapien=sapien, euler2quat=euler2quat, math=math, ROOT=Path("."))
    exec(compile(tree, str(FILE), "exec"), ns)
    return ns


def robot_in_scene(scene, q):
    # The original 7001 kinematic chain plus its local mesh files.
    source = ARCHIVE / "broom_fix3/RM75-B_7001.urdf"
    tree = ET.parse(source)
    scratch = Path.cwd() / "urdf"
    scratch.mkdir(exist_ok=True)
    for m in tree.iter("mesh"):
        path = (ROBOT / m.attrib["filename"]).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        folder = scratch / path.parent.parent.name / path.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        # OBJ files can carry relative material/texture references.
        for source_mesh in (path.parent.iterdir() if path.suffix.lower()==".obj" else (path,)):
            dest = folder / source_mesh.name
            if source_mesh.is_file() and not dest.exists():
                os.link(source_mesh, dest)
        m.set("filename", (folder/path.name).relative_to(scratch).as_posix())
    robot_file = scratch / "preview.urdf"
    tree.write(robot_file, encoding="utf-8")
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    robot = loader.load(os.path.relpath(robot_file))
    root_pose = sapien.Pose(q=euler2quat(0, 0, np.pi/2))
    robot.set_root_pose(root_pose)
    targets = {f"joint_{i+1}": v for i,v in enumerate(q)}
    values = [targets.get(j.name,0.) for j in robot.active_joints]
    robot.set_qpos(values)
    for j, v in zip(robot.active_joints, values):
        j.set_drive_properties(2000,100)
        j.set_drive_target(v)
    for link in robot.links:
        link.disable_gravity = True
    return robot


def add_objects(scene, z, layout):
    b = scene.create_actor_builder()
    bottle_pos = [*layout["bottle_center"], z+.0006]
    b.initial_pose = sapien.Pose(bottle_pos)
    mat = sapien.physx.PhysxMaterial(.8,.8,0.)
    b.add_box_collision(half_size=[.0275,.025,.0015], pose=sapien.Pose([0,0,.0015]), material=mat)
    for mesh in sorted(Path("assets/bottle_collision").glob("*.obj")):
        b.add_convex_collision_from_file(str(mesh), material=mat)
    white = sapien.render.RenderMaterial(base_color=[.93,.93,.90,1],roughness=.45)
    b.add_visual_from_file("assets/bottle_open_visual.obj",scale=[.001]*3,material=white)
    b.set_mass_and_inertia(.15,sapien.Pose([0,0,.068]),[.0002775,.0002805,.000069])
    bottle = b.build("bottle")
    b = scene.create_actor_builder()
    holder_pos = [*layout["holder_center"],z+.0006]
    b.initial_pose = sapien.Pose(holder_pos)
    pose = sapien.Pose([0,0,.05951224],euler2quat(np.pi/2,0,0))
    scale = [.121001,.118932,.131089]
    b.add_multiple_convex_collisions_from_file("assets/holder.glb.coacd.ply",scale=scale,pose=pose,material=mat)
    b.add_visual_from_file("assets/holder.glb",scale=scale,pose=pose)
    holder = b.build("holder")
    return bottle, holder


def camera_image(scene, name, eye, target, fov, size):
    fwd = np.asarray(target)-eye
    fwd /= np.linalg.norm(fwd)
    left = np.cross([0,0,1.],fwd)
    left /= np.linalg.norm(left)
    camera = scene.add_camera(name, *size, fov, .01, 100.)
    camera.set_entity_pose(sapien.Pose(eye, mat2quat(np.column_stack([fwd,left,np.cross(fwd,left)]))))
    scene.update_render()
    camera.take_picture()
    pixels = (np.clip(camera.get_picture("Color")[...,:3],0,1)*255).astype(np.uint8)
    return Image.fromarray(pixels)


def render(practice=False):
    c = scene_definitions()
    layout = c["DEFAULT_LAYOUT"]
    sapien.physx.set_shape_config(contact_offset=.001,rest_offset=0)
    sapien.physx.set_body_config(solver_position_iterations=16,solver_velocity_iterations=4)
    scene = sapien.Scene()
    scene.set_timestep(1/240)
    b = scene.create_actor_builder()
    c["add_desk_geometry"](b,sapien.physx.PhysxMaterial(.6,.6,0.))
    desk = b.build_static("user_desk")
    z = c["DESK_TOP_Z"]
    heights = []
    for label in ("bottle","holder"):
        center = np.array(layout[label+"_center"])
        half = np.array(layout[label+"_half"])
        radius = .038 if label=="bottle" else .065
        for x in np.linspace(-1,1,7):
            for y in np.linspace(-1,1,7):
                pos = center+(half+radius)*[x,y]
                hit = scene.physx_system.raycast([*pos,.4],[0,0,-1],.5)
                assert hit is not None and hit.component.entity.name=="user_desk", (label,pos)
                heights.append(float(hit.position[2]))
    assert np.max(np.abs(np.array(heights)-z))<.002, (min(heights),max(heights))
    scene.add_ground(0, render_half_size=[2,2], render_material=sapien.render.RenderMaterial(base_color=[.49,.48,.45,1],roughness=.8))
    start_qpos = c["PRACTICE_QPOS"] if practice else c["START_QPOS"]
    prefix = "practice" if practice else "start"
    robot = robot_in_scene(scene,start_qpos)
    pad_links = [l for l in robot.links if l.name in ("left_pad","right_pad")]
    assert len(pad_links)==2
    midpoint = np.mean([l.entity.pose.p for l in pad_links],axis=0)
    bottle,holder = add_objects(scene,z,layout)
    scene.set_ambient_light([.55,.55,.55])
    scene.add_directional_light([.25,.4,-1],[1.4,1.4,1.4],shadow=True)
    cam=json.loads((ROOT/"std_camera_dr_v1.json").read_text())["base_camera_settings"]
    camera_image(scene,"task",np.array(cam["pos"]),cam["target"],cam["fov"],(640,640)).save(ROOT/f"{prefix}_task_camera.png")
    camera_image(scene,"overview",np.array([.99,.17,.64]),[.135,-.025,.230],.80,(960,680)).save(ROOT/f"{prefix}_overview.png")
    init = np.array([bottle.pose.p,holder.pose.p])
    robot_names = {l.name for l in robot.links}
    pairs = set()
    for _ in range(120):
        scene.step()
        for contact in scene.physx_system.get_contacts():
            names = {x.entity.name for x in contact.bodies}
            if names & robot_names and names & {"user_desk","bottle","holder"} and contact.points:
                pairs.add(tuple(sorted(names)))
    assert not pairs,pairs
    drift = np.linalg.norm(np.array([bottle.pose.p,holder.pose.p])-init,axis=-1)
    assert max(drift) < .003,drift
    history=json.loads((ARCHIVE/"pour/round22/evidence/out/baseline22.json").read_text())
    rows=[r for r in history["rows"] if r["mode"]=="policy"]
    old=np.concatenate([r["start"]["near_distance_m"] for r in rows])
    samples=np.concatenate([np.array(r["start"]["bottle_sample"])[:,:3] for r in rows])
    samples[:,2] = z + .0006
    distance=np.linalg.norm(samples+[0,0,.09]-midpoint,axis=1)
    assert len(distance)==256
    if practice:
        assert .08 < distance.min() <= distance.max() < .13
    else:
        assert distance.min()>.24
    receipt=dict(desk_source="generated_tasks/sweep_table_v1/assets/desk.glb",
                 desk_sha256=hashlib.sha256((ROOT/"assets/desk.glb").read_bytes()).hexdigest(),
                 qpos=start_qpos,pad_midpoint_m=midpoint.tolist(),old_near_start_range_m=[float(old.min()),float(old.max())],
                 same_bottle_samples=len(distance), new_start_range_m=[float(distance.min()),float(distance.max())],
                 desk_rays=len(heights),support_height_range_m=[min(heights),max(heights)],robot_object_contacts=sorted(pairs),
                 settled_steps=120,dt=1/240,bottle_holder_drift_m=drift.tolist(),
                 scope="Local SAPIEN CPU reset geometry, nominal objects, fixed arm drives. No policy or DR rollout.")
    (ROOT/("practice_check.json" if practice else "scene_check.json")).write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)


def with_mesh_paths(callback):
    # The Windows SAPIEN mesh loader requires an ASCII pathname. All temporary
    # native paths are hard links on the project drive.
    tmp = PROJECT.parent / "tmp"
    with TemporaryDirectory(prefix="pour_scene_",dir=tmp) as directory:
        stage = Path(directory).resolve()
        assert stage.parent == tmp.resolve()
        for source in (ROOT/"assets").rglob("*"):
            if source.is_file():
                dest = stage/source.relative_to(ROOT)
                dest.parent.mkdir(parents=True,exist_ok=True)
                os.link(source,dest)
        try:
            os.chdir(stage)
            callback()
        finally:
            os.chdir(ROOT)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--practice", action="store_true")
    args=parser.parse_args()
    with_mesh_paths(lambda: render(args.practice))
