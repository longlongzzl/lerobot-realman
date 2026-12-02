"""RM75 remote-control return, with a motor-driven rigid-body rollout."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import sapien
from scipy.spatial.transform import Rotation

PROJECT = Path(r'D:\codex_project\机器人')
URDF = (PROJECT/'tmp/pusht_pair_migrate22/ms_assets/data/robots/RM75_gripper/RM75-B/urdf/RM75-B.urdf')
ALIASES = Path(r'D:\codex_project\home_physx_mesh_alias_20261124')
sys.path.insert(0, str(PROJECT/'generated_tasks/cup_nesting_20261130'))
from cup_nesting import ArmKinematics, ARM_NAMES, FINGER_DRIVES, FINGER_LINKS, load_robot, physics_urdf

P = sapien.physx
HZ = 400
LENGTH, WIDTH, THICKNESS = .125, .042, .024
TOP_Z, FLOOR_Z = .036, .004
SOURCE = np.array([.361, -.121])
HOLDER = np.array([.509, .062])
GRIP_X = .028
BOTTOM_HALF = np.array([.022, .029])
MOUTH_HALF = np.array([.029, .039])
OUTER_HALF = np.array([.036, .047])
TURN = -90
YAW = 0
FLAT_POSE = Rotation.from_euler('z',YAW,degrees=True)
LONG_AXIS, WIDTH_AXIS, _ = FLAT_POSE.as_matrix().T
VIDEO_FPS = 25


def smooth(s):
    return s*s*(3-2*s)


def material(color, roughness=.55, metallic=0.):
    return sapien.render.RenderMaterial(base_color=(*color, 1), roughness=roughness, metallic=metallic)


def rectangular_loop(half, radius, z):
    corners = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    return np.array([(x*(half[0]-radius)+radius*np.cos(t), y*(half[1]-radius)+radius*np.sin(t), z)
                     for index, (x, y) in enumerate(corners)
                     for t in np.linspace(index*np.pi/2, (index+1)*np.pi/2, 7)])


def remote_vertices():
    limits = np.array([LENGTH, WIDTH])/2
    half = THICKNESS/2
    return np.vstack([rectangular_loop(limits-bevel, .007-bevel, z)
                      for z, bevel in ((-half, .0015),(-half+.0015, 0),(half-.0015, 0),(half, .0015))])


def visual_hull(builder, vertices, color):
    from scipy.spatial import ConvexHull
    triangles = ConvexHull(vertices)
    faces = triangles.simplices.copy()
    normals = np.cross(vertices[faces[:, 1]]-vertices[faces[:, 0]], vertices[faces[:, 2]]-vertices[faces[:, 0]])
    reverse = (normals*triangles.equations[:, :3]).sum(axis=1) < 0
    faces[reverse] = faces[reverse][:, [0,2,1]]
    averaged = np.zeros_like(vertices)
    normals[reverse] *= -1
    for i in (0,1,2):
        np.add.at(averaged, faces[:, i], normals)
    averaged /= np.linalg.norm(averaged, axis=1).clip(min=1e-9)[:, None]
    shape = sapien.render.RenderShapeTriangleMesh(
        vertices.astype(np.float32), faces.astype(np.uint32), averaged.astype(np.float32),
        np.zeros((len(vertices), 2), dtype=np.float32), color)
    builder.attach(shape)


def add_box(actor, name, center, half, *, color=None, collision=True):
    builder = actor.create_actor_builder()
    if collision:
        builder.add_box_collision(pose=sapien.Pose(center), half_size=half)
    if color is not None:
        builder.add_box_visual(pose=sapien.Pose(center), half_size=half, material=color)
    return builder.build_static(name)


def rbody(scene, name, vertices, physmat, visual=None, dynamic=False, center=(0.,0.,0.), decorate=None):
    entity = sapien.Entity()
    entity.name = name
    body = P.PhysxRigidDynamicComponent() if dynamic else P.PhysxRigidStaticComponent()
    for mesh in vertices:
        shape = P.PhysxCollisionShapeConvexMesh(mesh, [1,1,1], physmat)
        shape.contact_offset = .00075
        body.attach(shape)
    entity.add_component(body)
    if visual is not None:
        render = sapien.render.RenderBodyComponent()
        for mesh in vertices:
            visual_hull(render, mesh, visual)
        if decorate:
            decorate(render)
        entity.add_component(render)
    entity.pose = sapien.Pose(center)
    scene.add_entity(entity)
    return entity, body


def wall_pieces():
    def rings(inner, z):
        return np.array([[x*inner[0], y*inner[1], z] for x,y in ((-1,-1), (1,-1), (1,1), (-1,1))])
    solids = []
    bottom_inner, bottom_outer = rings(BOTTOM_HALF,FLOOR_Z), rings(OUTER_HALF,FLOOR_Z)
    for i in range(4):
        pair = [i, (i+1)%4]
        z = TOP_Z-.005 if i == 1 else TOP_Z
        top_inner, top_outer = rings(MOUTH_HALF,z), rings(OUTER_HALF,z)
        solids.append(np.vstack([r[pair] for r in (bottom_inner,bottom_outer,top_inner,top_outer)]))
    floor = np.vstack((rings(OUTER_HALF, 0.),rings(OUTER_HALF, FLOOR_Z)))
    return [floor, *solids]


def decorator(render):
    button = material((.28,.31,.34),.58)
    ivory = material((.67,.73,.72),.60)
    coral = material((.79,.23,.13),.48)
    gold = material((.35,.47,.46),.53)
    def pips(x, y, radius, color, height=.0016):
        # SAPIEN's native cylinder points along local X.
        part = sapien.render.RenderShapeCylinder(radius, height/2, color)
        part.local_pose = sapien.Pose([x,y,THICKNESS/2 + height/2-.0002],
                                      Rotation.from_euler('y',-90,degrees=True).as_quat(scalar_first=True))
        render.attach(part)
    pips(.047,-.011,.0042,coral)
    pips(.047,.011,.0034,ivory)
    pips(.021,0,.013,button)
    pips(.021,0,.006,ivory,.0022)
    for x in (-.002,-.014,-.026,-.038):
        for y in (-.011,0,.011):
            pips(x,y,.0033, gold if x == -.038 else ivory)
    for x in (-.049,-.054):
        pips(x,0,.0012,button)


class RemoteScene:
    def __init__(self, visuals, source=SOURCE, holder=HOLDER):
        self.scene = sapien.Scene() if visuals else sapien.Scene([P.PhysxCpuSystem()])
        self.scene.timestep = 1/HZ
        self.robot_links = set()
        self.holder = holder
        self.tick = 0
        body_color = material((.065,.087,.104), .51) if visuals else None
        dock_color = material((.105,.39,.37),.74) if visuals else None
        desk_color = material((.58,.43,.32),.81) if visuals else None
        self.remote, self.body = rbody(self.scene,'remote',[remote_vertices()],
              P.PhysxMaterial(.76,.65,0), body_color, True, [*source,THICKNESS/2+.0004],
              decorate=decorator if visuals else None)
        self.remote.pose = sapien.Pose(self.remote.pose.p, FLAT_POSE.as_quat(scalar_first=True))
        self.body.mass = .074
        self.body.cmass_local_pose = sapien.Pose()
        self.body.inertia = .074/12 * np.array([WIDTH**2+THICKNESS**2,LENGTH**2+THICKNESS**2,LENGTH**2+WIDTH**2])
        self.body.solver_position_iterations = 32
        self.body.solver_velocity_iterations = 6
        dock, _ = rbody(self.scene,'dock',wall_pieces(),P.PhysxMaterial(.56,.48,0),dock_color,center=[*holder,0])
        dock.pose = sapien.Pose(dock.pose.p,FLAT_POSE.as_quat(scalar_first=True))
        add_box(self.scene,'table',[.27,0,-.026],[.51,.50,.026],color=desk_color)
        if visuals:
            add_box(self.scene,'floor',[0,0,-.11],[3,3,.012],color=material((.21,.24,.245),.96),collision=False)
            self.scene.set_ambient_light([.44,.44,.42])
            self.scene.add_directional_light([-.5,.65,-1.],[1.7,1.60,1.46],shadow=True,
                                             shadow_scale=.9, shadow_map_size=2048)
            self.scene.add_directional_light([.7,-.18,-.65],[.52,.61,.70])

    def measure(self):
        forces = defaultdict(float)
        for c in self.scene.get_contacts():
            pair = tuple(sorted(b.entity.name for b in c.bodies))
            forces[pair] += HZ*sum(np.linalg.norm(p.impulse) for p in c.points)
        def f(a,b):
            return forces[tuple(sorted((a,b)))]
        p, q = self.remote.pose.p, self.remote.pose.q
        direction = Rotation.from_quat(q,scalar_first=True).as_matrix()[:,0]
        down = -direction
        lower = p + .5*LENGTH*down
        depth = TOP_Z-lower[2]
        support = f('dock','remote')
        hand = sum(f(name,'remote') for name in self.robot_links)
        in_dock = FLAT_POSE.inv().apply([*(lower[:2]-self.holder),0])[:2]
        inside = bool(np.all(np.abs(in_dock)<MOUTH_HALF))
        speed = float(np.linalg.norm(self.body.linear_velocity))
        omega = float(np.linalg.norm(self.body.angular_velocity))
        contact = [float(f(name,'remote')) for name in FINGER_LINKS]
        seated = (inside and depth>.023 and -down[2]>.82 and support>.04 and hand<.025
                  and f('table','remote')<.025 and speed<.02 and omega<.35)
        return dict(p=p.tolist(),lower=lower.tolist(),depth_mm=float(depth*1000),dot_down=float(-down[2]),
                    grasp=contact,support=float(support),hand=float(hand),seated=bool(seated),
                    speed=speed,omega=omega,
                    robot_table=float(sum(f(name,'table') for name in self.robot_links)),
                    robot_dock=float(sum(f(name,'dock') for name in self.robot_links)))


def attach_arm_visuals(links):
    white = material((.72,.75,.75),.37,.15)
    graphite = material((.14,.165,.17),.54,.15)
    for name, link in links.items():
        if name == 'base_link' or name in ARM_NAMES or name.startswith('link_'):
            path = ALIASES/(name+'.dae')
            color = white
        elif name == 'gripper_base_link':
            path = ALIASES/'base_link.STL'
            color = graphite
        elif name.startswith('gripper_') and name.endswith('_Link'):
            path = ALIASES/(name.removeprefix('gripper_')+'.STL')
            color = graphite
        else:
            continue
        assert path.is_file(), path
        render = sapien.render.RenderBodyComponent()
        render.attach(sapien.render.RenderShapeTriangleMesh(str(path), np.ones(3,dtype=np.float32),color))
        link.entity.add_component(render)


def plan(kin, pad_mid, pad_width, source, holder, grasp_z, close):
    grip_xy = source + GRIP_X*LONG_AXIS[:2]
    hand_center = holder - (grasp_z - THICKNESS/2)*LONG_AXIS[:2]
    at_source = np.r_[grip_xy,grasp_z]
    above_source = np.r_[grip_xy,.139]
    lifted = np.r_[grip_xy,.171]
    inserted = np.r_[hand_center,FLOOR_Z + LENGTH/2 + GRIP_X + .004]
    above_dock = inserted + [0,0,.066]
    seeds = [np.array([-.58,1.12,-1.46,-1.50,-1.12,-1.70,-1.12]),
             np.array([-.98,.80,-.43,-2.03,-1.14,-1.91,-.59]),
             np.array([-2.156,-1.619,-.527,-2.333,-2.313,-1.665,1.982]),
             np.array([-.32,.45,0,-1.45,0,-1.1,0])]
    rng = np.random.default_rng(493)
    seeds += list(rng.uniform(.90*kin.limits[0],.90*kin.limits[1],size=(25,7)))

    def section(start, end, orientation, seed, count=18):
        result = []
        for progress in np.linspace(0,1,count):
            s = smooth(progress)
            current,e,r = kin.solve((1-s)*start+s*end-orientation@pad_mid,orientation,seed)
            if e>.0012 or r>.020 or (result and np.max(np.abs(current-seed))>.28):
                return None
            result.append(current)
            seed=current
        return result

    for yaw in (YAW,YAW+180):
        down = Rotation.from_euler('ZX',[yaw,180],degrees=True).as_matrix()
        up = Rotation.from_rotvec(WIDTH_AXIS*math.radians(TURN)).as_matrix()@down
        assert abs(np.dot(down@pad_width,WIDTH_AXIS))>.99
        source_paths,dock_paths=[],[]
        for seed in seeds:
            lift_back = section(lifted,at_source,down,seed)
            if lift_back and all(np.linalg.norm(lift_back[0]-pair[0][0])>.30 for pair in source_paths):
                rise_back=section(at_source,above_source,down,lift_back[-1])
                if rise_back:
                    source_paths.append((lift_back,rise_back))
            insert_back = section(inserted,above_dock,up,seed)
            if insert_back and all(np.linalg.norm(insert_back[0]-path[0])>.30 for path in dock_paths):
                dock_paths.append(insert_back)
            if len(source_paths)>=6 and len(dock_paths)>=5:
                break
        print('IK source/dock paths',yaw,len(source_paths),len(dock_paths),flush=True)
        best=None
        start_object_rotation = FLAT_POSE.as_matrix()
        rel_axes = down.T @ start_object_rotation
        rel_center = down.T @ (-GRIP_X*LONG_AXIS + [0,0,THICKNESS/2-grasp_z])
        for (lift_back,rise_back) in source_paths:
            for dock_path in dock_paths:
                start,end = lift_back[0],dock_path[-1]
                angles = [(1-smooth(t))*start+smooth(t)*end for t in np.linspace(0,1,45)]
                clearance = []
                for q in angles:
                    fk = kin.fk(q)
                    axes = fk[:3,:3]@rel_axes
                    center=fk[:3,3]+fk[:3,:3]@(pad_mid+rel_center)
                    extents=np.abs(axes[2])@np.array([LENGTH,WIDTH,THICKNESS])/2
                    clearance.append(center[2]-extents)
                if min(clearance)<.051:
                    continue
                swing=np.linalg.norm(end-start)
                if best is None or swing<best[0]:
                    best=(swing,lift_back,rise_back,dock_path,angles)
        if best:
            _,lift_back,rise_back,dock_path,angles=best
            def same(arms,g):
                return [(q,g) for q in arms]
            return [
                ('ready',.44,same([rise_back[-1]],0)),
                ('approach',1.28,same(rise_back[::-1],0)),
                ('grasp',.70,[(lift_back[-1],smooth(s)*close) for s in np.linspace(0,1,12)]),
                ('lift',1.05,same(lift_back[::-1],close)),
                ('turn',2.30,same(angles,close)),
                ('insert',1.16,same(dock_path[::-1],close)),
                ('release',.70,[(dock_path[0],(1-smooth(s))*close) for s in np.linspace(0,1,12)]),
                ('withdraw',1.05,same(dock_path,0)),
                ('hold',1.50,same([dock_path[-1]],0)),
            ],yaw
    raise RuntimeError('No continuous path with sufficient remote-to-table clearance')


def run(out, *, video, grasp_z, force, close, target_offset=0., source_offset=0.):
    alias_urdf = physics_urdf(URDF,ALIASES,out.parent/'rm75_remote_demo.urdf')
    source = SOURCE + [0,source_offset]
    dock = HOLDER.copy()
    task = RemoteScene(video,source,dock)
    robot, links, joints = load_robot(task,alias_urdf,force)
    robot.set_qpos(robot.qpos.copy())
    for _ in range(3):
        task.scene.step()
    inverse = links['gripper_tcp'].entity.pose.inv()
    pads = [(inverse*links[f'{side}_pad'].entity.pose).p for side in ('left','right')]
    midpoint = np.mean(pads,axis=0)
    assert np.linalg.norm(pads[1]-pads[0]) > .025
    width = (pads[1]-pads[0])/np.linalg.norm(pads[1]-pads[0])
    points,yaw = plan(ArmKinematics(URDF),midpoint,width,source,dock+[target_offset,0],grasp_z,close)
    if video:
        attach_arm_visuals(links)
        from render_remote_demo import Record
        record = Record(task.scene, out.with_suffix('.mp4'), dock, source)
    all_joints = {j.name:k for k,j in enumerate(robot.active_joints)}
    arm_indices = [all_joints[name] for name in ARM_NAMES]
    q = robot.qpos.copy()
    q[arm_indices] = points[0][2][0][0]
    robot.set_qpos(q)
    robot.set_qvel(np.zeros_like(q))
    previous_arm = q[arm_indices]
    previous_grip = 0.
    lift_ticks = stable = max_lift = max_stable = 0
    phases = {}
    for name, duration, seq in points:
        samples = []
        total_ticks = int(round(duration*HZ))
        for i in range(total_ticks):
            if i % (HZ//50)==0:
                span = (i+1)/total_ticks*len(seq)
                index = min(int(span),len(seq)-1)
                lower_arm,lower_grip = seq[index-1] if index else (previous_arm,previous_grip)
                next_arm,next_grip = seq[index]
                ratio = span-index
                for joint, value in zip(ARM_NAMES,lower_arm + ratio*(next_arm-lower_arm)):
                    joints[joint].set_drive_target(float(value))
                for joint in FINGER_DRIVES:
                    joints[joint].set_drive_target(float(lower_grip+ratio*(next_grip-lower_grip)))
            task.scene.step()
            task.tick += 1
            if i % 4 == 0 or i==total_ticks-1:
                stats = task.measure()
                samples.append(stats)
                elapsed = 4
                lift_ticks = lift_ticks+elapsed if min(stats['grasp'])>.045 and stats['p'][2]>.075 else 0
                stable = stable+elapsed if stats['seated'] else 0
                max_lift,max_stable = max(max_lift,lift_ticks),max(max_stable,stable)
            if video and task.tick % (HZ//VIDEO_FPS)==0:
                record.frame(name,task.tick/HZ)
        previous_arm,previous_grip = seq[-1]
        phases[name]=dict(end=samples[-1],bilateral_samples=sum(min(x['grasp'])>.045 for x in samples),
                          peak_table_n=max(x['robot_table'] for x in samples),peak_dock_n=max(x['robot_dock'] for x in samples),
                          gripper=[float(robot.qpos[all_joints[j]]) for j in FINGER_DRIVES],
                          pad_p=[links[f'{s}_pad'].entity.pose.p.tolist() for s in ('left','right')])
        print(name, json.dumps(phases[name]), flush=True)
    if video:
        record.close()
    result=dict(success=max_lift>=HZ//4 and max_stable>=HZ//2 and phases['hold']['end']['seated'],
                phases=phases,rollout='RM75 scripted joint drives, CPU PhysX; object never repositioned after reset',
                stable_seconds=max_stable/HZ,bilateral_lift_seconds=max_lift/HZ, yaw=yaw,grasp_z=grasp_z,
                force=force, target_offset_mm=1000*target_offset)
    out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='phases'}),flush=True)
    if not result['success']:
        raise SystemExit(2)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--video',action='store_true')
    cli.add_argument('--grasp-z',type=float,default=.032)
    cli.add_argument('--force',type=float,default=.75)
    cli.add_argument('--close',type=float,default=.91)
    cli.add_argument('--target-offset',type=float,default=0.)
    cli.add_argument('--source-offset',type=float,default=0.)
    options=cli.parse_args()
    run(options.out, video=options.video, grasp_z=options.grasp_z, force=options.force,
        close=options.close,target_offset=options.target_offset,source_offset=options.source_offset)
