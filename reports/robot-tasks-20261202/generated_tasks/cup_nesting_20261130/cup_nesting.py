"""CPU PhysX task and scripted RM75 commissioning runs for nesting two cups."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import sapien
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from build_assets import CUPS, surface_of_revolution


P = sapien.physx
SIM_HZ = 400
CONTROL_HZ = 20
DT = 1 / SIM_HZ
SOURCE = np.array([0.34, -0.08])
TARGET = np.array([0.34, 0.02])
ARM_NAMES = [f"joint_{i}" for i in range(1, 8)]
FINGER_LINKS = [f"gripper_{side}_Support_Link" for side in ("Left", "Right")]
FINGER_DRIVES = [f"gripper_{side}_1_Joint" for side in ("Left", "Right")]
RIM_Z = CUPS["large_cup"]["collision_mm"]["rim_z"] * 0.001
FLOOR_Z = CUPS["large_cup"]["collision_mm"]["floor_z"] * 0.001


def joint_transform(xyz, rpy):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    transform[:3, 3] = xyz
    return transform


class ArmKinematics:
    def __init__(self, urdf):
        joints = {joint.find("child").get("link"): joint for joint in ET.parse(urdf).getroot().findall("joint")}
        self.chain = []
        self.limits = np.empty((2, 7))
        link = "gripper_tcp"
        while link in joints:
            joint = joints[link]
            name = joint.get("name")
            origin = joint.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            index = ARM_NAMES.index(name) if name in ARM_NAMES else None
            axis = None
            if index is not None:
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                limit = joint.find("limit")
                self.limits[:, index] = [float(limit.get("lower")), float(limit.get("upper"))]
            self.chain.append((joint_transform(xyz, rpy), index, axis))
            link = joint.find("parent").get("link")
        self.chain.reverse()

    def fk(self, q):
        transform = np.eye(4)
        for origin, index, axis in self.chain:
            transform = transform @ origin
            if index is not None:
                transform[:3, :3] = transform[:3, :3] @ Rotation.from_rotvec(axis * q[index]).as_matrix()
        return transform

    def solve(self, position, orientation, start):
        start = np.clip(start, self.limits[0] + 1e-6, self.limits[1] - 1e-6)

        def residual(q):
            pose = self.fk(q)
            distance = pose[:3, 3] - position
            rotation = Rotation.from_matrix(orientation.T @ pose[:3, :3]).as_rotvec()
            return np.r_[distance, 0.12 * rotation, 0.0002 * (q - start)]

        result = least_squares(residual, start, bounds=tuple(self.limits), max_nfev=150)
        error = residual(result.x)
        return result.x, np.linalg.norm(error[:3]), np.linalg.norm(error[3:6]) / 0.12


def add_cup(scene, name, position, fixed=False):
    spec = CUPS[name]
    shape = {key: value * 0.001 for key, value in spec["collision_mm"].items()}
    actor = sapien.Entity()
    actor.name = name
    body = P.PhysxRigidStaticComponent() if fixed else P.PhysxRigidDynamicComponent()
    material = P.PhysxMaterial(0.48, 0.40, 0)

    def attach(vertices):
        contact = P.PhysxCollisionShapeConvexMesh(vertices, [1, 1, 1], material)
        contact.density = 1030
        contact.contact_offset = 0.001
        body.attach(contact)

    # Separate convex floor and wall wedges preserve the open cavity in PhysX.
    theta = np.linspace(0, 2 * np.pi, 33)
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    floor_z = shape["floor_z"]
    rim_z = shape["rim_z"]
    outer_at_floor = np.interp(floor_z, [0, rim_z], [shape["base_r"], shape["rim_r"]])
    attach(np.vstack((np.c_[circle[:-1] * shape["base_r"], np.zeros(32)],
                      np.c_[circle[:-1] * outer_at_floor, np.full(32, floor_z)])))
    for i in range(32):
        edge = circle[i:i + 2]
        section = ((shape["inner_floor_r"], floor_z), (outer_at_floor, floor_z),
                   (shape["inner_rim_r"], rim_z), (shape["rim_r"], rim_z))
        attach(np.vstack([np.c_[edge * radius, np.full(2, z)] for radius, z in section]))
    if not fixed:
        mesh = surface_of_revolution(spec["profile"]).apply_scale(0.001)
        body.mass = mesh.volume * 1030
        body.cmass_local_pose = sapien.Pose(mesh.center_mass)
        body.inertia = np.diag(mesh.moment_inertia) * 1030
        body.solver_position_iterations = 20
        body.solver_velocity_iterations = 4
    actor.add_component(body)
    actor.pose = sapien.Pose(position)
    scene.add_entity(actor)
    return actor, body


class CupScene:
    def __init__(self, source=SOURCE):
        self.scene = sapien.Scene([P.PhysxCpuSystem()])
        self.scene.timestep = DT
        self.small, self.small_body = add_cup(self.scene, "small_cup", [*source, 0.0005])
        self.large, _ = add_cup(self.scene, "large_cup", [*TARGET, 0], fixed=True)
        table = self.scene.create_actor_builder()
        table.add_box_collision(pose=sapien.Pose([0.47, 0, -0.025]), half_size=[0.31, 0.36, 0.025])
        table.build_static("table")
        self.robot_links = set()
        self.seated_steps = 0
        self.tick = 0

    def contacts(self):
        forces = defaultdict(float)
        for contact in self.scene.get_contacts():
            pair = tuple(sorted(body.entity.name for body in contact.bodies))
            force = sum(np.linalg.norm(point.impulse) for point in contact.points) / DT
            forces[pair] += force
        return forces

    def step(self):
        self.scene.step()
        self.tick += 1
        state = self.measure()
        self.seated_steps = self.seated_steps + 1 if state["seated"] else 0
        state["success"] = self.seated_steps >= SIM_HZ // 2
        return state

    def measure(self):
        forces = self.contacts()

        def pair(first, second):
            return forces[tuple(sorted((first, second)))]

        p, q = self.small.pose.p, self.small.pose.q
        up = Rotation.from_quat(q, scalar_first=True).as_matrix()[2, 2]
        depth = RIM_Z - p[2]
        hand = sum(pair(link, "small_cup") for link in self.robot_links)
        table = pair("table", "small_cup")
        support = pair("large_cup", "small_cup")
        speed = np.linalg.norm(self.small_body.linear_velocity)
        angular_speed = np.linalg.norm(self.small_body.angular_velocity)
        seated = (depth >= 0.020 and np.linalg.norm(p[:2] - TARGET) < 0.040 and up > 0.6
                  and support >= 0.025 and hand < 0.02 and table < 0.02
                  and speed < 0.01 and angular_speed < 0.30)
        return {"time_s": round(self.tick * DT, 4), "small_xyz_m": p.tolist(),
                "depth_mm": float(1000 * depth), "offset_mm": float(1000 * np.linalg.norm(p[:2] - TARGET)),
                "upright_cosine": float(up), "support_n": float(support), "hand_n": float(hand),
                "table_n": float(table), "small_speed_m_s": float(speed), "seated": bool(seated),
                "finger_contact_n": [float(pair(link, "small_cup")) for link in FINGER_LINKS],
                "robot_cup_n": float(sum(pair(link, "large_cup") for link in self.robot_links)),
                "robot_table_n": float(sum(pair(link, "table") for link in self.robot_links))}


def load_robot(task, urdf, close_force_limit):
    loader = task.scene.create_urdf_loader()
    builder = loader.load_file_as_articulation_builder(str(urdf))
    for link in builder.link_builders:
        link.visual_records.clear()
    robot = builder.build(fix_root_link=True)
    robot.solver_position_iterations = 32
    robot.solver_velocity_iterations = 4
    links = {link.name: link for link in robot.links}
    task.robot_links = set(links)
    for side in ("Right", "Left"):
        linkage = task.scene.create_drive(
            links[f"gripper_{side}_2_Link"], sapien.Pose([0.0404, 0.0375, 0]),
            links[f"gripper_{side}_Support_Link"], sapien.Pose([-0.0141, 0.0170, 0]),
        )
        for axis in "xyz":
            getattr(linkage, f"set_limit_{axis}")(0, 0)
    no_self_contact = {"gripper_base_link", "gripper_base", "flange_spacer_8mm", "link_6", "link_7",
                       *FINGER_LINKS, "left_pad", "right_pad",
                       *(f"gripper_{side}_{i}_Link" for side in ("Left", "Right") for i in (1, 2))}
    pad_material = P.PhysxMaterial(2, 2, 0)
    for name, link in links.items():
        # ManiSkill BaseAgent compensates passive gravity this way by default.
        link.disable_gravity = True
        for collider in link.collision_shapes:
            if name in no_self_contact:
                groups = collider.get_collision_groups()
                groups[2] |= 1 << 31
                collider.set_collision_groups(groups)
            if name in FINGER_LINKS:
                collider.physical_material = pad_material
    joints = {joint.name: joint for joint in robot.active_joints}
    for name in ARM_NAMES:
        joints[name].set_drive_property(1000, 100, 20)
        joints[name].friction = 0.1
    for name in FINGER_DRIVES:
        joints[name].set_drive_property(1000, 100, close_force_limit)
        joints[name].friction = 1
    return robot, links, joints


def plan_path(kinematics, source, target, pad_offset, pick_height):
    segments = [("above_source", source, 0.135, 0.6, 0), ("approach", source, pick_height, 1.8, 0),
                ("close", source, pick_height, 1.0, 0.91), ("lift", source, 0.120, 1.6, 0.91),
                ("carry", target, 0.120, 1.7, 0.91),
                ("insert", target, pick_height + FLOOR_Z + 0.002, 1.7, 0.91),
                ("release", target, pick_height + FLOOR_Z + 0.002, 0.7, 0),
                ("withdraw", target, 0.140, 1.5, 0), ("settle", target, 0.140, 0.7, 0)]
    for yaw in (90, -90, 0, 180):
        orientation = Rotation.from_euler("ZX", [yaw, 180], degrees=True).as_matrix()
        seed = np.array([math.atan2(source[1], source[0]), 0.45, 0, -1.45, 0, -1.1, 0])
        planned = []
        last_xyz = None
        previous_grip = 0
        for name, xy, z, duration, grip in segments:
            xyz = np.r_[xy, z] - orientation @ pad_offset
            if last_xyz is None:
                last_xyz = xyz
            points = []
            for fraction in np.linspace(0, 1, max(2, math.ceil(duration * 12) + 1))[1:]:
                blend = fraction * fraction * (3 - 2 * fraction)
                seed, pos_error, rot_error = kinematics.solve(last_xyz + blend * (xyz - last_xyz), orientation, seed)
                if pos_error > 0.001 or rot_error > 0.018:
                    break
                points.append((seed.copy(), previous_grip + blend * (grip - previous_grip)))
            else:
                planned.append((name, duration, points))
                previous_grip = grip
                last_xyz = xyz
                continue
            break
        if len(planned) == len(segments):
            return planned, yaw
    raise RuntimeError("No downward pose could follow the complete scripted path")


def run_robot(urdf, kinematics, source, target, pick_height, close_force_limit):
    task = CupScene(source)
    robot, links, joints = load_robot(task, urdf, close_force_limit)
    tcp = links["gripper_tcp"]
    tcp_inverse = tcp.entity.pose.inv()
    pad_offset = np.mean([(tcp_inverse * links[f"{side}_pad"].entity.pose).p
                          for side in ("left", "right")], axis=0)
    planned, yaw = plan_path(kinematics, source, target, pad_offset, pick_height)
    q = robot.qpos.copy()
    joint_indices = {joint.name: i for i, joint in enumerate(robot.active_joints)}
    arm_indices = [joint_indices[name] for name in ARM_NAMES]
    q[arm_indices] = planned[0][2][0][0]
    robot.set_qpos(q)
    robot.set_qvel(np.zeros_like(q))
    native_fk_error = np.linalg.norm(kinematics.fk(q[arm_indices])[:3, 3] - tcp.entity.pose.p)
    if native_fk_error > 0.0001:
        raise RuntimeError(f"URDF planning and native FK differ by {1000 * native_fk_error:.2f} mm")
    history = []
    phases = {}
    current_arm = q[arm_indices]
    current_grip = 0
    longest_lift = lift_steps = 0
    for name, duration, points in planned:
        samples = []
        substeps = max(1, round(duration * SIM_HZ / len(points)))
        for next_arm, next_grip in points:
            for step in range(1, substeps + 1):
                fraction = step / substeps
                if task.tick % (SIM_HZ // CONTROL_HZ) == 0:
                    for joint, target_q in zip(ARM_NAMES, current_arm + fraction * (next_arm - current_arm)):
                        joints[joint].set_drive_target(float(target_q))
                    for joint in FINGER_DRIVES:
                        joints[joint].set_drive_target(float(current_grip + fraction * (next_grip - current_grip)))
                sample = task.step()
                if min(sample["finger_contact_n"]) >= 0.05 and sample["small_xyz_m"][2] >= 0.040:
                    lift_steps += 1
                    longest_lift = max(lift_steps, longest_lift)
                else:
                    lift_steps = 0
                samples.append(sample)
                if task.tick % (SIM_HZ // CONTROL_HZ) == 0:
                    history.append({"phase": name, **sample})
            current_arm, current_grip = next_arm, next_grip
        phases[name] = {"end": samples[-1], "bilateral_steps": sum(min(v["finger_contact_n"]) >= 0.05 for v in samples),
                        "peak_robot_cup_n": max(v["robot_cup_n"] for v in samples),
                        "peak_robot_table_n": max(v["robot_table_n"] for v in samples),
                        "arm_error_rad": float(np.max(np.abs(current_arm - robot.qpos[arm_indices]))),
                        "pad_xyz_m": [links[f"{side}_pad"].entity.pose.p.tolist() for side in ("left", "right")],
                        "gripper_q_rad": [float(robot.qpos[joint_indices[name]]) for name in FINGER_DRIVES]}
    max_fixture_force = max(phase["peak_robot_cup_n"] for phase in phases.values())
    max_table_force = max(phase["peak_robot_table_n"] for phase in phases.values())
    nested = bool(longest_lift >= SIM_HZ // 4 and phases["settle"]["end"]["success"])
    return {"source_xy_m": source.tolist(), "commanded_target_xy_m": target.tolist(), "yaw_deg": yaw,
            "pick_height_mm": pick_height * 1000, "continuous_bilateral_lift_s": longest_lift / SIM_HZ,
            "nested": nested, "peak_robot_cup_n": max_fixture_force, "peak_robot_table_n": max_table_force,
            "success": nested and max(max_fixture_force, max_table_force) < 0.10,
            "phases": phases, "samples_20_hz": history}


def terminal_controls():
    cases = {"centered": (0, 0, 0), "offset_17_mm": (0.017, 0, 0),
             "tilted_12_deg": (0.010, 0, 12), "outside_on_table": (0.090, 0, 0)}
    results = {}
    for name, (x, y, tilt) in cases.items():
        scene = CupScene()
        q = Rotation.from_euler("y", tilt, degrees=True).as_quat(scalar_first=True)
        z = 0.06 if name != "outside_on_table" else 0.001
        scene.small.pose = sapien.Pose([*(TARGET + [x, y]), z], q)
        for _ in range(SIM_HZ * 2):
            end = scene.step()
        results[name] = end
    return results


def physics_urdf(original, alias_dir, destination):
    """Provide ASCII collision paths to the Windows PhysX mesh loader."""
    tree = ET.parse(original)
    for link in tree.getroot().findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
        for mesh in link.findall("collision/geometry/mesh"):
            source = (original.parent / mesh.get("filename")).resolve(strict=True)
            alias = (alias_dir / source.name).resolve(strict=True)
            if hashlib.sha256(alias.read_bytes()).digest() != hashlib.sha256(source.read_bytes()).digest():
                raise ValueError(f"Collision mesh alias does not match {source.name}")
            mesh.set("filename", alias.as_posix())
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--mesh-alias", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offsets-mm", type=float, nargs="+", default=[0, 10, -10, 15, -15])
    parser.add_argument("--offset-axis", choices="xy", default="x")
    parser.add_argument("--source-jitter-mm", type=float, default=8)
    parser.add_argument("--pick-height-mm", type=float, default=52)
    parser.add_argument("--close-force-limit", type=float, default=0.4)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not 0 < args.close_force_limit <= 5 or args.source_jitter_mm < 0:
        parser.error("close force limit must be in (0, 5] and source jitter must be nonnegative")
    report = {"backend": f"SAPIEN {sapien.__version__} CPU PhysX", "simulation_hz": SIM_HZ,
              "control_hz": CONTROL_HZ, "close_force_limit_nm": args.close_force_limit,
              "terminal_controls": terminal_controls(), "scripted_robot_rollouts": []}
    print({name: row["success"] for name, row in report["terminal_controls"].items()}, flush=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.urdf:
        urdf = args.urdf.resolve(strict=True)
        report["urdf_sha256"] = hashlib.sha256(urdf.read_bytes()).hexdigest()
        kinematics = ArmKinematics(urdf)
        rng = np.random.default_rng(1130)
        direction = np.eye(2)["xy".index(args.offset_axis)]
        with tempfile.TemporaryDirectory(dir=args.out.resolve().parent) as scratch:
            model = physics_urdf(urdf, args.mesh_alias, Path(scratch) / "rm75_cpu.urdf") if args.mesh_alias else urdf
            for index, offset in enumerate(args.offsets_mm):
                source = SOURCE.copy() if index == 0 else SOURCE + rng.uniform(-1, 1, 2) * args.source_jitter_mm * 0.001
                goal = TARGET + direction * (offset * 0.001)
                trial = run_robot(model, kinematics, source, goal, args.pick_height_mm * 0.001, args.close_force_limit)
                trial["commanded_offset_mm"] = offset
                trial["offset_axis"] = args.offset_axis
                report["scripted_robot_rollouts"].append(trial)
                args.out.write_text(json.dumps(report, indent=2) + "\n")
                end = trial["phases"]["settle"]["end"]
                print(f"offset {offset:+g}mm | lift {trial['continuous_bilateral_lift_s']:.2f}s | "
                      f"final depth {end['depth_mm']:.1f}mm | cup contact {trial['peak_robot_cup_n']:.2f}N | "
                      f"success {trial['success']}", flush=True)


if __name__ == "__main__":
    main()
