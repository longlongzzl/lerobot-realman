"""Generate a handle with two opposing finger pockets from the original print STL."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


ORIGINAL_SHA256 = "e234bb635b090f82149ac000795b915e37709833905b0b8137ba281ecb14a857"
HANDLE_WIDTH = 30.0
HANDLE_HEIGHT = 18.0
# Print x = assembly x + 117.5 mm. Printing flips the assembly y and z axes.
OLD_GRIP_CENTER_PRINT_X = -40.0
STRAIGHT_GRIP_X = (-60.5, -10.5)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slot_profile(seat, mouth, depth, lead, radius):
    """Convex XY profile of a single cutter. d=0 is the original side face."""
    angle = np.linspace(0, np.pi / 2, 13)
    fillet = np.column_stack((seat/2 - radius + radius * np.cos(angle),
                              depth - radius + radius * np.sin(angle)))
    right = np.vstack(([mouth/2, -1], [mouth/2, 0], [seat/2, lead], fillet))
    left = right[::-1] * [-1, 1]
    return np.vstack((right, left))


def extruded_cutter(profile, center, side):
    xy = profile * [1, -side] + [center, side * HANDLE_WIDTH/2]
    area = np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1))
    if area < 0:
        xy = xy[::-1]
    count = len(xy)
    vertices = np.vstack((np.column_stack((xy, np.full(count, -1.))),
                          np.column_stack((xy, np.full(count, HANDLE_HEIGHT + 1)))))
    faces = []
    for i in range(1, count - 1):
        faces.extend(((0, i+1, i), (count, count+i, count+i+1)))
    for i in range(count):
        j = (i+1) % count
        faces.extend(((i, j, j+count), (i, j+count, i+count)))
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=True)


def solid_components(mesh):
    parents = list(range(len(mesh.vertices)))

    def root(vertex):
        while parents[vertex] != vertex:
            parents[vertex] = parents[parents[vertex]]
            vertex = parents[vertex]
        return vertex

    for a, b in mesh.edges_unique:
        parents[root(int(b))] = root(int(a))
    return len({root(int(vertex)) for vertex in np.unique(mesh.faces)})


def volume(mesh):
    return 0.0 if mesh.is_empty else float(mesh.volume)


def validate_mesh(mesh, original):
    if not mesh.is_volume or solid_components(mesh) != 1:
        raise ValueError("Output STL must be one watertight outward-facing solid")
    if not np.allclose(mesh.bounds, original.bounds, atol=1e-5):
        raise ValueError("Output STL changed the original print envelope")
    if mesh.volume >= original.volume:
        raise ValueError("The pockets must remove material")


def make_handle(args):
    if digest(args.base_stl) != ORIGINAL_SHA256:
        raise ValueError("Use the archived original 02_handle_PRINT_mm.stl from glue_mount_v2")
    if not (0 < args.lead < args.depth - args.radius and 0 < args.radius < args.depth):
        raise ValueError("Set positive lead and fillet dimensions within the pocket depth")
    if not (args.mouth >= args.seat > 2*args.radius and 0 < args.depth <= 4):
        raise ValueError("Check the pocket sizes and retain at least 22 mm of handle core")
    mouth_min = args.center_x - args.mouth/2
    mouth_max = args.center_x + args.mouth/2
    if not STRAIGHT_GRIP_X[0] + 4 <= mouth_min < mouth_max <= STRAIGHT_GRIP_X[1] - 4:
        raise ValueError("Leave at least 4 mm of straight shoulder at each end of the pocket")
    original = trimesh.load_mesh(args.base_stl)
    profile = slot_profile(args.seat, args.mouth, args.depth, args.lead, args.radius)
    cutters = [extruded_cutter(profile, args.center_x, side) for side in (-1, 1)]
    mesh = trimesh.boolean.difference([original, *cutters], engine="manifold")
    validate_mesh(mesh, original)

    output = args.out_dir / "02_handle_dual_slots_PRINT_mm.stl"
    mesh.export(output)
    final = trimesh.load_mesh(output)
    validate_mesh(final, original)
    additions = volume(trimesh.boolean.difference([final, original], engine="manifold", check_volume=False))
    removed = trimesh.boolean.difference([original, final], engine="manifold", check_volume=False)
    missing_elsewhere = volume(trimesh.boolean.difference([removed, *cutters], engine="manifold",
                                                          check_volume=False))
    if abs(additions) > 0.01 or abs(missing_elsewhere) > 0.01:
        raise ValueError("Unexpected changes outside the two pocket cut volumes")
    # An uncompressed 23 mm wide nominal jaw must reach the floor from either side.
    # The through-height slot allows extra finger height; only its x envelope is modeled.
    jaw_clearance = []
    for side in (-1, 1):
        center_y = side * (HANDLE_WIDTH/2 - args.depth + 5.0)
        jaw = trimesh.creation.box((23., 10., 22.))
        jaw.apply_translation((args.center_x, center_y, HANDLE_HEIGHT/2))
        overlap = volume(trimesh.boolean.intersection([final, jaw], engine="manifold"))
        if abs(overlap) > 0.01:
            raise ValueError(f"23 mm nominal jaw interferes with the pocket ({side=})")
        jaw_clearance.append(overlap)

    report = {
        "units": "mm",
        "original_sha256": ORIGINAL_SHA256,
        "stl_sha256": digest(output),
        "envelope_mm": final.extents.tolist(),
        "pockets": 2,
        "pocket_center_x_print_mm": args.center_x,
        "mouth_length_mm": args.mouth,
        "parallel_seat_length_mm": args.seat,
        "flat_floor_length_mm": args.seat - 2*args.radius,
        "depth_per_side_mm": args.depth,
        "full_height_mm": HANDLE_HEIGHT,
        "mouth_lead_depth_mm": args.lead,
        "floor_fillet_radius_mm": args.radius,
        "remaining_core_width_mm": HANDLE_WIDTH - 2*args.depth,
        "removed_volume_cm3": (original.volume - final.volume)/1000,
        "watertight_single_solid": True,
        "additions_mm3": additions,
        "removal_outside_pockets_mm3": missing_elsewhere,
        "jaw_proxy_overlap_mm3": jaw_clearance,
        "physical_fit_verified": False,
    }
    (args.out_dir / "validation.json").write_text(json.dumps(report, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    default_base = (directory.parents[1]/"generated_tasks"/"ball_balance_v1"/"glue_mount_v2"
                    /"assets"/"02_handle_PRINT_mm.stl")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-stl", type=Path, default=default_base)
    parser.add_argument("--out-dir", type=Path, default=directory)
    parser.add_argument("--center-x", type=float, default=OLD_GRIP_CENTER_PRINT_X)
    parser.add_argument("--seat", type=float, default=26)
    parser.add_argument("--mouth", type=float, default=28)
    parser.add_argument("--depth", type=float, default=3)
    parser.add_argument("--lead", type=float, default=0.9)
    parser.add_argument("--radius", type=float, default=1.0)
    options = parser.parse_args()
    options.out_dir.mkdir(parents=True, exist_ok=True)
    make_handle(options)

