"""Generate two watertight cups. STL uses millimetres and GLB uses metres."""

from pathlib import Path
import argparse
import json

import numpy as np
import trimesh


# A section from the underside, over the rounded lip, and down to the inner floor.
# Coordinates are (radius, height) in mm. The profile closes at its two floor centres.
CUPS = {
    "small_cup": {
        "profile": [(15.4, 0), (16, 0.6), (20, 47.3), (19.8, 48),
                    (18.5, 48), (18.0, 47.3), (14.4, 3.2), (13.9, 2.8)],
        "collision_mm": {"base_r": 16, "rim_r": 20, "inner_floor_r": 14.4,
                         "inner_rim_r": 18, "floor_z": 2.8, "rim_z": 48},
        "rgba": [54, 145, 187, 255],
    },
    "large_cup": {
        "profile": [(40, 0), (40.7, 0.7), (42.5, 32.5), (42.0, 33.2),
                    (40.4, 33.2), (40, 32.6), (39.2, 3.7), (38.7, 3.2)],
        "collision_mm": {"base_r": 40.7, "rim_r": 42.5, "inner_floor_r": 39.2,
                         "inner_rim_r": 40, "floor_z": 3.2, "rim_z": 33.2},
        "rgba": [233, 166, 82, 255],
    },
}


def surface_of_revolution(profile, count=128):
    theta = np.arange(count) * (2 * np.pi / count)
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    rings = [np.column_stack((circle * radius, np.full(count, z))) for radius, z in profile]
    vertices = np.vstack((*rings, [0, 0, profile[0][1]], [0, 0, profile[-1][1]]))
    faces = []
    for ring in range(len(rings) - 1):
        for i in range(count):
            next_i = (i + 1) % count
            a, b = ring * count + i, ring * count + next_i
            faces.extend(((a, b, b + count), (a, b + count, a + count)))
    inner_floor = (len(rings) - 1) * count
    for i in range(count):
        next_i = (i + 1) % count
        faces.extend(((len(vertices) - 2, next_i, i),
                      (len(vertices) - 1, inner_floor + i, inner_floor + next_i)))
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, spec in CUPS.items():
        mesh = surface_of_revolution(spec["profile"])
        assert mesh.is_volume and mesh.euler_number == 2, name
        stl = args.out / f"{name}_mm.stl"
        mesh.export(stl)
        reopened = trimesh.load_mesh(stl)
        assert reopened.is_volume and reopened.body_count == 1, name
        assert np.allclose(reopened.extents, mesh.extents, atol=1e-4), name
        metric = mesh.copy().apply_scale(0.001)
        metric.visual = trimesh.visual.ColorVisuals(metric, face_colors=spec["rgba"])
        glb = args.out / f"{name}_m.glb"
        metric.export(glb)
        glb_bounds = trimesh.load_scene(glb).extents
        assert np.allclose(glb_bounds, reopened.extents * 0.001, atol=1e-7), name
        report[name] = {"dimensions_mm": np.round(reopened.extents, 3).tolist(),
                        "volume_cm3": round(reopened.volume / 1000, 3),
                        "triangles": len(reopened.faces), "watertight": True}
    (args.out / "cup_geometry.json").write_text(json.dumps(CUPS, indent=2) + "\n")
    (args.out / "mesh_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
