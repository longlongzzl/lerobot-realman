"""Generate metre-scale visual and compound collision meshes for both cups."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_assets import surface_of_revolution


def build(input_file, output):
    geometry = json.loads(input_file.read_text())
    output.mkdir(parents=True, exist_ok=True)
    for name, spec in geometry.items():
        visual = surface_of_revolution(spec['profile']).apply_scale(0.001)
        visual.export(output / f'{name}_visual.glb')
        spec['mass_kg'] = float(visual.volume * 1030)
        spec['com_m'] = visual.center_mass.tolist()
        spec['inertia_kg_m2'] = (np.diag(visual.moment_inertia) * 1030).tolist()
        shape = {key: value * 0.001 for key, value in spec['collision_mm'].items()}
        floor, rim = shape['floor_z'], shape['rim_z']
        theta = np.linspace(0, 2 * np.pi, 33)
        circle = np.column_stack((np.cos(theta), np.sin(theta)))
        outer_floor = np.interp(floor, [0, rim], [shape['base_r'], shape['rim_r']])
        cup_dir = output / name
        cup_dir.mkdir(exist_ok=True)
        floor_verts = np.vstack((np.c_[circle[:-1] * shape['base_r'], np.zeros(32)],
                                 np.c_[circle[:-1] * outer_floor, np.full(32, floor)]))
        parts = [floor_verts]
        radial_outline = ((shape['inner_floor_r'], floor), (outer_floor, floor),
                          (shape['inner_rim_r'], rim), (shape['rim_r'], rim))
        for i in range(32):
            edge = circle[i:i + 2]
            parts.append(np.vstack([np.c_[edge * radius, np.full(2, z)] for radius, z in radial_outline]))
        for index, vertices in enumerate(parts):
            hull = trimesh.convex.convex_hull(vertices)
            assert hull.is_volume and hull.volume > 0
            hull.export(cup_dir / f'{index:02d}.obj')
    (output / 'cup_geometry.json').write_text(json.dumps(geometry, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('geometry', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    build(args.geometry, args.out)
