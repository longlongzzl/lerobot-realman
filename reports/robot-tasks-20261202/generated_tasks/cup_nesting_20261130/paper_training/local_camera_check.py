"""Check calibration against the local SAPIEN renderer without training or deployment."""
import argparse
import json
from pathlib import Path

import numpy as np
import sapien
from scipy.spatial.transform import Rotation

from camera_contract import CROP_RESIZE, EYE, FOV, RAW_K, TARGET, audit_native, nominal_k, project, world_to_cv


def check():
    scene = sapien.Scene()
    scene.set_ambient_light([0.5, 0.5, 0.5])
    cam = scene.add_camera('base_camera', width=128, height=128, fovy=FOV, near=0.01, far=100)
    coords = {'small': [0.255, 0.005, 0.024], 'large': [0.255, 0.105, 0.017]}
    cups = {}
    for name, pos in coords.items():
        builder = scene.create_actor_builder()
        mesh = Path(__file__).resolve().parent / 'cup_assets' / f'{name}_cup_visual.glb'
        builder.add_visual_from_file(str(mesh))
        body = builder.build_static(name)
        body.set_pose(sapien.Pose([*pos[:2], 0.]))
        cups[name] = body
    rng = np.random.default_rng(113001)
    fovs = [FOV - np.deg2rad(2), FOV, FOV + np.deg2rad(2)]
    errors, offsets = [], []
    pixel_counts = {name: [] for name in cups}
    for fov in fovs:
        cam.set_fovy(fov, compute_x=True)
        for index, eye in enumerate(EYE + rng.uniform(-0.0125, 0.0125, size=(96, 3))):
            right, down, forward = world_to_cv(eye)[:, :3]
            native_basis = np.column_stack((forward, -right, -down))
            quat = Rotation.from_matrix(native_basis).as_quat(scalar_first=True)
            cam.entity.set_pose(sapien.Pose(p=eye, q=quat))
            scene.update_render()
            errors.append(audit_native(cam.get_intrinsic_matrix(), cam.get_extrinsic_matrix(),
                                       cam.get_model_matrix(), eye, fov))
            offsets.append((eye - EYE).tolist())
            if index % 12 == 0:
                cam.take_picture()
                rgba = cam.get_picture('Color')
                seg = cam.get_picture('Segmentation')
                assert rgba.shape == (128, 128, 4) and np.isfinite(rgba).all()
                for name, body in cups.items():
                    count = int(np.count_nonzero(seg[..., 1] == body.per_scene_id))
                    assert count > 15, (name, count)
                    pixel_counts[name].append(count)
    nominal_pixels = {name: project(nominal_k(), world_to_cv(EYE), point)[0].tolist() for name, point in coords.items()}
    return {'native': sapien.__version__, 'checked_frames': len(errors),
            'nominal_sim_k': nominal_k().tolist(), 'd435_raw_k': RAW_K.tolist(),
            'raw_to_policy_transform': CROP_RESIZE.tolist(), 'd435_crop_k': (CROP_RESIZE @ RAW_K).tolist(),
            'target_projection_native_pixel': [64, 64], 'nominal_cup_projections': nominal_pixels,
            'segmented_frames': len(pixel_counts['small']),
            'cup_visibility_pixel_ranges': {name: [min(counts), max(counts)] for name, counts in pixel_counts.items()},
            'physics_training_started': False, 'renderer_frame_shapes': [128, 128, 4],
            'maximum_native_extrinsic_error': max(errors), 'camera_offsets_min': np.min(offsets, axis=0).tolist(),
            'camera_offsets_max': np.max(offsets, axis=0).tolist()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = check()
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
