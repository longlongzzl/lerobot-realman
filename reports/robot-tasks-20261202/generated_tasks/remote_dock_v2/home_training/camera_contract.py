"""Camera conventions for the paper's RM75 calibration and image path."""
import numpy as np

IMAGE_SIZE = 128
FOV = 0.7557
EYE = np.array([0.7035496563941342, -0.3293347125034253, 0.483487136398154])
TARGET = np.array([-0.62, 0.415, -0.205])
RAW_K = np.array([[604.63, 0., 329.40], [0., 604.51, 246.73], [0., 0., 1.]])
SCALE = IMAGE_SIZE / 480
# OpenCV resize maps pixel centres, with an 80 px horizontal input crop.
CROP_RESIZE = np.array([[SCALE, 0., -80 * SCALE + (SCALE - 1) / 2],
                        [0., SCALE, (SCALE - 1) / 2], [0., 0., 1.]])
CV_FROM_GL = np.diag([1., -1., -1., 1.])


def nominal_k(fov=FOV):
    focal = IMAGE_SIZE / (2 * np.tan(fov / 2))
    return np.array([[focal, 0., 64.], [0., focal, 64.], [0., 0., 1.]])


def world_to_cv(eye):
    eye = np.asarray(eye)
    forward = TARGET - eye
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    down = np.cross(forward, right)
    rotation = np.stack((right, down, forward), axis=-2)
    t = -np.einsum('...ij,...j->...i', rotation, eye)
    return np.concatenate((rotation, t[..., None]), axis=-1)


def project(k, extrinsic, world_point):
    coords = np.einsum('...ij,...j->...i', extrinsic[..., :3], world_point) + extrinsic[..., 3]
    pixels = np.einsum('...ij,...j->...i', k, coords)
    return pixels[..., :2] / pixels[..., 2:], coords[..., 2]


def audit_native(k, extrinsic, cam2world, mount, fov):
    expected_extrinsic = world_to_cv(mount)
    derived_extrinsic = (CV_FROM_GL @ np.linalg.inv(cam2world))[..., :3, :]
    np.testing.assert_allclose(k, np.broadcast_to(nominal_k(fov), k.shape), atol=3e-3, rtol=0)
    np.testing.assert_allclose(extrinsic[..., :3, :], expected_extrinsic, atol=5e-5, rtol=0)
    np.testing.assert_allclose(extrinsic[..., :3, :], derived_extrinsic, atol=5e-5, rtol=0)
    pixels, depth = project(k, extrinsic[..., :3, :], TARGET)
    np.testing.assert_allclose(pixels, np.broadcast_to([64., 64.], pixels.shape), atol=0.005, rtol=0)
    assert np.all(depth > 0)
    return float(np.max(np.abs(extrinsic[..., :3, :] - expected_extrinsic)))
