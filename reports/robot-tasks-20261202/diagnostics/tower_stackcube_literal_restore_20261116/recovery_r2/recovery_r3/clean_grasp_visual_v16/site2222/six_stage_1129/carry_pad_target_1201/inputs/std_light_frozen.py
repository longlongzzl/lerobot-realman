"""Process-local standard-DR patches for StackCube V44 (task_source.py stays frozen, sha 7303c897).

Lighting (COMMON_RULES §9): V44 _sample_one_light samples cos(el) ~ U(cos90, cos30) and builds
dir = [sin el cos az, sin el sin az, -cos el]  ->  elevation above ground asin(-dir_z) in [0, 60] deg (bug).
Standard: sin(el) ~ U(0.5, 1), dir = [cos el cos az, cos el sin az, -sin el]  ->  [30, 90] deg.
Same RNG draw order and count as V44 (ambient, azimuth, elevation, shadow, map size, intensity).
Select with env var STACK_LIGHT in {std, v44}; default std.
"""
import os, sys
import numpy as np


def _f(x):
    if isinstance(x, np.ndarray):
        return float(x.flat[0])
    return float(x)


def _sample_one_light_std(self):
    rng = self._batched_episode_rng
    amb = _f(rng.uniform(0.1, 0.5))
    az = _f(rng.uniform(0, 2 * np.pi))
    s = _f(rng.uniform(0.5, 1.0))            # sin(elevation above ground)
    c = float(np.sqrt(max(0.0, 1.0 - s * s)))
    direction = [c * float(np.cos(az)), c * float(np.sin(az)), -s]
    shadow = _f(rng.uniform(0.1, 2.0))
    sms = int(np.asarray(rng.choice([128])).flat[0])
    inten = _f(rng.uniform(1.0, 4.0))
    return [amb, amb, amb], direction, shadow, sms, [inten, inten, inten]


def install(light=None):
    """Call after v44_entrypoint.install()."""
    light = light or os.environ.get('STACK_LIGHT', 'std')
    assert light in ('std', 'v44'), light
    src = sys.modules['stack_cube_5cm_v44_source'].RM75StackCubeEnv
    if light == 'std':
        src._sample_one_light = _sample_one_light_std
    src._stack_light_version = light
    print(f'STACK_LIGHT_INSTALLED version={light}', flush=True)
    return light
