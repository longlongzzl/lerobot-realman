"""New full-task proposal, CPU-testable. No simulator import or policy dispatch.

H=300 and 20 consecutive stable ticks are NEW full-task choices, not an old
full-task recipe. Geometry/velocity limits are inherited from tower4 evaluate.
"""
import torch

ENV_ID = 'RM75TowerRuntimeStackCube-v14'
HORIZON = 300
ROI_KEYS = ('gripper', 'cube_a', 'cube_b', 'cube_c')
ACTOR_KEYS = ('state', 'rgb_0')
PRIVATE_SIZE = 30  # four poses (28), current phase (1), stable count (1)

def current_geometry(p, q, linear, angular, touching, robot_static):
    """p/q/vel are [N, A/B/C, xyz/wxyz]; touching is [N,3]."""
    assert p.ndim == 3 and p.shape[1:] == (3, 3)
    assert q.shape == (*p.shape[:2], 4)
    upright = (1 - 2*q[..., 1:3].square().sum(-1)) > .8660254037844386
    ab = ((p[:,0,:2]-p[:,1,:2]).norm(dim=-1) < .02) & ((p[:,0,2]-p[:,1,2]-.045).abs() < .01) & upright[:,:2].all(-1)
    ca = ((p[:,2,:2]-p[:,0,:2]).norm(dim=-1) <= .01) & ((p[:,2,2]-p[:,0,2]-.035).abs() < .01) & upright[:,[0,2]].all(-1)
    stable = (linear.norm(dim=-1) < .05) & (angular.norm(dim=-1) < .5)
    released = ~touching.any(-1)
    good = ab & ca & stable.all(-1) & released & robot_static
    phase = ab & stable[:,:2].all(-1) & ~touching[:,:2].any(-1)
    return dict(ab_current=ab, ca_current=ca, stable=stable.all(-1), released=released, good_current=good, phase_current=phase)

def advance(counter, last_tick, tick, geometry):
    """Repeated evaluate in one tick cannot accrue stability; bad geometry revokes immediately."""
    fresh = tick != last_tick
    count = torch.where(geometry['good_current'], counter + fresh.long(), torch.zeros_like(counter))
    return count, tick.clone(), geometry['good_current'] & (count >= 20)

def actor_observation(obs):
    # Explicit allowlist: no phase, poses, stable count, bank or ground-truth ROI.
    return {key: obs[key] for key in ACTOR_KEYS}

def critic_observation(poses, phase, stable_count):
    assert poses.shape[-2:] == (4,7)
    return torch.cat((poses.flatten(-2), phase.float().unsqueeze(-1), stable_count.clamp(max=20).float().unsqueeze(-1)/20), -1)

REWARD_VERSION = 'tower_six_stage_red_center_distance_v5'
