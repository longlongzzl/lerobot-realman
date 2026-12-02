"""The Tower lower-pair objective on the existing two-block Stack+HOME task."""
from functools import wraps

import torch

from lift_geometry import bottom_clearance

CAPTURE_MID_M = .022  # Telemetry only.
CONTACT_FORCE = .05


def pair_reward(tcp, cube, goal, clearance, opening, linear_speed, angular_speed, info):
    """Apply Tower's lower-pair terms before the existing released-stack HOME phase."""
    table = info["touching_table"]
    grasp = info["is_cubeA_grasped"] & ~table
    on_support = info["cubeA_on_cubeB"]
    reach = 2 * (1 - torch.tanh(5 * (tcp - cube).norm(dim=-1)))

    lateral = (cube[:, :2] - goal[:, :2]).norm(dim=-1)
    raised_goal = goal.clone()
    raised_goal[:, 2] += .03 * (lateral >= .02)
    place = 1 - torch.tanh(5 * (raised_goal - cube).norm(dim=-1))
    reward = torch.where(grasp, 3 + 2 * place, reach)

    ungrasp = torch.where(grasp, opening, 1.)
    static = 1 - torch.tanh(10 * linear_speed + angular_speed)
    reward = torch.where(on_support, 6 + (ungrasp + static) / 2, reward)
    release_place = 1 - torch.tanh(5 * (goal - cube).norm(dim=-1))
    reward = torch.where(info["release_ready"], 4 + release_place + opening, reward)
    low_carry = grasp & (clearance <= .04) & ~on_support
    return reward - low_carry.to(reward.dtype) - 2 * table.to(reward.dtype)


def install(cls):
    evaluate = cls.evaluate
    home_reward = cls.compute_dense_reward

    @wraps(evaluate)
    def observe(self):
        info = evaluate(self)
        pad_center = .5 * (self.agent.finger1_pad.pose.p + self.agent.finger2_pad.pose.p)
        info["grasp_pad_distance"] = (self.cube_a.pose.p - pad_center).norm(dim=-1)
        left = self.scene.get_pairwise_contact_forces(self.agent.finger1_link, self.cube_a).norm(dim=-1)
        right = self.scene.get_pairwise_contact_forces(self.agent.finger2_link, self.cube_a).norm(dim=-1)
        info["grasp_bilateral_contact"] = (
            info["is_cubeA_grasped"] & (left >= CONTACT_FORCE) & (right >= CONTACT_FORCE)
            & ~info["touching_table"] & (self.elapsed_steps > 0)
            & (info["curriculum_start_kind"] != 2)
        )
        return info

    @wraps(home_reward)
    def reward(self, obs, action, info):
        cube = self.cube_a.pose
        pair = pair_reward(
            self.agent.tcp.pose.p, cube.p, self._compute_stack_target_pos(),
            bottom_clearance(cube, self.cube_half_sizes), self._compute_gripper_open_reward(),
            self.cube_a.linear_velocity.norm(dim=-1), self.cube_a.angular_velocity.norm(dim=-1), info,
        )
        placed = info["placed_after_release"] & info["cubeA_is_stable"]
        home = home_reward(self, obs=obs, action=action, info=info)
        return torch.where(placed | info["success"], home, pair)

    def normalized(self, obs, action, info):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 8

    cls.evaluate = observe
    cls.compute_dense_reward = reward
    cls.compute_normalized_dense_reward = normalized
