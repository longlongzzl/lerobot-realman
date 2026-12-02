"""Use the lower StackCube carry target after a genuine, supported green lift."""
import torch

from lift_geometry import bottom_clearance
from release_history import ReleaseHistory


class GreenCarryReward:
    def __init__(self, clock):
        self.lifts = ReleaseHistory(clock)
        self.qualified_at = torch.full_like(self.lifts.last, -1)

    def reset(self, indices):
        self.lifts.reset(indices)
        self.qualified_at[indices] = -1

    def after_lift(self, clock, qualified):
        clock = clock.reshape(-1).long()
        new_episode = clock < self.lifts.last
        self.qualified_at = torch.where(new_episode, -1, self.qualified_at)
        ready = self.lifts.observe(clock, qualified)
        first_lift = ready & (self.qualified_at < 0)
        self.qualified_at = torch.where(first_lift, clock, self.qualified_at)
        return ready & (clock > self.qualified_at)

    def apply(self, pair, info, supported, base_score):
        clean_grip = info['is_cubeA_grasped'] & ~info['touching_table']
        clearance = bottom_clearance(pair.cube_a.pose, pair.cube_half_sizes)
        released = pair.env._released_lower.ready
        qualified = released & supported & clean_grip & (clearance > .04)
        after = self.after_lift(pair.env._elapsed_steps, qualified)
        use_transport = after & supported & clean_grip & ~info['is_cubeA_on_cubeB'] & ~info['success']
        goal = pair._compute_stack_target_pos()
        difference = goal - pair.cube_a.pose.p
        far = torch.linalg.vector_norm(difference[:, :2], dim=1) >= .02
        difference[:, 2] += .03 * far.to(difference.dtype)
        distance = torch.linalg.vector_norm(difference, dim=1)
        place_reward = 1 - torch.tanh(5 * distance)
        low_carry = (clearance <= .04).to(base_score.dtype)
        carry_score = 3 + 2 * place_reward - low_carry
        return torch.where(use_transport, carry_score, base_score)
