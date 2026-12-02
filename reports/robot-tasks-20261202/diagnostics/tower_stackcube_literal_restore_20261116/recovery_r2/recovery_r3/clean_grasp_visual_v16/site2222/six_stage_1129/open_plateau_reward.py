"""Ordered red-on-blue, then green-on-red reward for the three-cube RM75 task."""
import torch

from literal_stackcube_pair import StackCubePair
from release_history import ReleaseHistory


class StackCubeTwoPlacements:
    def __init__(self, env):
        self.env = env
        fingers = {link.name for link in env.gripper_links}
        self.arm_links = [link for link in env.agent.robot.links if link.name not in fingers]
        self.ab = StackCubePair(env, env.physical_a, env.physical_b, .020, .025)
        self.ca = StackCubePair(env, env.cube_c, env.physical_a, .015, .020)
        clock = env._elapsed_steps.reshape(-1)
        self.last = torch.full_like(clock, -1)
        self.aligned = torch.zeros_like(clock, dtype=torch.bool)
        self.carrying = torch.zeros_like(self.aligned)
        self.over_goal = torch.zeros_like(self.aligned)
        self.releasing = torch.zeros_like(self.aligned)
        self.centered_path = torch.zeros_like(self.aligned)
        self.last_opening = torch.zeros_like(clock, dtype=torch.float)
        self.finished = torch.zeros_like(self.aligned)
        self.potential = torch.zeros_like(clock, dtype=torch.float)
        self.paid = torch.zeros_like(self.potential)
        self.last_pair_rewards = {}
        if not hasattr(env, '_released_lower'):
            env._released_lower = ReleaseHistory(clock)

    def reset(self, ids):
        self.last[ids] = -1
        for tensor in (self.aligned, self.carrying, self.over_goal, self.releasing, self.centered_path, self.finished):
            tensor[ids] = False
        self.potential[ids] = self.paid[ids] = self.last_opening[ids] = 0

    def reward(self, obs, action, info):
        # get_obs and compute_dense_reward can both read the same post-physics info.
        if '_six_stage_reward' in info:
            return info['_six_stage_reward']
        u = self.env
        clock = u._elapsed_steps.reshape(-1)
        fresh = clock != self.last
        upper = u._released_lower.ready
        red, blue, green = u.physical_a, u.physical_b, u.cube_c
        gripper = info['gripper_cube_contacts']
        red_blue = u.scene.get_pairwise_contact_forces(red, blue).norm(dim=-1)
        green_red = u.scene.get_pairwise_contact_forces(green, red).norm(dim=-1)
        green_blue = u.scene.get_pairwise_contact_forces(green, blue).norm(dim=-1)
        source = torch.where(upper[:, None], green.pose.p, red.pose.p)
        goal = torch.where(upper[:, None], self.ca._compute_stack_target_pos(), self.ab._compute_stack_target_pos())
        held = torch.where(upper, u.agent.is_grasping(green), u.agent.is_grasping(red))
        touching_source = torch.where(upper, gripper[:, 2], gripper[:, 0])
        openness = self.ab._compute_gripper_open_reward()
        tcp_delta = u.agent.tcp_pos - source
        pickup_xy = tcp_delta[:, :2].norm(dim=-1)
        pickup_z = tcp_delta[:, 2]
        # The TCP sits slightly above the cube centre in measured bilateral captures.
        near_pick = (pickup_xy <= torch.where(upper, .015, .020)) & (pickup_z >= -.002) & (pickup_z <= .028)
        pick_distance = torch.hypot(pickup_xy, pickup_z - .012)
        goal_delta = source - goal
        xy = goal_delta[:, :2].norm(dim=-1)
        z = goal_delta[:, 2]
        tolerance = torch.where(upper, .010, .020)
        upright_pose = torch.where(upper, info['ca_current'], info['ab_current'])
        # Keep 4 cm of clearance away from the support, then descend inside the column.
        clearance = .040 * ((xy - tolerance) / .025).clamp(0, 1)
        carry_distance = torch.hypot(xy, z - clearance)
        above = (xy <= tolerance) & (z >= .008) & (z <= .060)
        release_window = (xy <= tolerance) & (z >= -.004) & (z <= .015)
        target_force = torch.where(upper, green_red, red_blue)
        seated = upright_pose & release_window & (target_force > .05)
        # Red-on-blue remains legal throughout the upper half. A target block
        # scraping its support sideways is a collision even with clean fingers.
        legal_seat_contact = upright_pose & release_window
        other_gripper = gripper[:, 1] | torch.where(upper, gripper[:, 0], gripper[:, 2])
        other_block = (green_blue >= .01) | (~upper & (green_red >= .01))
        bad_support = (target_force >= .01) & ~legal_seat_contact
        table = u._compute_contact_mask(u.gripper_links, u.table_scene.table)
        collision = other_gripper | other_block | bad_support
        base_ok = ~upper | (info['phase_current'] & (red_blue > .05))
        # Include the wrist and arm. The active block may only be contacted by the gripper.
        arm_hit = torch.zeros_like(upper)
        for block in (red, blue, green):
            arm_hit |= u._compute_contact_mask(self.arm_links, block)
        collision = collision | arm_hit
        clean = base_ok & ~collision & ~table
        armed = near_pick & clean & ((openness >= .70) | self.aligned)
        carry = held & (self.carrying | (self.aligned & near_pick & clean))
        over = (self.over_goal & (carry | self.releasing | release_window)) | (carry & clean & above)
        # Opening is only rewarded after an actual held approach from above.
        release = over & release_window & clean & (carry | self.carrying | self.releasing)
        # A centred open-hand drop takes several physics steps to settle.
        # Retain its history only while the block stays within the target column.
        column = (xy <= tolerance) & (z >= -.004) & (z <= .060)
        opening = (openness >= .65) | (openness > self.last_opening + .005)
        flight = self.centered_path & ~held & column & clean & (opening | self.releasing)
        release = release | flight
        over = over | flight
        clear = release & (openness >= .65) & ~held & ~touching_source & seated
        lower_done = u._released_lower.observe(clock, clear & ~upper & info['phase_current'])
        handoff = lower_done & ~upper
        # lower_done is latched. The upper reward still needs current lower support.
        complete = upper & clear & info['success']
        phase = 1 + upper.long() * 3 + (armed | carry | release).long() + (carry | release).long()
        # The same measured aperture arms the close phase. Once open enough,
        # approach credit only increases by getting closer to the active cube.
        approach_open = (openness / .70).clamp(max=1.)
        reach = (1 - torch.tanh(5 * pick_distance)) * (.35 + .65 * approach_open)
        close = 1.0 + .80 * (1 - openness)
        transport = 2.0 + 2.0 * (1 - torch.tanh(6 * carry_distance))
        deposit = 4.0 + .75 * openness + .25 * clear.float()
        value = torch.where(release, deposit, torch.where(carry, transport, torch.where(armed, close, reach)))
        # Positive differences reward progress; holding still earns no running payment.
        potential = torch.where(upper, 5 + torch.where(base_ok, value, 0.), value)
        potential = torch.where(handoff, 5., potential)
        potential = torch.where(complete, 12., potential)
        progress = torch.where((self.last >= 0) & (clock > 0), potential - self.potential, 0.)
        progress = torch.where(clean, progress, progress.clamp(max=0))
        red_toppled = lower_done & self.ca._compute_goal_cube_toppled()
        raw = progress - 2.0 * collision.float() - 2.0 * table.float() - 2.0 * red_toppled.float()
        # Only a legal release may earn the completion bonus. Monotone episode
        # achievement prevents deliberate break-and-rebuild from farming it.
        raw = torch.where(complete & ~self.finished, raw + 4., raw)
        self.finished = self.finished | (fresh & complete)
        self.aligned = torch.where(fresh, armed & ~carry & ~handoff, self.aligned)
        self.carrying = torch.where(fresh, carry & ~handoff, self.carrying)
        self.over_goal = torch.where(fresh, over & ~handoff, self.over_goal)
        self.releasing = torch.where(fresh, release & ~handoff, self.releasing)
        self.centered_path = torch.where(fresh, ((carry & clean & above) | flight) & ~handoff, self.centered_path)
        self.last_opening = torch.where(fresh, openness, self.last_opening)
        self.potential = torch.where(fresh, potential, self.potential)
        self.paid = torch.where(fresh, raw, self.paid)
        self.last = clock.clone()
        for key, value in dict(stage=phase, wrong_gripper=other_gripper, arm_hit=arm_hit, wrong_block=other_block | bad_support,
                               collision=collision, red_toppled=red_toppled, valid_release=clear,
                               full_ordered=complete, near_goal=carry & base_ok & (xy <= .020)).items():
            self.last_pair_rewards[key] = torch.where(fresh, value, self.last_pair_rewards.get(key, value))
        info['_six_stage_reward'] = self.paid
        return self.paid

