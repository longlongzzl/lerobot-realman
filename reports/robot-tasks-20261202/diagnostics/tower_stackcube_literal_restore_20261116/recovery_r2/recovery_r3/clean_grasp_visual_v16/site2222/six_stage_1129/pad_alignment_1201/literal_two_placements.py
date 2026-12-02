"""Ordered red-on-blue, then green-on-red reward for the three-cube RM75 task."""
import torch

from literal_stackcube_pair import StackCubePair
from release_history import ReleaseHistory
from grasp_alignment import closing_geometry, rotation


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
        self.seated_release = torch.zeros_like(self.aligned)
        self.lifted_approach = torch.zeros_like(self.aligned)
        self.opened_for_release = torch.zeros_like(self.aligned)
        self.last_opening = torch.zeros_like(clock, dtype=torch.float)
        self.finished = torch.zeros_like(self.aligned)
        self.potential = torch.zeros_like(clock, dtype=torch.float)
        self.paid = torch.zeros_like(self.potential)
        self.last_pair_rewards = {}
        if not hasattr(env, '_released_lower'):
            env._released_lower = ReleaseHistory(clock)

    def reset(self, ids):
        self.last[ids] = -1
        for tensor in (self.aligned, self.carrying, self.over_goal, self.releasing, self.centered_path, self.seated_release, self.lifted_approach, self.opened_for_release, self.finished):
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
        cube = torch.where(upper[:, None], green.pose.raw_pose, red.pose.raw_pose)
        half = torch.where(upper, .015, .020)
        pick_distance, can_close, centered = closing_geometry(
            u.agent.finger1_link.pose.raw_pose, u.agent.finger2_link.pose.raw_pose, cube, half)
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
        # The physical gap already tests whether this cube fits. A measured
        # bilateral grasp is also direct evidence when contact deforms the gap.
        armed = clean & (can_close | (self.aligned & centered) | held)
        carry = held & (self.carrying | (self.aligned & clean))
        opening = (openness >= .65) | (openness > self.last_opening + .005)
        # At 20 Hz the final centering, lowering, and loss of bilateral grip
        # may occur between adjacent samples. Keep the elevated carry history
        # only through a clean approach. A shove after dropping cannot arm it.
        support = torch.where(upper[:, None], red.pose.raw_pose, blue.pose.raw_pose)
        support_half = torch.where(upper, .020, .025)
        cube_z_radius = half * rotation(cube[:, 3:])[:, 2, :].abs().sum(-1)
        support_z_radius = support_half * rotation(support[:, 3:])[:, 2, :].abs().sum(-1)
        air_gap = source[:, 2] - cube_z_radius - support[:, 2] - support_z_radius
        # A clean bilateral regrasp in free air is a valid approach even if it
        # occurs less than one 20 Hz sample above the final support surface.
        airborne = carry & (air_gap > .001) & (target_force < .01)
        lifted = clean & carry & (self.lifted_approach | airborne)
        arrived = clean & (self.lifted_approach | airborne) & release_window & (
            carry | (self.carrying & ~held & opening))
        over = arrived | clean & ((self.over_goal & (xy <= tolerance) & (carry | self.releasing)) | (carry & above))
        # Opening is only rewarded after an actual held approach from above.
        release = over & release_window & clean & (carry | self.carrying | self.releasing)
        # A centred open-hand drop takes several physics steps to settle.
        # Retain its history only while the block stays within the target column.
        column = (xy <= tolerance) & (z >= -.004) & (z <= .060)
        flight = self.centered_path & ~held & column & clean & (opening | self.releasing)
        release = release | flight
        over = over | flight
        opened = release & (opening | self.opened_for_release)
        clear = (self.seated_release | opened) & clean & ~held & ~touching_source & seated
        release = release | clear
        lower_done = u._released_lower.observe(clock, clear & ~upper & info['phase_current'])
        handoff = lower_done & ~upper
        # lower_done is latched. The upper reward still needs current lower support.
        physically_stable = info['physical_success'] if 'physical_success' in info else info['success']
        complete = upper & clear & physically_stable
        phase = 1 + upper.long() * 3 + (armed | carry | release).long() + (carry | release).long()
        # The approach opening term saturates. Once open enough,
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
        self.lifted_approach = torch.where(fresh, lifted & ~handoff, self.lifted_approach)
        self.opened_for_release = torch.where(fresh, opened & ~handoff, self.opened_for_release)
        self.seated_release = torch.where(fresh, clear & ~handoff, self.seated_release)
        self.aligned = torch.where(fresh, armed & ~carry & ~handoff, self.aligned)
        self.carrying = torch.where(fresh, carry & ~handoff, self.carrying)
        self.over_goal = torch.where(fresh, over & ~handoff, self.over_goal)
        self.releasing = torch.where(fresh, release & ~handoff, self.releasing)
        self.centered_path = torch.where(fresh, ((carry & clean & above) | flight) & ~handoff, self.centered_path)
        self.last_opening = torch.where(fresh, openness, self.last_opening)
        self.potential = torch.where(fresh, potential, self.potential)
        self.paid = torch.where(fresh, raw, self.paid)
        self.last = clock.clone()
        for key, value in dict(stage=phase, can_close=can_close, closing_distance=pick_distance, wrong_gripper=other_gripper, arm_hit=arm_hit, wrong_block=other_block | bad_support,
                               collision=collision, red_toppled=red_toppled, valid_release=clear,
                               full_ordered=complete, near_goal=carry & base_ok & (xy <= .020)).items():
            self.last_pair_rewards[key] = torch.where(fresh, value, self.last_pair_rewards.get(key, value))
        info['_six_stage_reward'] = self.paid
        return self.paid

