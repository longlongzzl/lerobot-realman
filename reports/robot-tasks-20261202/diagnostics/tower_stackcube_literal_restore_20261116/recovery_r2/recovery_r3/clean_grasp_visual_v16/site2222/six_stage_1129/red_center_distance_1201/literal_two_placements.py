"""Ordered red-on-blue, then green-on-red reward for the three-cube RM75 task."""
import torch

from literal_stackcube_pair import StackCubePair
from release_history import ReleaseHistory
from grasp_alignment import closing_measurement, rotate, rotation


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
        self.red_open_at_alignment = torch.zeros_like(self.last_opening)
        self.grasp_offset = env.physical_a.pose.p.new_zeros(clock.shape[0], 3)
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
        self.grasp_offset[ids] = 0
        self.red_open_at_alignment[ids] = 0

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
        left = u.agent.finger1_link.pose.raw_pose
        pad_center, can_close, centered = closing_measurement(
            left, u.agent.finger2_link.pose.raw_pose, cube, half)
        pick_distance = (pad_center - source).norm(dim=-1)
        goal_delta = source - goal
        xy = goal_delta[:, :2].norm(dim=-1)
        z = goal_delta[:, 2]
        tolerance = torch.where(upper, .010, .020)
        upright_pose = torch.where(upper, info['ca_current'], info['ab_current'])
        # Keep 4 cm of clearance away from the support, then descend inside the column.
        clearance = .040 * ((xy - tolerance) / .025).clamp(0, 1)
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
        # Measure the offset once per actual grasp, in a frame that rotates
        # with the gripper. Regrasping samples a new offset for this lane only.
        axes = rotation(left[:, 3:])
        new_grasp = carry & ~self.carrying
        measured_offset = rotate(axes.transpose(-1, -2), pad_center - source)
        offset = torch.where(new_grasp[:, None], measured_offset, self.grasp_offset)
        place_pad = goal + rotate(axes, offset)
        carry_pad = place_pad.clone()
        carry_pad[:, 2] += clearance
        pad_error = (pad_center - carry_pad).norm(dim=-1)
        cube_error = torch.hypot(xy, z - clearance)
        carry_distance = torch.maximum(pad_error, cube_error)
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
        # Landing can briefly accelerate the red block while it stays seated
        # on blue. Keep an authorized drop through that impact, but require
        # stable support before granting release credit or counting success.
        intact_support = ~upper | (info['ab_current'] & (red_blue > .05))
        landing = ((self.centered_path | self.releasing | self.seated_release)
                   & ~held & column & intact_support & ~collision & ~table
                   & (opening | self.opened_for_release | self.seated_release))
        flight = landing & clean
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
        release_phase = release | landing
        phase = 1 + upper.long() * 3 + (armed | carry | release_phase).long() + (carry | release_phase).long()
        # Green retains its original reach and close potentials. Red pays the
        # actual 3D pad-to-cube distance at every pregrasp control step below.
        approach_open = (openness / .70).clamp(max=1.)
        green_reach = (1 - torch.tanh(5 * pick_distance)) * (.35 + .65 * approach_open)
        green_close = 1.0 + .80 * (1 - openness)
        red_pregrasp = ~upper & ~held & ~release_phase & ~handoff
        red_closeable = red_pregrasp & armed
        opening_at_alignment = torch.where(self.aligned, self.red_open_at_alignment, openness)
        red_close = .80 * (opening_at_alignment - openness).clamp_min(0.)
        pregrasp = torch.where(upper, torch.where(armed, green_close, green_reach),
                               torch.where(red_closeable, red_close, 0.))
        transport = 2.0 + 2.0 * (1 - torch.tanh(6 * carry_distance))
        deposit = 4.0 + .75 * openness + .25 * clear.float()
        value = torch.where(release, deposit, torch.where(carry, transport, pregrasp))
        potential = torch.where(upper, 5 + torch.where(base_ok, value, 0.), value)
        potential = torch.where(landing & ~clean, self.potential, potential)
        potential = torch.where(handoff, 5., potential)
        potential = torch.where(complete, 12., potential)
        progress = torch.where((self.last >= 0) & (clock > 0), potential - self.potential, 0.)
        progress = torch.where(clean, progress, progress.clamp(max=0))
        red_toppled = lower_done & self.ca._compute_goal_cube_toppled()
        red_distance_reward = torch.where(red_pregrasp & (clock > 0), -pick_distance, 0.)
        raw = progress + red_distance_reward - 2.0 * collision.float() - 2.0 * table.float() - 2.0 * red_toppled.float()
        # Only a legal release may earn the completion bonus. Monotone episode
        # achievement prevents deliberate break-and-rebuild from farming it.
        raw = torch.where(complete & ~self.finished, raw + 4., raw)
        self.finished = self.finished | (fresh & complete)
        self.lifted_approach = torch.where(fresh, lifted & ~handoff, self.lifted_approach)
        self.opened_for_release = torch.where(fresh, (opened | landing) & ~handoff, self.opened_for_release)
        self.seated_release = torch.where(fresh, clear & ~handoff, self.seated_release)
        self.aligned = torch.where(fresh, armed & ~carry & ~handoff, self.aligned)
        keep_offset = (carry & ~handoff)[:, None]
        self.grasp_offset = torch.where(fresh[:, None], torch.where(keep_offset, offset, 0.), self.grasp_offset)
        self.carrying = torch.where(fresh, carry & ~handoff, self.carrying)
        self.over_goal = torch.where(fresh, over & ~handoff, self.over_goal)
        self.releasing = torch.where(fresh, release & ~handoff, self.releasing)
        self.centered_path = torch.where(fresh, ((carry & clean & (above | release)) | landing) & ~handoff, self.centered_path)
        self.last_opening = torch.where(fresh, openness, self.last_opening)
        self.red_open_at_alignment = torch.where(fresh, torch.where(red_closeable, opening_at_alignment, 0.),
                                                  self.red_open_at_alignment)
        self.potential = torch.where(fresh, potential, self.potential)
        self.paid = torch.where(fresh, raw, self.paid)
        self.last = clock.clone()
        for key, value in dict(stage=phase, can_close=can_close, closing_distance=pick_distance, wrong_gripper=other_gripper, arm_hit=arm_hit, wrong_block=other_block | bad_support,
                               red_distance_reward=red_distance_reward, collision=collision, red_toppled=red_toppled, valid_release=clear,
                               full_ordered=complete, near_goal=carry & base_ok & (xy <= .020)).items():
            self.last_pair_rewards[key] = torch.where(fresh, value, self.last_pair_rewards.get(key, value))
        for key, value in dict(pad_center=pad_center, placement_pad_target=place_pad,
                               carry_pad_target=carry_pad, pad_error=pad_error, cube_error=cube_error,
                               carry_distance=carry_distance, grasp_captured=new_grasp).items():
            mask = fresh[:, None] if value.ndim == 2 else fresh
            self.last_pair_rewards[key] = torch.where(mask, value, self.last_pair_rewards.get(key, value))
        info['_six_stage_reward'] = self.paid
        return self.paid

