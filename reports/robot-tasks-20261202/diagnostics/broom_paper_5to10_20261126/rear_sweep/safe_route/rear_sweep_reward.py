"""Two-stage shaping for vision PPO on the held-broom sweeping task."""
import numpy as np
import torch
from scipy.optimize import linprog

from brush_height_reward import bristle_height_m, install as install_height
from paper_tensor import scaled_vertices
from safe_path import route_frame, route_length, intersects, coordinates

STAGE_GAP_M = .010
FRONT_EDGE_TARGET_M = .020
APPROACH_BUDGET = 1.5
READY_BONUS = .5
PUSH_BUDGET = 3.


def receiving_point(geometry):
    equations = geometry.equations.detach().cpu().numpy()
    normals = equations[:, :2]
    result = linprog([0, 0, -1], A_ub=np.column_stack((normals, np.linalg.norm(normals, axis=1))),
                     b_ub=-equations[:, 2], bounds=[(None, None)]*3, method='highs')
    if not result.success:
        raise ValueError('No receiving point inside the pan floor')
    return geometry.equations.new_tensor([*result.x[:2], geometry.floor_z])


def rear_geometry(broom, paper, offsets, target, head_vertices, desk, edge, *, approach_3d=True, edge_waypoint=False):
    rotation = broom[:, :3, :3]
    center = broom[:, :3, 3] + .018 * rotation[:, :, 2]
    vector = target - paper[:, :2]
    distance = torch.linalg.vector_norm(vector, dim=-1)
    direction = vector / distance.clamp_min(1e-6)[:, None]
    sideways = torch.stack((-direction[:, 1], direction[:, 0]), -1)
    extent = -(offsets[:, :, :2] * direction[:, None]).sum(-1).amin(1)
    # Leading support of the actual tilted bristle box, including its wide ends.
    axes = (direction[:, :, None] * rotation[:, :2, :]).sum(1)
    half_box = axes.new_tensor([.055, .0035, .018])
    leading = (axes.abs() * half_box).sum(1)
    delta = paper[:, :2] - center[:, :2]
    gap = (delta * direction).sum(1) - extent - leading
    lateral = (delta * sideways).sum(1).abs()
    across = (rotation[:, :2, 0] * sideways).sum(1).abs().clamp_max(1)
    height = bristle_height_m(broom[:, 2, 3], rotation[:, 2, :], desk)
    top = paper[:, 2] + offsets[:, :, 2].amax(1) - desk
    plastic_z = broom[:, 2, 3] - desk + (rotation[:, 2, :] @ head_vertices.T).amin(1)
    desired_height = torch.maximum(torch.full_like(height, .003), height + top + .004 - plastic_z)
    height_error = height - desired_height
    upright = rotation[:, 2, 2]
    ready = ((gap >= .003) & (gap <= .022) & (lateral <= .016) & (across >= .94) & (upright >= .70)
             & (height >= -.001) & (height_error.abs() <= .012) & (height <= top-.004)
             & (plastic_z >= top+.0005))
    geom = dict(gap=gap, ready=ready, distance=distance, on_table=paper[:, 1]>=edge)
    if approach_3d:
        # Track a single material point: the midpoint of the lower bristle edge.
        tip = broom[:, :3, 3]
        if edge_waypoint:
            # Translate the current bristle box to the specified leading-edge clearance.
            # Center the box laterally and apply the same vertical error used by ready.
            target_xy = paper[:, :2] - (extent + leading + FRONT_EDGE_TARGET_M)[:, None] * direction - .018 * rotation[:, :2, 2]
            target_z = tip[:, 2] - height_error
        else:
            target_xy = paper[:, :2] - (extent + STAGE_GAP_M + half_box[1])[:, None] * direction
            target_z = desk + torch.maximum(torch.full_like(top, .003), top + .004 - head_vertices[:, 2].amin())
        waypoint = torch.cat((target_xy, target_z[:, None]), dim=1)
        geom.update(tip=tip, waypoint=waypoint, approach_m=torch.linalg.vector_norm(tip-waypoint, dim=1))
        if edge_waypoint:
            frame, goal = route_frame(paper, offsets, direction, sideways, rotation, waypoint)
            start = coordinates(tip, frame)
            geom.update(route_frame=frame, route_start=start, route_goal=goal,
                        approach_m=route_length(start, goal, frame))
    else:
        geom['score'] = 1 / (1 + ((gap-STAGE_GAP_M)/.060).square() + (lateral/.050).square()
                             + (height_error/.045).square() + 1.5*(1-across).square() + (1-upright).square())
    return geom


class StageLedger:
    def __init__(self, like, *, approach_3d=True):
        self.approach_3d = approach_3d
        if approach_3d:
            self.initial_approach_m = torch.zeros_like(like)
            self.closest_approach_m = torch.zeros_like(like)
            self.previous_tip = like.new_zeros((len(like), 3))
        else:
            self.score = torch.zeros_like(like)
        self.origin = torch.zeros_like(like)
        self.closest = torch.zeros_like(like)
        self.staged = torch.zeros_like(like, dtype=torch.bool)
        self.touched = self.staged.clone()
        self.blocked = self.staged.clone()
        self.clean_stage = self.staged.clone()
        self.was_on_table = self.staged.clone()
        self.pushed_m = torch.zeros_like(like)
        self.approach_pay = torch.zeros_like(like)
        self.push_pay = torch.zeros_like(like)

    def reset(self, indices, geom):
        if self.approach_3d:
            self.initial_approach_m[indices] = geom['approach_m'][indices]
            self.closest_approach_m[indices] = geom['approach_m'][indices]
            self.previous_tip[indices] = geom['tip'][indices]
        else:
            self.score[indices] = geom['score'][indices]
        self.origin[indices] = self.closest[indices] = geom['distance'][indices]
        self.was_on_table[indices] = geom['on_table'][indices]
        for x in (self.staged, self.touched, self.blocked, self.clean_stage, self.pushed_m,
                  self.approach_pay, self.push_pay):
            x[indices] = 0

    def step(self, geom, fresh, active, usable, touch, brush):
        active = active & fresh
        # A premature touch can be followed by a fresh approach from outside the rear edge.
        self.blocked |= active & touch
        self.blocked &= ~(active & ~touch & (geom['gap'] >= .025))
        self.touched |= active & touch
        approaching = active & usable & geom['on_table'] & ~self.staged & ~self.blocked & ~touch
        stage_eligible = approaching
        if self.approach_3d:
            current = geom['approach_m']
            # Use the same waypoint for both poses so paper settling alone cannot earn a payment.
            record_eligible = active
            if 'route_frame' in geom:
                frame = geom['route_frame']
                start = coordinates(self.previous_tip, frame)
                segment_clear = ~intersects(start, geom['route_start'], *frame[2:])
                approaching = approaching & segment_clear
                record_eligible = approaching
                previous = route_length(start, geom['route_goal'], frame)
            else:
                previous = torch.linalg.vector_norm(self.previous_tip-geom['waypoint'], dim=1)
            progress = (torch.minimum(self.closest_approach_m, previous)-current).clamp_min(0)
            advance = torch.where(approaching, progress/self.initial_approach_m.clamp_min(1e-6), 0.)
            self.closest_approach_m = torch.where(record_eligible, torch.minimum(self.closest_approach_m, current),
                                                  self.closest_approach_m)
            self.previous_tip = torch.where(active[:, None], geom['tip'], self.previous_tip)
        else:
            advance = torch.where(approaching, (geom['score']-self.score).clamp_min(0), 0.)
            self.score += advance
        arrived = stage_eligible & geom['ready']
        self.approach_pay = torch.where(fresh, APPROACH_BUDGET*advance + READY_BONUS*arrived, self.approach_pay)
        self.clean_stage |= arrived & ~self.touched
        # Update the frontier even during unqualified motion. Pushing back and forth cannot collect it twice.
        best_delta = (self.closest-geom['distance']).clamp_min(0)
        pushed = torch.where(active & usable & self.was_on_table & self.staged & brush, best_delta, 0.)
        self.pushed_m += pushed
        self.push_pay = torch.where(fresh, PUSH_BUDGET*pushed/self.origin.clamp_min(.025), self.push_pay)
        self.closest = torch.where(active, torch.minimum(self.closest, geom['distance']), self.closest)
        self.was_on_table = torch.where(active, geom['on_table'], self.was_on_table)
        self.staged |= arrived


def install(cls, shape_reward, *, approach_3d=True, edge_waypoint=False):
    if edge_waypoint and not approach_3d:
        raise ValueError("The bristle-edge waypoint requires the 3D approach reward")
    install_height(cls)
    previous_reset = cls._initialize_episode
    previous_reward = cls.compute_dense_reward
    before_control = cls._before_control_step

    def geometry(env):
        paper = env.paper.pose.to_transformation_matrix()
        pan = env.pan.pose.to_transformation_matrix()
        target = pan[:, :2, 3] + (pan[:, :2, :3] @ env._rear_receiving_point)
        vertices = scaled_vertices(env.paper_local_vertices, env.paper_scales)
        offsets = vertices @ paper[:, :3, :3].transpose(1, 2)
        edge = env.layout['desk_center'][1] - env.layout['desk_half_xy'][1]
        return rear_geometry(env.broom.pose.to_transformation_matrix(), paper[:, :3, 3], offsets, target,
                             env._height_head_vertices, env.layout['desk_top_z'], edge, approach_3d=approach_3d,
                             edge_waypoint=edge_waypoint)

    def reset(env, env_idx, options):
        previous_reset(env, env_idx, options)
        if not hasattr(env, '_rear_ledger'):
            env._rear_ledger = StageLedger(env._terminal_reward, approach_3d=approach_3d)
            env._rear_receiving_point = receiving_point(env.sweep_geometry)
            env._rear_raw_touch = torch.zeros_like(env._terminal_paid)
        env._rear_raw_touch[env_idx] = False
        env._rear_ledger.reset(env_idx, geometry(env))

    def before(env):
        before_control(env)
        env._rear_raw_touch.zero_()

    def reward(env, obs, action, info):
        fresh = env.elapsed_steps.reshape(-1).expand(env.num_envs) != env._terminal_step
        active = fresh & ~env._terminal_paid
        base = previous_reward(env, obs, action, info)
        terms = env.reward_terms
        usable = terms['safe'] & terms['clean_held'] & ~terms['failed'] & ~env.direct_touch
        ledger = env._rear_ledger
        geom = geometry(env)
        ledger.step(geom, fresh, active, usable, env._rear_raw_touch | env.direct_touch, env._bristle_contact)
        if approach_3d:
            terms['rear_waypoint_distance_m'] = geom['approach_m']
        terms.update(rear_approach_pay=ledger.approach_pay, rear_push_pay=ledger.push_pay,
                     rear_clean_stage=ledger.clean_stage.clone(), rear_staged=ledger.staged.clone(),
                     rear_push_m=ledger.pushed_m.clone(), rear_gap_m=geom['gap'],
                     rear_raw_touch=env._rear_raw_touch.clone(), rear_brush_now=env._bristle_contact.clone())
        if shape_reward:
            return base + ledger.approach_pay + ledger.push_pay
        return base

    cls._initialize_episode = reset
    cls._before_control_step = before
    cls.compute_dense_reward = reward
