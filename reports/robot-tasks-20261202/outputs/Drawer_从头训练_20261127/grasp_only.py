"""Train a single absolute-gripper actor to acquire and sustain bilateral handle contact."""
import json

import imageio.v2 as imageio
import numpy as np
import torch

from curriculum import DrawerCurriculum
from drawer_v39_snapshot import grasp_state_terms
from grasp_timing import closing_readiness, premature_close_cost
from physical import ROOT, read
from scene import pose_delta, root_pose


def geometry(b):
    handle = b._get_handle_query_pos()
    left, right = b.agent.finger1_pad.pose.p, b.agent.finger2_pad.pose.p
    matrix = b.handle_link.pose.to_transformation_matrix()
    offset = (left + right) / 2 - handle
    height = (offset * matrix[:, :3, 2]).sum(1)
    readiness = closing_readiness(left, right, handle, matrix[:, :3, 0],
                                  b.agent.robot.links_map['gripper_base_link'].pose.p)
    return offset.norm(dim=1), height, readiness


def grasp_reward(before, after, gap, jaw_command, before_held, held, clean, first_stable):
    distance, height, ready = before
    new_distance, new_height, new_ready = after
    # Credit both reaching and correcting the vertical miss once in the last 12 cm.
    def approach(d, z):
        near = (1 - d / .12).clamp(0, 1)
        return -15*d + near*(1 - (z.abs()/.06).clamp(max=1))
    reach = approach(new_distance, new_height) - approach(distance, height)
    reach = torch.where(before_held | held, 0., reach)
    # Between the pads the target is to squeeze. Before insertion a 35 mm gap
    # allows the crossbar to enter. All eight motor commands still come from PPO.
    drive = .455 * (1 + jaw_command.clamp(-1, 1))
    squeeze = torch.where(before_held, 1., ready)
    too_open = ((.865 - drive)/.41).clamp(0, 1)
    near = (1 - distance/.12).clamp(0, 1)
    aperture_error = ((gap-.035).abs()/.035).clamp(max=1)
    pre_cost = (1-squeeze)*near*.04*aperture_error
    pre_cost += premature_close_cost(ready, jaw_command, gap) * (~before_held & ~held)
    reward = reach + .4*(new_ready-ready)*(~before_held & ~held)
    reward += .28*held + 2.0*first_stable - .12*squeeze*too_open - pre_cost
    return torch.where(clean, reward, 0.)


def v44_grasp_reward(distance, gap, held, clean, first_grasp, first_stable):
    terms = grasp_state_terms(gap, distance)
    empty_close = (~held) & (distance < .080) & (gap < .014)
    approach = (terms['reach'] + terms['aperture_reward'] - .5*empty_close) / 12.
    # V44 pays sustained physical contact and a one-time acquisition event.
    # The only completion event here is the 20-control clean hold.
    reward = torch.where(held, 4./12., approach) + (2./12.)*first_grasp + 2.*first_stable
    return torch.where(clean, reward, 0.)


class StableGrasp(DrawerCurriculum):
    def __init__(self, env):
        super().__init__(env)
        self.practice = read('grasp_practice.json')
        self.v44_front = read('RUN_CONTRACT.json').get('approach_reward')=='v44_native_pregrasp'
        self.practice_controls = 32 if self.v44_front else 320
        # Count controls, not resets: half natural, a quarter per practice group.
        self.schedule = (0,) + (3, 1)*(320//self.practice_controls) + (0,)

    def select_start(self):
        kind = self.schedule[self.resets % len(self.schedule)] if self.training else 0
        if kind == 0:
            return kind, None
        picks = np.asarray(self.practice['held' if kind==1 else 'ready_unheld'])
        sources = self.p.bank['source_bank_pick'].cpu().numpy()
        picks = picks[~np.isin(sources[picks], [54, 66])]
        assert len(picks) and np.isin(picks, self.qualified).all()
        return kind, self.rng.choice(picks, self.b.num_envs)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.before = geometry(self.b)
        self.initial_held = info['handle_grasped'].clone()
        self.initial_ready = self.before[2] >= .5
        self.bad |= info['forbidden_contact']
        self.streak = torch.zeros_like(self.clean_hold)
        self.longest = self.streak.clone()
        self.ever_held = torch.zeros_like(self.bad)
        self.closest = self.before[0].clone()
        self.clean_near = torch.zeros_like(self.bad)
        self.valid_controls = torch.zeros_like(self.streak)
        self.horizon = self.practice_controls if self.training and self.kind else 320
        return obs, info

    def step(self, action):
        self.valid_controls += ~self.outside
        obs, _, _, truncated, info = self.env.step(action)
        self.elapsed += 1
        after = geometry(self.b)
        pose = root_pose(self.p)
        shift, tilt = pose_delta(pose, self.origin)
        self.bad |= (info['forbidden_contact_once'] | (shift>.010) | (tilt>np.deg2rad(3))
                     | ((pose[:,2]-self.origin[:,2])>.005))
        escaped = (shift>.10) | (tilt>np.deg2rad(20))
        crossed = escaped & ~self.outside
        self.outside |= escaped
        held = info['handle_grasped']
        self.streak = torch.where(held & ~self.bad, self.streak+1, 0)
        first_stable = (self.streak==20) & (self.longest<20)
        self.longest = torch.maximum(self.longest, self.streak)
        first_grasp = held & ~self.initial_held & ~self.ever_held
        self.ever_held |= held & ~self.bad
        self.closest = torch.minimum(self.closest, after[0])
        self.clean_near |= (after[0]<=.03) & ~self.bad
        if self.v44_front:
            reward = v44_grasp_reward(after[0], self.b._finger_gap(), held, ~self.bad, first_grasp, first_stable)
        else:
            reward = grasp_reward(self.before, after, self.b._finger_gap(), action[:, -1],
                                  self.previous_grasp, held, ~self.bad, first_stable)
        reward -= .45*info['forbidden_contact'] + .08*((shift-.004)/.010).clamp(0, 3)
        reward = torch.where(self.outside, -2.*crossed.float(), reward)
        self.previous_grasp = held.clone()
        self.before = after
        success = self.streak>=20
        info.update(success=success, success_once=self.longest>=20, workspace_failure=self.outside.clone())
        if not self.training and self.elapsed%4==0:
            camera = next(iter(obs['sensor_data'].values()))
            self.frames.append(camera['rgb'][..., :3].byte().cpu().numpy().copy())
        if self.elapsed==self.horizon:
            # Truncate together so the vector wrapper records final observations
            # and PPO bootstraps valid time limits before sampling fresh starts.
            truncated = torch.ones_like(success)
            row = dict(group=self.kind, n=self.b.num_envs, initial_held=int(self.initial_held.sum()),
                       initial_ready_unheld=int((self.initial_ready & ~self.initial_held).sum()),
                       clean_contact=int(self.ever_held.sum()), clean_hold_1s=int((self.longest>=20).sum()),
                       newly_held_1s=int(((self.longest>=20) & ~self.initial_held).sum()),
                       clean_hold_at_end=int(success.sum()), longest_controls=int(self.longest.max()),
                       closest_median_mm=float(self.closest.median()*1000), episode_batch=self.resets,
                       clean_within30mm=int(self.clean_near.sum()), controls_per_env=self.elapsed,
                       valid_workspace_samples=int(self.valid_controls.sum()))
            if not self.training:
                lane = int(self.longest.argmax())
                row.update(video=f'natural_{self.resets:04d}_lane{lane}.mp4', video_lane=lane)
                imageio.mimwrite(ROOT/row['video'], [f[lane] for f in self.frames], fps=5, codec='libx264',
                                 ffmpeg_params=['-threads','1'])
            with (ROOT/('rollouts.jsonl' if self.training else 'natural_eval.jsonl')).open('a') as f:
                f.write(json.dumps(row)+'\n')
        # Continue the episode to measure whether the policy also retains contact.
        return obs, reward, torch.zeros_like(success), truncated, info
