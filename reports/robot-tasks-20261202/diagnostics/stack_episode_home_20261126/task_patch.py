"""Isolated candidate: absolute gripper, reset curriculum, released stack + HOME.

No simulator is imported at module import. Native qualification is mandatory.
"""
import json
import os
from pathlib import Path
import torch
from episode_home import read_placed_home, stable_home_reward

ENVIRONMENTS = []
HOME_L2 = .20
HOME_VELOCITY = .20
HOME_STEPS = 10


class HomeCounter:
    def __init__(self, n, device):
        self.count = torch.zeros(n, dtype=torch.long, device=device)
        self.last = torch.full((n,), -1, dtype=torch.long, device=device)

    def reset(self, idx):
        self.count[idx] = 0
        self.last[idx] = -1

    def update(self, step, eligible):
        fresh = step != self.last
        continuous = step == self.last + 1
        # reset observation t=0 never earns one of the ten controlled steps.
        value = torch.where(eligible & (step > 0),
                            torch.where(continuous, self.count + 1, 1), 0)
        self.count = torch.where(fresh, value, self.count)
        self.last = torch.where(fresh, step, self.last)
        return self.count >= HOME_STEPS


def ordered_rows(targets, rows):
    """Scene.set_sim_state converts env_idx to an ascending boolean mask."""
    if len(targets) != len(rows) or len(set(targets.tolist())) != len(targets):
        raise ValueError('restore ids must be unique and paired with rows')
    order = targets.argsort()
    return targets[order], rows[order]


def home_eligibility(stack_stable_released, qpos, qvel, rest):
    distance = torch.linalg.vector_norm(qpos[:, :7] - rest, dim=-1)
    speed = qvel[:, :7].abs().amax(-1)
    return stack_stable_released & (distance < HOME_L2) & (speed < HOME_VELOCITY), distance, speed


def require_full_reset(options, n, device):
    if 'env_idx' not in options:
        return
    idx=torch.as_tensor(options['env_idx'],device=device)
    if idx.dtype==torch.bool:
        if idx.numel()!=n:
            raise RuntimeError('invalid full-reset boolean mask')
        idx=torch.where(idx)[0]
    if idx.numel()!=n or not torch.equal(idx.sort().values,torch.arange(n,device=device)):
        raise RuntimeError('candidate requires full resets, no cross-lane settling')


def install(cls, bank_path):
    """Call on a process-private task class, after standard DR patches."""
    if getattr(cls, '_abs_home_installed', False):
        raise RuntimeError('task patch installed twice')
    cls._abs_home_installed = True
    original_init = cls._initialize_episode
    original_reset = cls.reset
    original_eval = cls.evaluate
    original_obs_extra = cls._get_obs_extra
    original_reward = cls.compute_dense_reward

    def initialize(self, idx, options):
        original_init(self, idx, options)
        if not hasattr(self, '_home_counter'):
            self._home_counter = HomeCounter(self.num_envs, self.device)
            self._start_kind = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._episode_home_qpos = torch.empty(self.num_envs, 7, device=self.device)
            ENVIRONMENTS.append(self)
        self._episode_home_qpos[idx] = self.agent.robot.get_qpos()[idx, :7]
        self._home_counter.reset(idx)
        self._start_kind[idx] = 0
        if not getattr(self, '_new_curriculum', False):
            return
        if not hasattr(self, '_new_bank'):
            self._new_bank = torch.load(bank_path, map_location=self.device, weights_only=False)
        bank = self._new_bank
        u = torch.rand(len(idx), device=self.device)
        # 0 natural, 1 physically empty-closed, 2 released stack away from HOME.
        kinds = torch.where(u < .5, 0, torch.where(u < .8, 1, 2))
        if getattr(self, '_evaluation_empty_only', False):
            kinds = torch.ones_like(kinds)
        self._start_kind[idx] = kinds
        for kind in (1, 2):
            target = idx[kinds == kind]
            if not len(target):
                continue
            pool = torch.where(bank['category'] == 1)[0]
            if kind == 1:
                error = (self.cube_half_sizes[target, None] - bank['half'][pool][None]).abs()
                nearest = error.min(1).values
                if not bool((nearest < .001).all()):
                    raise RuntimeError('no original 1mm geometry-compatible empty state')
                chosen = pool[torch.multinomial((error <= nearest[:, None] + .0002).float(), 1).squeeze(1)]
            else:
                if not hasattr(self, '_placed_bank'):
                    path = Path(bank_path).parent / 'placed_bank.pt'
                    self._placed_bank = torch.load(path, map_location=self.device, weights_only=False)
                    self._placed_home_qpos = read_placed_home(path, self._placed_bank, self.device)
                pb = self._placed_bank
                assert torch.allclose(self.agent.robot.get_qlimits()[0,:7],pb['arm_limits'],atol=1e-6,rtol=0), 'placed qnorm inversion limits differ from native robot'
                error = (self.cube_half_sizes[target,None]-pb['half'][None]).abs()
                nearest = error.min(1).values
                assert bool((nearest<.001).all()), 'no compatible released-stack snapshot'
                picked = torch.multinomial((error <= nearest[:,None]+.0002).float(),1).squeeze(1)
                picked = picked[target.argsort()]
                # Root frame only comes from the original same-robot template.
                chosen = torch.zeros(len(target),dtype=torch.long,device=self.device)
            target, chosen = ordered_rows(target, chosen)
            state = {a: {b: torch.stack([bank['states'][int(j)][a][b] for j in chosen])
                         for b in bank['states'][0][a]} for a in bank['states'][0]}
            state['actors'] = {n: x for n, x in state['actors'].items()
                               if n in (self.cube_a.name, self.cube_b.name)}
            state['articulations'] = {n: x for n, x in state['articulations'].items()
                                      if n == self.agent.robot.name}
            diff = self.cube_half_sizes[target] - bank['half'][chosen]
            a, b = state['actors'][self.cube_a.name], state['actors'][self.cube_b.name]
            a[:, 2] += diff
            b[:, 2] = self.target_cuboid_half_height[target]
            a[:, 7:] = 0
            b[:, 7:] = 0
            packed = state['articulations'][self.agent.robot.name]
            if packed.shape[-1] != 39:
                raise RuntimeError('expected root13 + qpos13 + qvel13 layout')
            packed[:, 26:] = 0
            if kind == 2:
                # Reset-only placement. It is never counted as an autonomous stack.
                b[:, :2] = pb['target_xy'][picked]
                a[:, :2] = b[:, :2]
                a[:, 2] = b[:, 2] + self.target_cuboid_half_height[target] + self.cube_half_sizes[target] + .0005
                a[:, 3:7] = 0
                a[:, 3] = 1
                # Native normal reset supplies the mutually consistent open linkage.
                packed[:, 13:20] = pb['arm'][picked]
                packed[:, 20:26] = self.agent.robot.get_qpos()[target, 7:13]
                self._episode_home_qpos[target] = self._placed_home_qpos[picked]
                d = torch.linalg.vector_norm(packed[:, 13:20] - self._episode_home_qpos[target], dim=-1)
                if not bool((d > .35).all()):
                    raise RuntimeError('placed curriculum would start at HOME')
            self.scene.set_sim_state(state, target)
        self.agent.controller.reset()
        for controller in self.agent.controller.controllers.values():
            if hasattr(controller, 'set_drive_targets'):
                controller.set_drive_targets(controller._target_qpos)

    def evaluate(self):
        info = original_eval(self)
        stack_ok = info['placed_after_release'] & info['cubeA_is_stable']
        qpos = self.agent.robot.get_qpos()
        eligible, distance, speed = home_eligibility(
            stack_ok, qpos, self.agent.robot.get_qvel(), self._episode_home_qpos)
        error = (qpos[:, :7] - self._episode_home_qpos).abs()
        info['home_actual_mean_abs'] = error.mean(-1)
        info['home_actual_max_abs'] = error.amax(-1)
        info['stack_success_original'] = info['success'].clone()
        info['home_actual_l2'] = distance
        info['home_actual_max_speed'] = speed
        info['success'] = self._home_counter.update(self.elapsed_steps, eligible)
        info['home_streak'] = self._home_counter.count.clone()
        info['curriculum_start_kind'] = self._start_kind.clone()
        return info

    def obs_extra(self, info):
        obs = original_obs_extra(self, info)
        if hasattr(self, '_episode_home_qpos'):
            obs['dist_to_rest_qpos'] = self._get_arm_target_qpos() - self._episode_home_qpos
        return obs

    def reset(self, *args, **kwargs):
        if not getattr(self, '_new_curriculum', False):
            return original_reset(self, *args, **kwargs)
        require_full_reset(kwargs.get('options') or {},self.num_envs,self.device)
        log = Path(os.environ['STACK_LOG']).parent / 'curriculum_resets.jsonl'
        # A failed placement is an invalid reset, not a training transition.
        # Rebuild the full batch with a fresh seed and apply the same criteria.
        for attempt in range(4):
            if attempt == 0:
                _, reset_info = original_reset(self, *args, **kwargs)
                seed = kwargs.get('seed')
            else:
                seed = int(torch.randint(0, 2**31-1, (), device=self.device).item())
                options = dict(kwargs.get('options') or {}, reconfigure=True)
                options.pop('env_idx', None)
                _, reset_info = original_reset(self, seed=seed, options=options)
            self.scene.px.gpu_apply_articulation_target_position()
            self.scene._gpu_apply_all()
            settled_steps = 0
            for _ in range(40):
                for _ in range(3):
                    self.scene.step()
                    self.scene._gpu_fetch_all()
                    settled_steps += 1
                probe = self.get_info()
                placed = self._start_kind == 2
                valid = probe['placed_after_release'] & probe['cubeA_is_stable']
                if bool(valid[placed].all()):
                    break
            self._home_counter.reset(torch.arange(self.num_envs, device=self.device))
            info = self.get_info()
            info['reconfigure'] = reset_info.get('reconfigure', False)
            event = dict(attempt=attempt+1, seed=str(seed), uncharged_as_model_steps=True,
                         extra_scene_substeps=settled_steps, lane_physics=settled_steps*self.num_envs)
            try:
                counts = validate_native_starts(self, info)
            except AssertionError as error:
                with log.open('a') as stream:
                    stream.write(json.dumps(dict(event, accepted=False, reason=str(error)))+'\n')
                if attempt == 3:
                    raise
                continue
            obs = self.get_obs(info)
            info = self._append_visual_info(obs, info)
            with log.open('a') as stream:
                stream.write(json.dumps(dict(event, accepted=True, counts=counts))+'\n')
            return obs, info

    def reward(self, obs, action, info):
        # Do not let the old success=9 override the HOME shaping branch.
        native_info = dict(info, success=torch.zeros_like(info['success']))
        value = original_reward(self, obs=obs, action=action, info=native_info)
        ordinary = ~(info['is_cubeA_grasped'] | info['release_ready'] | info['placed_after_release'])
        closed = 1 - self._compute_gripper_open_reward()
        value = value - ordinary.float() * closed
        # Neither opening nor closing empty fingers earns a positive bonus.
        # Continuous HOME shaping exists only while the released stack is stable.
        placed = info['placed_after_release'] & info['cubeA_is_stable']
        home_reward = stable_home_reward(info['home_actual_mean_abs'], info['touching_table'])
        value = torch.where(placed, home_reward, value)
        return torch.where(info['success'], torch.full_like(value, 12.), value)

    cls._initialize_episode = initialize
    cls.reset = reset
    cls.evaluate = evaluate
    cls._get_obs_extra = obs_extra
    cls.compute_dense_reward = reward


def validate_native_starts(env, info):
    """Must be called after physical settling, not against stale reset contacts."""
    kind = env._start_kind
    empty = kind == 1
    placed = kind == 2
    if bool(placed.any()):
        valid = info['placed_after_release'] & info['cubeA_is_stable']
        if not bool(valid[placed].all()):
            bad=torch.where(placed & ~valid)[0]
            raise AssertionError(dict(message='released-stack reset invalid',lanes=bad.tolist(),
              predicates={k:info[k][bad].tolist() for k in ['cubeA_on_cubeB','cubeA_is_stable',
                'robot_touching_cubeA','goal_cube_toppled','cubeA_height_error','cubeA_to_target_xy_dist']},
              cube_linear_velocity=env.cube_a.linear_velocity[bad].tolist(),
              cube_angular_velocity=env.cube_a.angular_velocity[bad].tolist()))
    closure = env.agent.robot.get_qpos()[:, [7, 9]].amin(-1) / .91
    if bool(empty.any()):
        assert bool((closure[empty] >= .9).all()), 'empty curriculum not physically closed'
        assert not bool(info['is_cubeA_grasped'][empty].any()), 'empty curriculum has a grasp'
        assert not bool(info['robot_touching_cubeA'][empty].any()), 'empty curriculum has contact'
        assert not bool(info['touching_table'][empty].any()), 'empty curriculum touches table'
    if bool(placed.any()):
        assert bool((info['placed_after_release'] & info['cubeA_is_stable'])[placed].all())
        assert bool((info['home_actual_l2'][placed] > .35).all()), 'trivial placed-at-HOME reset'
        assert not bool(info['success'][placed].any())
    return {'normal':int((kind == 0).sum()), 'empty_closed':int(empty.sum()),
            'placed_away_from_home':int(placed.sum())}
