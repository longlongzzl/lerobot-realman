"""Evaluate the unchanged full-task actors from paired, held-out postrelease states."""
import copy
import json
import random

import imageio.v2 as imageio
import numpy as np
import torch

from physical import Physical, ROOT, front_action, front_policy
from scene import Score, free_cabinet, live_grip, make_scene, mapping_error, root_pose, sensor_obs


def load_trained_actor(actor, mode):
    round_id = json.loads((ROOT/'RUN_CONTRACT.json').read_text())['evaluated_round']
    path = ROOT/f'{mode}_actor_r{round_id}.pt'
    actor.actor_mean.load_state_dict(torch.load(path, map_location='cuda', weights_only=True))


@torch.no_grad()
def compare_rewards(env, initial_appearance):
    """Compare the reward PPO saw for acting and for holding the initial targets."""
    b = env.unwrapped
    seed = 761104
    results = {}
    video_traces = {}
    start = None
    for name in ('hold_delta', 'hold_absolute', 'v44_delta', 'v44_absolute', 'trained_delta', 'trained_absolute'):
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        b._appearance_rng.bit_generator.state = copy.deepcopy(initial_appearance)
        obs, info = env.reset(seed=seed, options={'reconfigure': True})
        p = Physical(env)
        absolute = name.endswith('absolute')
        p.absolute.fill_(absolute)
        start_now = torch.cat((b.agent.robot.qpos, b.door.qpos, root_pose(p), b._return_qpos), 1).cpu().numpy()
        if start is None:
            start = start_now
        else:
            np.testing.assert_allclose(start_now, start, rtol=0, atol=1e-6)
        actor = front_policy(env, obs)
        if name.startswith('trained'):
            variant = 'absolute' if absolute else 'current_delta'
            load_trained_actor(actor, variant)
        score = Score(p)
        total = torch.zeros(b.num_envs, device=p.device)
        discounted = torch.zeros_like(total)
        discounted_cost = torch.zeros_like(total)
        frames = []
        video_trace = []
        record = name in ('v44_delta', 'trained_absolute', 'trained_delta')
        for t in range(192):
            before = live_grip(p)
            if name.startswith('hold'):
                action = torch.zeros((b.num_envs, 8), device=p.device)
                if absolute:
                    action[:, -1:] = (before/.455-1).clamp(-1, 1)
            else:
                action = front_action(actor, obs, info)
            obs, native, _, _, info = env.step(action)
            p.max_mapping_error = torch.maximum(p.max_mapping_error, mapping_error(p, before, action))
            metrics, post, body_cost = score.step(p, info)
            pre = native.reshape(-1) - body_cost - .2*(b._drawer_velocity().abs()/.12-1).clamp(0, 4)
            reward = torch.where(score.opened, 1.2+post, pre) + .30*(score.hold >= 10).float()
            total += reward
            discounted += .99**t * reward
            discounted_cost += .99**t * body_cost
            if record and t % 5 == 0:
                # Lane zero is fixed before observing the outcome. All three clips share its reset.
                frames.append(b.render_rgb_array()[0, :, :, :3].byte().cpu().numpy().copy())
                for obj in b._hidden_objects:
                    obj.hide_visual()
                video_trace.append(dict(step=t+1, base_mm=float(score.peaks['base'][0])*1000,
                                        extension_mm=float(metrics['ext'][0])*1000,
                                        grasped=bool(score.grasp[0]), home_error_rad=float(metrics['error'][0])))
        assert float(p.max_mapping_error) < 2e-5
        if frames:
            imageio.mimwrite(ROOT/f'matched_{name}.mp4', frames, fps=4, codec='libx264', ffmpeg_params=['-threads','1'])
            video_traces[name] = video_trace
        results[name] = dict(n=b.num_envs, grasp=int(score.grasp.sum()), moved=int(score.moved.sum()),
                             mean_return=float(total.mean()), mean_discounted_return=float(discounted.mean()),
                             mean_discounted_body_cost=float(discounted_cost.mean()),
                             discounted_returns=discounted.cpu().tolist())
    (ROOT/'reward_audit.json').write_text(json.dumps(results, indent=2))
    (ROOT/'matched_trace.json').write_text(json.dumps(video_traces, indent=2))


@torch.no_grad()
def main():
    free_cabinet(5.)
    seed = 761103
    env = make_scene(16, record=True)
    obs, _ = env.reset(seed=seed)
    b = env.unwrapped
    initial_appearance = copy.deepcopy(b._appearance_rng.bit_generator.state)
    actor = front_policy(env, obs)
    results = {}
    initial = None
    for mode in ('current_delta', 'absolute'):
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        b._appearance_rng.bit_generator.state = copy.deepcopy(initial_appearance)
        env.reset(seed=seed, options={'reconfigure': True})
        p = Physical(env)
        assert not torch.as_tensor(b.door.fixed_root_link).any()
        qualified = np.asarray(json.loads((ROOT/'qualified.json').read_text())['qualified_indices'])
        source = p.bank['source_bank_pick'].cpu().numpy()
        picks = qualified[np.isin(source[qualified], [54, 66])]
        assert len(picks) == 16 and (p.bank['group'][picks] == 4).all()
        p.restore(picks)
        obs, info = sensor_obs(env)
        m = p.metrics()
        valid = ((m['ext'] >= .060) & (m['gap'] >= .080) & (m['clear'] >= .010)
                 & (m['dist'] >= .060) & (m['force'] < .5) & ~m['contact']
                 & ~info['handle_grasped'] & ~info['forbidden_contact_once'] & (m['error'] > .15))
        start = torch.cat((b.agent.robot.qpos, b.agent.robot.qvel, b.door.qpos, root_pose(p),
                           b._return_qpos, m['gap'][:, None], m['error'][:, None]), dim=1).cpu().numpy()
        if initial is None:
            initial = start
        else:
            np.testing.assert_allclose(start, initial, atol=1e-4, rtol=0)
        score = Score(p, opened=valid, released=valid)
        p.absolute.fill_(mode == 'absolute')
        load_trained_actor(actor, mode)
        frames, trace = [], []
        joint_positions, arm_targets, policy_actions = [], [], []
        home = b._return_qpos.cpu().numpy().copy()
        initial_target = p.arm._target_qpos.cpu().numpy().copy()
        for t in range(240):
            action = front_action(actor, obs, info)
            before = live_grip(p)
            obs, _, _, _, info = env.step(action)
            p.max_mapping_error = torch.maximum(p.max_mapping_error, mapping_error(p, before, action))
            m, _, _ = score.step(p, info)
            joint_positions.append(b.agent.robot.qpos[:, :7].cpu().numpy().copy())
            arm_targets.append(p.arm._target_qpos.cpu().numpy().copy())
            policy_actions.append(action.cpu().numpy().copy())
            trace.append(torch.stack((m['error'], m['gap'], m['force'], m['speed'], score.hold,
                                      score.moved, score.bad, score.peaks['rail_slide']), 1).cpu().numpy())
            if t % 5 == 0:
                frames.append(b.render_rgb_array()[:, :, :, :3].byte().cpu().numpy().copy())
                for obj in b._hidden_objects:
                    obj.hide_visual()
        assert float(p.max_mapping_error) < 2e-5
        valid_cpu = valid.cpu().numpy()
        final = (valid & (score.hold >= 10)).cpu().numpy()
        history = np.stack(trace)
        picked = np.flatnonzero(final)
        if not len(picked):
            picked = np.flatnonzero(valid_cpu)
        if len(picked):
            lane = int(picked[0])
            imageio.mimwrite(ROOT/f'tail_{mode}_lane{lane}.mp4', [f[lane] for f in frames], fps=4,
                              codec='libx264', ffmpeg_params=['-threads', '1'])
        if valid_cpu.any():
            same_lane = int(np.flatnonzero(valid_cpu)[0])
            imageio.mimwrite(ROOT/f'tail_{mode}_matched.mp4', [f[same_lane] for f in frames], fps=4,
                              codec='libx264', ffmpeg_params=['-threads', '1'])
        results[mode] = dict(candidates=len(picks), valid=int(valid.sum()), final=int(final.sum()),
                             moved=int((valid & score.moved).sum()), ever=int((valid & score.ever).sum()),
                             joint_home_end=int((valid & (m['error'] <= .15)).sum()),
                             live_grip_target_max_error_rad=float(p.max_mapping_error))
        np.savez_compressed(ROOT/f'tail_{mode}.npz', history=history, start=start, picks=picks,
                            valid=valid_cpu, final=final, home=home, initial_target=initial_target,
                            joints=np.stack(joint_positions), targets=np.stack(arm_targets), actions=np.stack(policy_actions),
                            columns=['home_error', 'gap','force','speed',
                            'hold','moved','bad','rail_slide'])
    (ROOT/'tail_results.json').write_text(json.dumps(results, indent=2))
    print(results, flush=True)
    compare_rewards(env, initial_appearance)
    env.close()


if __name__ == '__main__':
    main()
