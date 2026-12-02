"""One fresh image-reviewed pick/place simulation chain, <=104 transitions, zero updates."""
import ast, copy, hashlib, inspect, json, math, os, random, sys, time, traceback, types
from pathlib import Path
from typing import Optional
W = Path(__file__).resolve().parent
B = Path('/home/lpy/claude_exp/target_static_r7_tripwire_20261109/target_grasp_r7')
SEED = 111005
CAP = 104
PICK_CAP = 64
PLACE_CAP = 40
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(name, value):
    p = W / name
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(t, p)

def append(name, value):
    with (W / name).open('a') as f:
        f.write(json.dumps(value, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())

def proc(pid):
    a = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=pid, birth=a[19], ppid=int(a[1]))

def main():
    from target_regression_io import require_grant, SceneMeter, Frames, marker
    require_grant(W)
    assert not (W / 'STARTED.json').exists()
    write('STARTED.json', dict(at=time.time(), process=proc(os.getpid()), cap=CAP, optimizer_updates=0))
    claim = json.loads((W.parent / 'control/NATIVE_CLAIM.json').read_bytes())
    parent = proc(os.getppid())
    assert parent['pid'] == claim['guard_pid'] and parent['birth'] == claim['guard_birth'] and (os.environ['CUDA_VISIBLE_DEVICES'] == claim['gpu_uuid'])
    assert str(W.parent / 'control/target_dynamic_original_queue.py').encode() in Path('/proc', str(parent['pid']), 'cmdline').read_bytes().split(b'\x00')
    pins = json.loads((W / 'INPUT_PINS.json').read_bytes())

    def verify():
        for p, h in pins.items():
            assert sha(p) == h, p
    verify()
    start = time.monotonic()
    sys.path.insert(0, str(B))
    sys.path.insert(0, str(W))
    import linux_runner as old
    old.package_check()
    mapping, paths = old.resolve_inputs(B.parent / 'mapping.main.json')
    os.environ['MS_ASSET_DIR'] = mapping['assets']['ms_asset_dir']
    import numpy as np, torch
    from torch.distributions.normal import Normal
    torch.set_num_threads(2)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    from target_runtime_overlay import install
    overlay = install(B, mapping['runtime_root'], mapping)
    sys.path.insert(0, str(B / 'source'))
    from chain_env import Chain
    from static_capture import StaticCapture, snapshot, digest
    from legacy_contract import states
    import target_dynamic_contract as dc
    from target_context_selection import check_initial_roi_geometry, check_reviewed_initial_packet
    assert CAP == PICK_CAP + PLACE_CAP == 104
    from target_return_recorder import record_native_return

    def no_update(*a, **k):
        raise RuntimeError('training prohibited')
    torch.Tensor.backward = no_update
    torch.autograd.backward = no_update
    torch.optim.Optimizer.__init__ = no_update

    def serial(v):
        if torch.is_tensor(v):
            if v.numel() > 8192:
                a = v.detach().cpu().contiguous().numpy()
                return dict(shape=list(a.shape), dtype=str(a.dtype), sha256=hashlib.sha256(a.tobytes()).hexdigest(), pixels_omitted=True)
            return v.detach().cpu().tolist()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, dict):
            return {str(k): serial(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [serial(x) for x in v]
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        raise TypeError(type(v).__name__)

    def safe():
        assert time.monotonic() - start < 1100 and (not (W / 'stop_request.json').exists()), 'manual/operator stop: reselect requires new reviewed frozen frame; never automatic identity acceptance'
        assert sum((p.stat().st_size for p in W.rglob('*') if p.is_file())) < 100000000
    from mani_skill.envs.scene import ManiSkillScene
    meter = SceneMeter(W)
    meter.install(ManiSkillScene)
    frames = Frames(W)

    class SingleScene(Chain):
        resets = 0

        def reset(self, *a, **k):
            assert self.resets == 0, 'postconstruction reset forbidden'
            self.resets += 1
            k['seed'] = SEED
            return super().reset(*a, **k)
    cfg = json.loads((B / 'source/place_only_config.json').read_bytes())
    cfg.pop('max_episode_steps', None)
    for key in ('background_images_dir', 'greenscreen_overlay_path', 'reset_state_path_grasped'):
        cfg[key] = mapping['assets'][key]
    meter.constructor_attempt()
    u = SingleScene(num_envs=1, obs_mode='rgb+segmentation', render_mode='all', sim_backend='physx_cuda', control_mode='pd_joint_target_delta_pos', reconfiguration_freq=0, **cfg)
    try:
        meter.constructor_return()
        assert u.resets == 1 and float(u.reset_state_ratio) == 0 and (not bool(u.in_place.any())) and (list(u._episode_seed) == [SEED])
        from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper
        wrap = object.__new__(Flatten_Multi_RGBDObservationWrapper)
        wrap.base_env = u
        wrap.include_rgb = True
        wrap.include_depth = False
        wrap.include_state = True
        wrap.sep_depth = True
        obs = wrap.observation(copy.deepcopy(u._init_raw_obs))
        info = u.get_info()
        rest = u.rest_qpos[:7].detach().cpu().clone()
        dc.check_state(obs, snapshot(u), rest)
        tree = ast.parse((B / 'source/ppo_rgb.py').read_text())
        classes = {'ROIPredictor', 'DualRoIAttnEncoderNCHW', 'AttnConvEncoderNCHW', 'NatureCNN', 'Agent'}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name != 'train' or (isinstance(n, ast.ClassDef) and n.name in classes)]
        ns = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, np=np, math=math, copy=copy, Optional=Optional, Normal=Normal, os=os, Path=Path, __name__='native_frozen_legacy')
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'legacy_ppo_definitions', 'exec'), ns)
        agents = {}
        fake = types.SimpleNamespace(unwrapped=types.SimpleNamespace(single_action_space=types.SimpleNamespace(shape=(8,))))
        for name, dim in (('pick', 22), ('place', 24)):
            sample = dict(obs, state=obs['state'][:, :dim])
            agent = ns['Agent']('softmax', 0.2, fake, sample_obs=sample, net_type='4', choice=10, tcl_choice=5, device=u.device, z_detach=False, private_dim=21, search_entropy=1, act_type=1, critic_use_pi=True, roi_keys=('gripper', 'cube_a', 'cube_b')).to(u.device)
            agent.load_state_dict(torch.load(paths[name], map_location=u.device, weights_only=True), strict=True)
            agents[name] = agent.eval().requires_grad_(False)
        model_before = {k: digest({n: t.detach().cpu() for n, t in v.state_dict().items()}) for k, v in agents.items()}

        def bind(label, fn):
            f = getattr(fn, '__func__', fn)
            p = Path(inspect.getsourcefile(f))
            src = inspect.getsource(f)
            return dict(label=label, path=str(p), file_sha256=sha(p), qualname=f.__qualname__, source_sha256=hashlib.sha256(src.encode()).hexdigest(), source=src)
        bindings = []
        for cls in type(u).__mro__:
            if cls is SingleScene:
                continue
            for n in ('_initialize_episode', 'step', 'evaluate', 'compute_dense_reward', '_get_obs_agent', '_get_obs_extra', 'select_place'):
                if n in cls.__dict__:
                    bindings.append(bind(cls.__name__ + '.' + n, cls.__dict__[n]))
        for name, c in u.agent.controller.controllers.items():
            bindings.append(bind('controller.' + name, c.set_action))
        bindings.append(bind('agent.is_grasping', u.agent.is_grasping))
        write('FLOW.json', dict(rest_qpos=serial(u.rest_qpos), cube_half_sizes=serial(u.cube_half_sizes), process=proc(os.getpid()), overlay=overlay, seed=SEED, bindings=bindings, controllers={n: dict(indices=serial(c.active_joint_indices), config={k: serial(getattr(c.config, k)) for k in ('lower', 'upper', 'use_delta', 'use_target', 'normalize_action') if hasattr(c.config, k)}) for n, c in u.agent.controller.controllers.items()}, checkpoints={k: dict(path=p, sha256=sha(p), tensor_sha256=model_before[k], tensor_count=len(agents[k].state_dict())) for k, p in paths.items()}, scope='Initial independent image review plus controlled single-object physics chain; intermediate frames are not independently operator-reviewed or a perception benchmark'))
        ledger = dict(cap=CAP, attempted=0, completed=0, policy=0, optimizer_updates=0)
        write('BUDGET.json', ledger)

        def wait_file(name, limit=240):
            until = time.monotonic() + limit
            while not (W / name).exists():
                safe()
                assert time.monotonic() < until, 'review deadline ' + name
                time.sleep(0.2)
            return json.loads((W / name).read_bytes())

        def capture(label):
            cap = StaticCapture(u, agents['pick'], scene_id=W.parent.name, epoch=0, pick_sha=sha(paths['pick'])).capture([0, 0, 128, 128], [0, 0, 128, 128])
            (W / (label + '.rgb')).write_bytes(cap['rgb'])
            from PIL import Image
            Image.frombytes('RGB', (128, 128), cap['rgb']).save(W / (label + '.png'))
            packet = cap['packet']
            packet['frame'][3] = 1 if label == 'selection' else 2
            params = {k: serial(v) for k, v in u._sensors['base_camera'].get_params().items() if k in ('intrinsic_cv', 'extrinsic_cv')}
            write(label + '.json', dict(packet=packet, packet_sha256=hashlib.sha256(json.dumps(packet, sort_keys=True, separators=(',', ':')).encode()).hexdigest(), snapshot=serial(cap['snapshot']), camera=params, ledger=ledger, receipt=cap['receipt']))
            _, state = states(cap['snapshot'], rest)
            o = dict(state=state.to(u.device), rgb_0=torch.from_numpy(np.frombuffer(cap['rgb'], dtype=np.uint8).copy().reshape(1, 128, 128, 3)).to(u.device))
            return (cap, o)
        cap, obs = capture('selection')
        geometry = check_initial_roi_geometry(json.loads((W / 'selection.json').read_bytes()), float(u.cube_half_sizes[0]))
        write('GEOMETRY_PRECHECK.json', geometry)
        write('PHASE.json', dict(phase='awaiting_selection_review', ledger=ledger))
        request = wait_file('SELECTION_REVIEW.json')
        assert request['review'].get('box_semantics') == 'visible_object_bounds'
        geometry = check_reviewed_initial_packet(cap['rgb'], json.loads((W / 'selection.json').read_bytes()), request, float(u.cube_half_sizes[0]))
        write('GEOMETRY_ENTRY_ACCEPTANCE.json', geometry)
        selected = dc.reviewed_selection(cap['rgb'], cap['packet'], request)
        negatives = dc.negative_selection_checks(cap['rgb'], cap['packet'], request)
        assert selected['fixed_source_context_padding_pixels'] == 3 and geometry['image_gate'] == selected
        assert digest(snapshot(u)) == cap['packet']['physical_sha256']
        roi = selected['model_yxyx']
        write('SELECTION_ACCEPTANCE.json', dict(selection=selected, negative_metadata_cases=negatives, scope='Real initial single-object image reviewed by main; mutations are metadata rejection checks, not actual occlusion/multiobject scenes', environment_steps_before=ledger['completed']))
        controls = []
        rewards = []
        for name, c in u.agent.controller.controllers.items():
            orig = c.set_action

            def observe(self, action, _orig=orig, _name=name):
                before = serial(dict(qpos=self.qpos, target=getattr(self, '_target_qpos', None), action=action))
                result = _orig(action)
                controls.append(dict(name=_name, before=before, after=serial(dict(qpos=self.qpos, target=getattr(self, '_target_qpos', None)))))
                return result
            c.set_action = types.MethodType(observe, c)
        original_reward = u.compute_dense_reward

        def reward(self, o, action, i):
            result = original_reward(o, action, i)
            rewards.append(serial(dict(action=action, info=i, reward=result)))
            return result
        u.compute_dense_reward = types.MethodType(reward, u)
        phase = 'pick'
        phase_steps = 0
        handoff = None
        once = False
        native_terminal = None
        stop_reason = None
        info = u.get_info()
        private = ns['get_infos']('RM75StackCube-v1', info)
        (W / 'frames').mkdir()
        while True:
            safe()
            pre = snapshot(u)
            dc.check_state(obs, pre, rest)
            if phase == 'pick' and int(info['grasp_lift_hold_steps'][0]) >= 10:
                cap, before_obs = capture('handoff')
                write('PHASE.json', dict(phase='awaiting_goal_review', ledger=ledger))
                goal = wait_file('GOAL_REVIEW.json')
                assert goal['packet_sha256'] == hashlib.sha256(json.dumps(cap['packet'], sort_keys=True, separators=(',', ':')).encode()).hexdigest() and goal['reviewer'] == 'Codex main assistant'
                assert digest(snapshot(u)) == cap['packet']['physical_sha256']
                before = snapshot(u)
                native_handoff = u.select_place(torch.tensor([goal['roi_yxyx']], device=u.device), torch.tensor([0], device=u.device))
                info = u.get_info()
                obs = wrap.observation(u.get_obs(info))
                private = ns['get_infos']('RM75StackCube-v1', info)
                after = snapshot(u)
                assert not bool(u._goal_roi_pending.any())
                roi = u._goal_roi[0].detach().cpu().tolist()
                handoff = dc.validate_handoff(before, after, before_obs, obs, rest, u.selected_xy[0].detach().cpu(), u.goal_marker_actual_bbox[0].detach().cpu().tolist(), roi)
                handoff.update(step=ledger['completed'], native=native_handoff, goal_review=goal, before=serial(before), after=serial(after), private=serial(private), initial_place_obs=serial(obs))
                write('HANDOFF_ACCEPTANCE.json', handoff)
                phase = 'place'
                phase_steps = 0
                pre = after
            raw = obs['rgb_0'].detach().cpu().contiguous().numpy().tobytes()
            frames.record('pre', ledger['completed'], phase, raw)
            private = ns['get_infos']('RM75StackCube-v1', info)
            action, roi_event = dc.frozen_action(agents[phase], obs, private, phase, roi, first_pick=ledger['completed'] == 0)
            controls.clear()
            rewards.clear()
            assert ledger['attempted'] < CAP
            ledger['attempted'] += 1
            ledger['policy'] += 1
            append('BUDGET.jsonl', dict(phase='attempt', ledger=dict(ledger)))
            with meter.policy():
                returned, reward_value, terminated, truncated, nextinfo = u.step(action)
                ledger['completed'] += 1
                phase_steps += 1
                append('BUDGET.jsonl', dict(phase='returned', ledger=dict(ledger)))
                write('BUDGET.json', ledger)
            decision = record_native_return(lambda value: append('RETURNS.jsonl', value), ledger['completed'], phase, serial(terminated), serial(truncated), serial(nextinfo), copy.deepcopy(rewards), serial(snapshot(u)))
            newobs = wrap.observation(returned)
            post_raw = newobs['rgb_0'].detach().cpu().contiguous().numpy().tobytes()
            frames.record('post', ledger['completed'], phase, post_raw)
            assert len(rewards) == 1
            once |= phase == 'place' and bool(nextinfo['success'][0])
            append('trace.jsonl', dict(step=ledger['completed'], phase=phase, phase_step=phase_steps, pre=serial(pre), native_terminated=decision['terminated'], native_truncated=decision['truncated'], pre_obs_state=serial(obs['state']), pre_rgb_sha256=hashlib.sha256(raw).hexdigest(), post_rgb_sha256=hashlib.sha256(post_raw).hexdigest(), private=serial(private), action=serial(action), roi_event=roi_event, controller_events=controls, reward_event=rewards[0], reward=serial(reward_value), info=serial(nextinfo), post=serial(snapshot(u)), physical_evidence=serial(dict(left_force=u.scene.get_pairwise_contact_forces(u.agent.finger1_link, u.cube_a), right_force=u.scene.get_pairwise_contact_forces(u.agent.finger2_link, u.cube_a), left_pose=u.agent.finger1_link.pose.raw_pose, right_pose=u.agent.finger2_link.pose.raw_pose))))
            obs, info = (newobs, nextinfo)
            if decision['stop']:
                native_terminal = decision
                stop_reason = 'first_native_terminal'
                break
            if phase_steps >= (PICK_CAP if phase == 'pick' else PLACE_CAP):
                if phase == 'pick' and int(info['grasp_lift_hold_steps'][0]) >= 10:
                    continue
                stop_reason = phase + '_cap'
                break
            if ledger['completed'] % 20 == 0:
                write('PHASE.json', dict(phase=phase, phase_steps=phase_steps, ledger=ledger))
                print('PROGRESS', phase, ledger['completed'], flush=True)
        after = {k: digest({n: t.detach().cpu() for n, t in v.state_dict().items()}) for k, v in agents.items()}
        assert after == model_before
        verify()
        from PIL import Image
        Image.fromarray(obs['rgb_0'][0].detach().cpu().numpy()).save(W / 'final.png')
        frames.finish(ledger['completed'])
        meter.finish()
        write('native_report.json', dict(manual_roi_goal_conditioned_regression=True, automatic_identity_qualified=False, known_impostor_false_acceptance='5/5; unqualified; not used for action approval', video_requires_postnative_CPU_encoding=True, scene_budget=meter.snapshot(), passed=True, status='bounded_diagnostic_finished', native_terminal=native_terminal, stop_reason=stop_reason, all_return_values_persisted=True, geometry_entry_accepted=True, visible_context_entry_accepted=True, fixed_source_context_padding_pixels=3, pick_controls=handoff['step'] if handoff else ledger['completed'], place_controls=phase_steps if phase == 'place' else 0, bounded_place_horizon_executed=handoff is not None and phase == 'place' and (phase_steps == PLACE_CAP), original_240_place_horizon_executed=False, ledger=ledger, resets=u.resets, seed=SEED, weights_before=model_before, weights_after=after, selected_image_review=True, negative_metadata_cases=negatives, picked=handoff is not None, success_once=once, end_success=bool(info['success'][0]) if phase == 'place' else False, end_info=serial(info), handoff_step=handoff['step'] if handoff else None, final_phase=phase, all_intermediate_images_saved=True, intermediate_images_independently_reviewed=False, automatic_perception_qualified=False, full_task_complete=False))
        write('PHASE.json', dict(phase='finished', ledger=ledger))
        print('TARGET_DYNAMIC_COMPLETE', flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        marker(W, 'close_enter')
        try:
            u.close()
            marker(W, 'close_return')
        finally:
            meter.persist_final()
if __name__ == '__main__':
    from target_regression_io import marker, install_atexit, require_grant
    require_grant(W)
    install_atexit(W)
    try:
        main()
        marker(W, 'collector_returned')
        marker(W, 'launcher_returned')
    except BaseException as e:
        write('FAILURE.json', dict(at=time.time(), error=repr(e), traceback=traceback.format_exc(), automatic_retry=False, reselection_requires_new_review=True))
        traceback.print_exc()
        raise
