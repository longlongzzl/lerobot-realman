"""Ordinary finite full-task lifecycle around unchanged frozen PPO mathematics."""
import ast, copy, types, pathlib, json, hashlib, random, time, weakref, contextlib, os, math, io
import torch
import numpy as np
from full_private_bridge import ENV_ID, wrap_info, private_vector_class
from full_budget import Budget, BATCH, ITERATIONS
SOURCE_SHA = '8b1b1197ebe92ed7c5492b1b18bd87ec248b917606d56367b356d05cb8b1af96'
CP_SHA = 'de51aa379ca462e1efb65a33eed04e8a124d9985eabb479ae3ef482634270752'
MODEL0 = '0507b86f533307e297d9f8f10f797a1bfa1cb74fbf65e0ccc7278eec72a11288'
ROOT = pathlib.Path(__file__).parent

def tensor_digest(state):
    h = hashlib.sha256()
    for key in sorted(state):
        v = state[key].detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()

def finite_tensors(values, label):
    groups = {}
    for value in values:
        if isinstance(value, torch.Tensor) and value.numel():
            groups.setdefault((value.device, value.dtype), []).append(value.detach())
    for group in groups.values():
        norms = torch._foreach_norm(group, float('inf'))
        if not torch.isfinite(torch.stack(norms)).all():
            raise FloatingPointError('nonfinite ' + label)

class Context:

    def __init__(self, spec, emit, save_checkpoint):
        self.spec = spec
        self.emit = emit
        self.save = save_checkpoint
        self.budget = Budget(emit, measurement=bool(spec['first_measurement_only']))
        self.module = None
        self.envs = {}
        self.vectors = {}
        self.iteration = 0
        self.history = []
        self.last_CP = None
        self.initialized = False
        self.started = time.monotonic()
        self.checkpoint = None
        self.outer_end = int(spec['outer_iteration_limit'])
        self.measurement = bool(spec['first_measurement_only'])
        if self.outer_end not in (1, ITERATIONS) or self.measurement != (self.outer_end == 1):
            raise ValueError('only explicit full run or first complete iteration profile')

    def phase(self, name):
        return self.budget.phase(name)

    def before_control(self, n):
        self.budget.before_control(n)

    def returned_control(self, n):
        self.budget.returned_control(n)

    def install_physics_counters(self, factory, Scene):
        for owner, name, kind in ((Scene, 'step', 'scene_steps'), (factory, '_reset_once', 'reset_once'), (factory, '_reconfigure', 'reconfigurations')):
            original = getattr(owner, name)

            def counted(instance, *a, __fn=original, __kind=kind, **kw):
                self.budget.before(__kind)
                value = __fn(instance, *a, **kw)
                self.budget.after(__kind)
                return value
            setattr(owner, name, counted)

    def make(self, original, gym, env_id, *a, **kw):
        if env_id != ENV_ID:
            raise ValueError('only exact full-table task in new namespace')
        n = kw.get('num_envs')
        phase = 'train' if n == 128 else 'eval' if n == 32 else None
        if phase is None:
            raise ValueError('full shape128train32eval required')
        if phase in self.envs:
            raise ValueError('one persistent scene per phase; no hidden construction')
        if kw.get('obs_mode') != 'rgb+segmentation' or kw.get('reconfiguration_freq') != (5 if phase == 'train' else 1):
            raise ValueError('full observations/reconfiguration contract')
        if any((v for k, v in kw.items() if k.startswith('reset_state_path'))) or kw.get('reset_state_ratio', 0):
            raise ValueError('no reset bank')
        with self.phase(phase):
            env = wrap_info(original(env_id, *a, **kw), phase, self, gym)
        self.envs[phase] = weakref.ref(env)
        return env

    def initialize(self, agent, optimizer, args):
        if self.initialized or args.checkpoint is not None:
            raise ValueError('step0 initialization once, no raw/warm CP')
        path = pathlib.Path(self.spec['checkpoint'])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != CP_SHA:
            raise ValueError('target step0 checkpoint pin')
        cp = torch.load(path, map_location='cpu', weights_only=False)
        if cp['optimizer_steps'] != 0 or cp['model_step'] != 0 or cp['optimizer']['state'] != {} or (cp['seed'] != 1):
            raise ValueError('not genuine step0 scratch')
        if cp['architecture']['state'] != 22 or cp['architecture']['private'] != 30 or len(cp['agent']) != 64:
            raise ValueError('architecture')
        agent.load_state_dict(cp['agent'], strict=True)
        optimizer.load_state_dict(cp['optimizer'])
        if optimizer.state_dict()['state'] != {} or tensor_digest(agent.state_dict()) != MODEL0:
            raise ValueError('strict scratch initializer mismatch')
        if [g['name'] for g in optimizer.param_groups] != ['actor', 'critic'] or any((g['lr'] != 0.0003 or g['eps'] != 1e-05 for g in optimizer.param_groups)):
            raise ValueError('original empty Adam groups')
        if os.environ.get('STACK_LOGSTD_G') or float(os.environ.get('STACK_BOUND_C', '0')) != 0 or int(os.environ.get('STACK_CRITIC_WARM', '0')) != 0 or (float(os.environ.get('STACK_ACTOR_LR', '0.0003')) != 0.0003):
            raise ValueError('hidden optimizer/logstd/warm override')
        torch.set_rng_state(cp['rng']['torch_cpu'])
        torch.cuda.manual_seed(1)
        self.initialized = True
        self.checkpoint = cp
        self.emit('INITIALIZATION.json', dict(model_sha256=MODEL0, checkpoint_sha256=CP_SHA, seed=1, optimizer_states=0, teacher_or_warm_used=False))
        return 1

    def begin(self, it, args, agent, optimizer):
        if not self.initialized:
            raise ValueError('rollout before strict step0 load')
        self.iteration = int(it)
        self.opt_at_begin = self.budget.opt_return
        self.budget.begin_rollout(it)
        if args.batch_size != 12288 or args.minibatch_size != 384 or args.update_epochs != 8 or (args.num_iterations != 813):
            raise ValueError('original effective PPO shape/schedule changed')

    def finite_loss(self, loss):
        if not torch.isfinite(loss).all():
            raise FloatingPointError('original loss nonfinite')

    def optimizer_before(self, agent, optimizer, logratio, loss):
        self.finite_loss(loss)
        finite_tensors((p.grad for p in agent.parameters() if p.grad is not None), 'gradients')
        if self.budget.opt_attempt == 0 and float(logratio.detach().abs().max()) > 0.0001:
            raise ValueError('first original minibatch onpolicy logprob mismatch')
        if self.budget.returned['train']['lane_controls'] < self.iteration * BATCH:
            raise ValueError('optimizer before complete rollout')
        self.budget.optimizer_before()

    def optimizer_after(self, agent, optimizer):
        finite_tensors(agent.state_dict().values(), 'model')
        finite_tensors((v for state in optimizer.state.values() for v in state.values() if isinstance(v, torch.Tensor)), 'Adam moments')
        self.budget.optimizer_after()

    def full_checkpoint(self, agent, optimizer, it, label):
        state = dict(schema='tower_full_scratch_original_ppo_v1', agent=agent.state_dict(), optimizer=optimizer.state_dict(), next_iteration=int(it) + 1, model_step=int(it) * BATCH, optimizer_steps=self.budget.opt_return, rng_torch=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all(), rng_numpy=np.random.get_state(), rng_python=random.getstate(), budget=self.budget.snapshot(), source_sha256=SOURCE_SHA, initial_checkpoint_sha256=CP_SHA, architecture=dict(actor_state=22, private=30, roi=4), eval_history=list(self.history), original_alpha_scale_steps=10000000, full_physical_iteration_limit=self.outer_end)
        self.last_CP = self.save(label, state)
        return self.last_CP

    def register_vector(self, env):
        phase = 'train' if env.num_envs == 128 else 'eval' if env.num_envs == 32 else None
        if phase is None or phase in self.vectors:
            raise ValueError('exact one original vector per full phase')
        self.vectors[phase] = weakref.ref(env)

    def evaluate(self, agent, it):
        env = self.vectors['eval']()
        if env is None:
            raise RuntimeError('eval scene missing')
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        training = agent.training
        auto, ignore = (env.auto_reset, env.ignore_terminations)
        env.auto_reset = False
        env.ignore_terminations = False
        agent.eval()
        scenes = []
        try:
            from lift_quality import Quality
            for seed in self.spec['evaluation_seeds']:
                torch.manual_seed(seed)
                obs, info = env.reset(seed=int(seed), options={'reconfigure': True})
                active = torch.ones(32, dtype=torch.bool, device=env.unwrapped.device)
                success = torch.zeros_like(active)
                terminal_steps = torch.full((32,), 300, dtype=torch.long, device=active.device)
                quality = Quality(32, active.device)
                camera_samples = None
                if int(seed) == 30002 and it in (82,410,574,820,1230,1640,2050,2441):
                    from formal_camera_samples import FormalCameraSamples
                    camera_samples = FormalCameraSamples()
                for step in range(300):
                    with torch.no_grad():
                        action = agent.get_action({k: obs[k] for k in ('state', 'rgb_0')}, info['full_private_state'], deterministic=True, alpha=0)
                    if camera_samples is not None:
                        camera_samples.capture(step,obs,action,active)
                    obs, reward, terminated, truncated, info = env.step(action)
                    quality.observe(env.unwrapped, active)
                    done = terminated.bool() | truncated.bool()
                    finished = active & (done | (step == 299))
                    current = info['success'].bool()
                    success[finished] = current[finished]
                    terminal_steps[finished] = step + 1
                    active &= ~finished
                    if not bool(active.any()):
                        break
                if bool(active.any()):
                    raise RuntimeError('eval denominator incomplete')
                if camera_samples is not None:
                    camera_samples.finish(pathlib.Path(self.spec['workdir'])/'artifacts/native',it,int(seed),quality.result(),success.cpu().tolist())
                scenes.append(dict(seed=int(seed), episodes=32, success=int(success.sum()), success_flags=success.cpu().tolist(), original_episode_end_steps=terminal_steps.cpu().tolist(), no_auto_reset=True, physical_quality=quality.result()))
        finally:
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.set_rng_state(rng[2])
            torch.cuda.set_rng_state_all(rng[3])
            agent.train(training)
            env.auto_reset = auto
            env.ignore_terminations = ignore
        result = dict(iteration=int(it), training_model_step=int(it) * BATCH, episodes=256, horizon=300, success=sum((x['success'] for x in scenes)), scenes=scenes, current_simultaneous_full_success=True, model_digest=tensor_digest(agent.state_dict()), optimizer_steps=self.budget.opt_return)
        result['physical_quality_counts'] = {k: [sum((x['physical_quality'][k][j] for x in scenes)) for j in range(2)] for k in ['grasp3_counts', 'stable_lift4cm10_counts', 'end_held4cm_counts']}
        result['placement_counts'] = {k: sum((x['physical_quality']['placement_counts'][k] for x in scenes)) for k in scenes[0]['physical_quality']['placement_counts']}
        self.history.append(result)
        self.emit('evaluation_%04d.json' % it, result)
        return result

    def checkpoint_hook(self, agent, optimizer, it, args):
        state = self.budget.snapshot()
        actual = self.budget.opt_return - self.opt_at_begin
        self.emit('health.jsonl', dict(iteration=int(it), model_step=int(it) * BATCH, Adam_returned=self.budget.opt_return, actual_updates_this_iteration=actual, planned_updates_this_iteration=256, counts=state, elapsed_seconds=time.monotonic() - self.started, zero_update_external_stop=False), append=True)
        due = it % 82 == 0 or it == self.outer_end
        request = pathlib.Path(self.spec['queue']) / (self.spec['id'] + '.yield.json')
        if it % 10 == 0 or it == 3 or due or request.exists():
            self.full_checkpoint(agent, optimizer, it, 'resume.pt')
        if due:
            self.evaluate(agent, it)
            if it in [82,410,820,1230,1640,2050,2441]:
                self.full_checkpoint(agent, optimizer, it, 'milestone_%04d.pt' % it)
        if it == self.outer_end:
            self.close()
        if request.exists():
            self.emit('YIELD_READY.json', dict(iteration=it, checkpoint=self.last_CP, budget=self.budget.snapshot(), requires_root_review=True))
            raise RuntimeError('original higher-priority yield after full checkpoint; no auto resume/refund')

    def close(self):
        for ref in self.envs.values():
            env = ref()
            if env is not None:
                env.close()

    def finish(self):
        expected = self.outer_end * BATCH
        if self.budget.returned['train']['lane_controls'] != expected or self.budget.opt_attempt != self.budget.opt_return:
            raise RuntimeError('incomplete physical/update training')
        want = 1 if self.measurement else 50
        if len(self.history) != want or self.history[-1]['episodes'] != 256:
            raise RuntimeError('missing periodic/full final evaluation')
        result = dict(passed=True, model_step=expected, outer_iterations=self.outer_end, Adam_attempts=self.budget.opt_attempt, Adam_returned=self.budget.opt_return, planned_Adam_upper=self.outer_end * 256, all_planned_Adam_executed=self.budget.opt_return == self.outer_end * 256, original_target_KL_preserved=True, no_low_update_outer_stop=True, eval_history=self.history, checkpoint=self.last_CP, budget=self.budget.snapshot(), natural_teardown_accepted=False, qualified_expert=False)
        self.emit('TRAINING_RESULT.json', result)
        return result

def _resource_guards_only(tree):
    train = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'train'))
    original = copy.deepcopy(train)

    class Guards(ast.NodeTransformer):

        def visit_For(self, node):
            node = self.generic_visit(node)
            if isinstance(node.target, ast.Name) and node.target.id == 'iteration':
                node.body.insert(0, ast.parse('_tower_context.begin(iteration,args,agent,optimizer)').body[0])
            return node

        def visit_Expr(self, node):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
                call = node.value.func
                if isinstance(call.value, ast.Name) and call.value.id == 'loss' and (call.attr == 'backward'):
                    return [ast.parse('_tower_context.finite_loss(loss)').body[0], node]
                if isinstance(call.value, ast.Name) and call.value.id == 'optimizer' and (call.attr == 'step'):
                    return [ast.parse('_tower_context.optimizer_before(agent,optimizer,logratio,loss)').body[0], node, ast.parse('_tower_context.optimizer_after(agent,optimizer)').body[0]]
            return node
    new = Guards().visit(copy.deepcopy(train))
    tree.body[tree.body.index(train)] = new

    class Strip(ast.NodeTransformer):

        def visit_Expr(self, node):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and isinstance(node.value.func.value, ast.Name) and (node.value.func.value.id == '_tower_context'):
                return None
            return node
    assert ast.dump(Strip().visit(copy.deepcopy(new)), include_attributes=False) == ast.dump(original, include_attributes=False)
    return ast.fix_missing_locations(tree)

def transform_train(tree):
    import copy
    base = copy.deepcopy(tree)
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'train'))
    loops = [n for n in ast.walk(fn) if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and (n.target.id == 'iteration')]
    assert len(loops) == 1
    loop = loops[0]
    old_iter = copy.deepcopy(loop.iter)
    assert ast.unparse(old_iter) == 'range(_STACK_START, args.num_iterations + 1)'
    loop.iter = ast.parse('range(_STACK_START, _TOWER4_LIFECYCLE_LIMIT + 1)', mode='eval').body
    evaluations = [n for n in ast.walk(fn) if isinstance(n, ast.If) and ast.unparse(n.test) == 'iteration % args.eval_freq == 1']
    assert len(evaluations) == 1
    old_eval = copy.deepcopy(evaluations[0].test)
    evaluations[0].test = ast.Constant(False)
    guarded = _resource_guards_only(tree)

    class Undo(ast.NodeTransformer):

        def visit_Expr(self, n):
            if isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and isinstance(n.value.func.value, ast.Name) and (n.value.func.value.id == '_tower_context'):
                return None
            return self.generic_visit(n)

        def visit_For(self, n):
            n = self.generic_visit(n)
            if isinstance(n.target, ast.Name) and n.target.id == 'iteration':
                n.iter = copy.deepcopy(old_iter)
            return n

        def visit_If(self, n):
            n = self.generic_visit(n)
            if isinstance(n.test, ast.Constant) and n.test.value is False and any((isinstance(x, ast.Expr) and isinstance(x.value, ast.Call) and isinstance(x.value.func, ast.Name) and (x.value.func.id == 'print') and x.value.args and isinstance(x.value.args[0], ast.Constant) and (x.value.args[0].value == 'Evaluating') for x in n.body)):
                n.test = copy.deepcopy(old_eval)
            return n
    restored = Undo().visit(copy.deepcopy(guarded))
    assert ast.dump(restored, include_attributes=False) == ast.dump(base, include_attributes=False), 'Original working Stack PPO AST drifted'
    return ast.fix_missing_locations(guarded)

def load_training_module(context):
    raw = (ROOT / 'reference/working_stack_training.py').read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('original trainer pin')
    effective_path = ROOT / 'reference/tower_ppo_training.py'
    effective = effective_path.read_bytes()
    if hashlib.sha256(effective).hexdigest() != '7137385e91f772a78fe9160f85aaa9232ab43234d59266c6575a1f1b46ea8158':
        raise ValueError('effective Tower PPO source pin')
    tree = transform_train(ast.parse(effective))
    m = types.ModuleType('tower_full_original_ppo')
    m.__file__ = str(effective_path)
    m._tower_context = context
    m._TOWER4_LIFECYCLE_LIMIT = context.outer_end
    import sys
    sys.modules[m.__name__] = m
    exec(compile(tree, m.__file__, 'exec'), m.__dict__)
    context.module = m
    from full_task_factory import install
    from mani_skill.envs.scene import ManiSkillScene
    factory = install(ROOT / 'inputs')
    context.install_physics_counters(factory, ManiSkillScene)
    gym = m.gym
    proxy = types.SimpleNamespace(**vars(gym))
    proxy.make = lambda env_id, *a, **kw: context.make(gym.make, gym, env_id, *a, **kw)
    m.gym = proxy
    original_infos = m.get_infos
    m.get_infos = lambda env_id, info: __import__('full_private_bridge').full_get_infos(original_infos, env_id, info)
    from tower_reference_vector import ManiSkillVectorEnv
    m.ManiSkillVectorEnv = ManiSkillVectorEnv
    vector_file = __import__('inspect').getfile(m.ManiSkillVectorEnv)
    m.ManiSkillVectorEnv = private_vector_class(m.ManiSkillVectorEnv, vector_file, context=context)
    m._stack_resume = context.initialize
    m._stack_ckpt_seg = context.checkpoint_hook
    return m
