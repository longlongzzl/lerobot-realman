"""Run an isolated V114 baseline against its registered, immutable inputs."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

W = Path(__file__).resolve().parent
sys.path[:0] = [str(W), str(W / 'env'), str(W / 'env/scripts')]
PLAN = json.loads((W / 'PLAN.json').read_text())
REPORT = W / 'reports'
RUN = W / 'runs' / PLAN['name']
TRAIN_SCENES = tuple(range(700001, 700009))
TEST_SCENES = tuple(range(930001, 930009))
QUAL_SCENES = tuple(range(910001, 910009))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

def install():
    import torch
    import entry
    import std_dr
    import common
    import dagger_state as ds
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    entry.install()
    std_dr.install(W / 'std_camera_dr_v1.json', str(W / 'manifest/native'))
    common.ROOT = ds.ROOT = W
    assert ds.HORIZONS['hanger'] == 200
    return ds

def check_scene(env):
    from material_runtime import parts
    import numpy as np
    base = env.unwrapped
    assert base.control_freq == 20 and base.num_envs == 32
    assert len(base._background_images) == 40670 and len(base._table_textures) == 647
    assert base.rgb_overlay_mode == 'background' and base.use_background_randomlization
    assert base._sensor_configs['base_camera'].width == base._sensor_configs['base_camera'].height == 128
    assert np.allclose(base.agent.robot.pose.q[0].detach().cpu().abs().numpy(), [2**-.5, 0, 0, 2**-.5], atol=.001)
    signature = {}
    for name, actor in [('hanger', base.hanger), ('hook', base.hook), ('pegboard', base.pegboard)]:
        per_env = {}
        for _, i, _, _, p in parts(actor):
            r, s = float(p.material.roughness), float(p.material.specular)
            assert .3-1e-6 <= r <= .9+1e-6 and 0 <= s <= 1
            per_env[i] = (r, s)
        assert len(set(per_env.values())) == 32
        signature[name] = hashlib.sha256(repr(sorted(per_env.items())).encode()).hexdigest()
    return signature

def evaluate(env, model, scenes, student):
    import torch
    from dagger_state import visual
    assert len(scenes) == len(set(scenes)) == 8
    rows = []
    model.eval()
    with torch.inference_mode():
        for scene in scenes:
            obs, _ = env.reset(seed=scene, options={'reconfigure': True})
            material = check_scene(env)
            hidden = model.initial_state(32)
            ever = torch.zeros(32, dtype=torch.bool, device=env.unwrapped.device)
            for t in range(200):
                if student:
                    action, _, hidden = model.action(visual(obs), hidden, deterministic=True)
                else:
                    action, hidden = model.deterministic(obs['teacher'], obs['critic'], hidden)
                assert torch.isfinite(action).all()
                obs, _, term, trunc, info = env.step(action)
                done = term | trunc
                if t < 199:
                    assert not done.any()
                    ever |= info['success'].bool().reshape(32)
                else:
                    assert done.all() and info['_final_info'].all()
                    end = info['final_info']['success'].bool().reshape(32)
                    ever |= end
            rows.append(dict(seed=scene, episodes=32, successes=int(end.sum()), ever=int(ever.sum()), materials=material))
    assert all(a['materials'] != b['materials'] for a,b in zip(rows, rows[1:]))
    count = sum(x['successes'] for x in rows)
    return dict(episodes=256, trials=256, successes=count, success_at_end=count/256,
                success_once=sum(x['ever'] for x in rows)/256, success_rate=count/256,
                deterministic=True, scene_seeds=list(scenes), scenes=rows, success_metric='success_at_end')

def qualification():
    qpath = Path(PLAN['qualification'])
    q = json.loads(qpath.read_text())
    ck = Path(PLAN['teacher_ck'])
    assert q['task_version'] == 'V114' and q['success_metric'] == 'success_at_end'
    assert q['scene_seeds'] == list(QUAL_SCENES) and q['deterministic'] is True
    assert q['episodes'] == 256 and q['successes'] == sum(x['successes'] for x in q['scenes'])
    assert q['success_at_end'] == q['successes']/256 and q['successes'] >= 250
    assert Path(q['checkpoint']) == ck and q['sha256'] == digest(ck)
    return q

def wrapped_make(ds, teacher):
    original = ds.make
    made = 0
    def make(*a, **kw):
        nonlocal made
        env = original(*a, **kw)
        made += 1
        if made == 1 and not teacher:
            original_step = env.step
            def step(action):
                obs, reward, term, trunc, info = original_step(action)
                if (term | trunc).all():
                    obs, _ = env.reset(options={'reconfigure':True})
                return obs, reward, term, trunc, info
            env.step = step
        return env
    return make

def patch(src,old,new):
    assert src.count(old) == 1, old
    return src.replace(old,new)

def program(ds):
    teacher = PLAN['method'] == 'teacher'
    import train_dagger as dagger
    dagger.ROOT = W
    dagger.SUCCESS_METRIC = 'success_at_end'
    if teacher:
        import train_state_ppo as trainer
        source = Path(trainer.__file__).read_text()
        source = patch(source, 'score = float(latest_eval.get("success_once", latest_eval.get("success_at_end", 0.0)))',
                       'score = float(latest_eval["success_at_end"])')
        source = source.replace('"success_metric": "success_once"', '"success_metric": "success_at_end"').replace('"metric": "success_once"', '"metric": "success_at_end"').replace('"best_success_once": best','"best_success_at_end": best')
        source = patch(source,'        agent.update_normalization(obs["teacher"], obs["critic"])',
            '        if step and step % (5 * batch) == 0:\n            obs, _ = env.reset(seed=81001+step//batch, options={"reconfigure":True})\n            hidden = agent.initial_state(args.num_envs)\n            next_done.zero_()\n        agent.update_normalization(obs["teacher"], obs["critic"])')
        exec(compile(source, trainer.__file__, 'exec'),trainer.__dict__)
        trainer.evaluate = lambda env, agent, seed, horizon: evaluate(env, agent, TRAIN_SCENES, False)
    else:
        q = qualification()
        def exact_teacher(path):
            assert path == Path(q['checkpoint'])
            return path
        dagger.select_teacher = exact_teacher
        dagger.evaluate_teacher = lambda *a: q
        dagger.evaluate_student = lambda env,model,seed,horizon: evaluate(env,model,TRAIN_SCENES if seed == 700001 else TEST_SCENES,True)
        if PLAN['method'] == 'bc':
            import train_bc_dextrah as trainer
        else:
            trainer = dagger
            # The sole eligibility gate is the actual held-out 256 score of the exact checkpoint.
            # Its in-training selection score belongs to a different scene cohort.
            src = Path(trainer.__file__).read_text()
            src = patch(src,'if not args.smoke and success_value(checkpoint["evaluation"]) < args.teacher_min_success:',
                            'if not args.smoke and verified_qualification["success_at_end"] < args.teacher_min_success:')
            exec(compile(src,trainer.__file__,'exec'),trainer.__dict__)
            trainer.verified_qualification = q
            trainer.SUCCESS_METRIC = 'success_at_end'
            trainer.select_teacher = exact_teacher
            trainer.evaluate_teacher = lambda *a:q
            trainer.evaluate_student = lambda env,m,seed,h: evaluate(env,m,TRAIN_SCENES if seed==700001 else TEST_SCENES,True)
    trainer.ROOT = W
    trainer.make = wrapped_make(ds, teacher)
    sys.argv = [trainer.__file__, *PLAN['argv']]
    return trainer

def test_model(ds):
    import torch
    from dextrah_models import DextrAHTeacher,DextrAHStudent
    is_teacher = PLAN['method']=='teacher'
    inpath = RUN / ('best.pt' if is_teacher else 'student.pt')
    before = digest(inpath)
    d = torch.load(inpath, map_location='cpu', weights_only=False)
    env = ds.make('hanger',32,'full',student=not is_teacher)
    if is_teacher:
        assert d['teacher_algorithm']=='dextrah_2025_rm75_recurrent_asymmetric_ppo_v5'
        model=DextrAHTeacher(d['actor_dim'], d['critic_dim'], d['action_low'], d['action_high'])
        model.load_state_dict(d['model'],strict=True)
    else:
        obs,_=env.reset(seed=TEST_SCENES[0], options={'reconfigure':True})
        model=DextrAHStudent(obs['state'].shape[-1],env.single_action_space.low,env.single_action_space.high,
                             pretrained=False,cameras=2 if 'rgb_right' in obs else 1)
        assert d['teacher_sha256']==qualification()['sha256']
        model.load_state_dict(d['student'],strict=True)
    result=evaluate(env,model.cuda(),QUAL_SCENES if is_teacher else TEST_SCENES,not is_teacher)
    assert digest(inpath)==before
    result.update(checkpoint=str(inpath),sha256=before,task_version='V114',method=PLAN['method'],seed=PLAN['seed'])
    write(REPORT / ('TEACHER_HELDOUT.json' if is_teacher else 'STUDENT_FINAL_HELDOUT.json'), result)
    if is_teacher and result['successes']>=250:
        write(Path(PLAN['qualification']),result)

def main():
    mode = sys.argv[1] if len(sys.argv)>1 else 'run'
    if mode=='run':
        for part in ('train','test'):
            subprocess.run([sys.executable,'-B','-u',__file__,part],check=True)
        return
    ds = install()
    if mode=='preflight':
        import numpy as np
        from dextrah_models import DextrAHTeacher,DextrAHStudent
        import train_state_ppo,train_dagger,train_bc_dextrah
        assert ds.IDS['hanger']==ds.STUDENT_IDS['hanger']=='RM75CoatHangerOnPegboard-v1'
        assert (W/'configs/hanger_full.json').is_file() and not (W/'configs/hanger_fixed_full.json').exists()
        if PLAN['method']=='teacher':
            m=DextrAHTeacher(55,67,-np.ones(8),np.ones(8))
            program(ds)
        else:
            assert digest(Path(os.environ['TORCH_HOME'])/'hub/checkpoints/resnet18-f37072fd.pth').startswith('f37072fd')
            m=DextrAHStudent(20,-np.ones(8),np.ones(8),pretrained=True,cameras=1)
            assert all(hasattr(x,'main') for x in (train_dagger,train_bc_dextrah))
        print('BASELINE_CPU_OK',PLAN['method'], type(m).__name__,flush=True)
    elif mode=='train':
        program(ds).main()
    elif mode=='test':
        test_model(ds)
    else:
        raise ValueError(mode)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

if __name__=='__main__':
    main()
