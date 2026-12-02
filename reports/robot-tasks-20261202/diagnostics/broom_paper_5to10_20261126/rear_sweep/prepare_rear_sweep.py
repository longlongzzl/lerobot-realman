"""Stage the two matched C753 jobs from the validated 5–10 cm terminal experiment."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from prepare_height_reward import prepare, replace_once

BASE = Path('/data4/py')
GROUP = BASE/'broom_size_profile_5to10_20261126'
PARENT = GROUP/'broom_terminal_5to10'
HERE = Path(__file__).resolve().parent
NAMES = ['broom_rear_stage_510_20261129_r1','broom_rear_control_510_20261129_r1']

def read(path):
    return json.loads(path.read_text())

def write(path, value):
    path.write_text(json.dumps(value, indent=2))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def variants(*, approach_3d=True):
    archived=next(j for j in map(json.loads,(BASE/'claude_queue/queue.jsonl').read_text().splitlines()) if j['id']==PARENT.name)
    assert archived['status']=='completed'
    results=[]
    names = ['broom_rear_3d_stage_510_r1', 'broom_rear_3d_control_510_r1'] if approach_3d else NAMES
    for index,name in enumerate(names):
        shape=index==0
        r=GROUP/name
        prepare(PARENT,r,archived['transfer_manifest'])
        for filename in ('rear_sweep_reward.py','verify_rear_sweep.py'):
            shutil.copy2(HERE/filename,r/filename)
        plan=read(r/'TRAINING_PLAN.json')
        plan.update(experiment=('rear_staging_and_push' if shape else 'peak_height_only'), rear_reward_enabled=shape,
                    reward_repair=('rear_stage_push_height' if shape else 'terminal_with_height'),
                    user_authority='2026-11-29 approved rear staging and paper progress PPO simulation comparison')
        plan['rear_approach_3d'] = approach_3d
        if approach_3d:
            plan['experiment'] = 'rear_3d_staging_and_push' if shape else 'peak_height_only_control'
            plan['user_authority'] = '2026-11-30 requested the three-dimensional approach reward'
        write(r/'TRAINING_PLAN.json',plan)
        replace_once(r/'train.py','from brush_height_reward import install as install_height_reward\ninstall_height_reward(paper_env.BroomS2PaperDREnv)',
                     "from rear_sweep_reward import install as install_rear\ninstall_rear(paper_env.BroomS2PaperDREnv, PLAN['rear_reward_enabled'], approach_3d=PLAN['rear_approach_3d'])")
        # Record native forces over all 25 substeps using the forces already fetched by V38.
        replace_once(r/'runtime/RM75_sweep_table_v38.py',
                     '        brush = (force > .001) & self.sweep_geometry.bristle_region(local) & held',
                     '        self._rear_raw_touch |= force > .001\n        brush = (force > .001) & self.sweep_geometry.bristle_region(local) & held')
        checks=r/'trial_geometry_preflight.py'
        replace_once(checks,"    dense = dense - terms['brush_height_charge']",
                     "    dense = dense - terms['brush_height_charge']"+ (" + terms['rear_approach_pay'] + terms['rear_push_pay']" if shape else " + 0."))
        hooks=r/'ablation_hooks.py'
        replace_once(hooks,"                dense = dense - t['brush_height_charge']",
                     "                dense = dense - t['brush_height_charge']"+ (" + t['rear_approach_pay'] + t['rear_push_pay']" if shape else " + 0."))
        replace_once(hooks,'    for name,value in vars(b.reward_ledger).items():',
                     "    for name,value in vars(b._rear_ledger).items():collect('rear_ledger.'+name,value)\n    for name,value in vars(b.reward_ledger).items():")
        replace_once(hooks,"        rows=[dict(env=i,success=bool(success[i]),",
                     """        stage_keys = ('rear_clean_stage','rear_staged','rear_push_m')
        col = [trace[0]['reward_term_keys'].index(k) for k in stage_keys]
        final = [trace[e['step']-1]['reward_term_values'][i,col] for i,e in enumerate(terminals)]
        rows=[dict(env=i,clean_rear_stage=bool(final[i][0]),rear_stage=bool(final[i][1]),
                   rear_push_m=float(final[i][2]),effective_push_after_stage=bool(final[i][2]>=.002),success=bool(success[i]),""")
        replace_once(hooks,"                  sweeps_within_height=sum(",
                     """                  clean_rear_staged=sum(e['clean_rear_stage'] for x in results for e in x['episodes']),
                  rear_staged=sum(e['rear_stage'] for x in results for e in x['episodes']),
                  effective_push_after_stage=sum(e['effective_push_after_stage'] for x in results for e in x['episodes']),
                  sweeps_within_height=sum(""")
        # Expose whether any lanes obtain a nonzero signal during real PPO rollouts.
        replace_once(hooks,"                observer.record(b,t)", """                for metric in ('rear_approach_pay','rear_push_pay'):
                    stats[metric+'_lane_controls'] = stats.get(metric+'_lane_controls',0) + int((t[metric] > 1e-7).sum())
                observer.record(b,t)""")
        env={k:v.replace(str(PARENT),str(r)).replace(PARENT.name,r.name) for k,v in archived['env'].items() if k!='CUDA_VISIBLE_DEVICES'}
        write(r/'NATIVE_2222_ENV.json',env)
        cpu={**os.environ,**env,'CUDA_VISIBLE_DEVICES':'','BROOM_DRY_CONFIG':'1','OMP_NUM_THREADS':'1'}
        for label,cmd in [('dry',['train.py']),('verify',['verify_rear_sweep.py',str(PARENT)])]:
            run=subprocess.run([archived['command'][0],'-B','-u',*cmd],cwd=r,env=cpu,text=True,capture_output=True,timeout=120)
            (r/(label+'_rear.log')).write_text(run.stdout+run.stderr)
            if run.returncode:raise RuntimeError((run.stdout+run.stderr)[-2500:])
            if label=='dry':
                assert 'TRAIN13_DRY_CONFIG_OK' in run.stdout and plan['reward_repair'] in run.stdout
            else:
                tests=json.loads(run.stdout.strip().splitlines()[-1])
        result=dict(root=str(r),passed=True,actual_dry=True,shape_reward=shape,tests=tests,
                    full_sha256=digest(r/'reference/full.pt'),model_sha256=digest(r/'reference/model.pt'))
        assert result['full_sha256']==plan['parent_full_sha256'] and result['model_sha256']==plan['parent_model_sha256']
        assert plan['detector']=='old' and not plan['retry_reaim'] and plan['diameter_m']==[.05,.1] and plan['arm_training_cap']==10002432
        write(r/'CPU_STAGE.json',result)
        results.append(result)
    print(json.dumps(dict(variants=results)))
