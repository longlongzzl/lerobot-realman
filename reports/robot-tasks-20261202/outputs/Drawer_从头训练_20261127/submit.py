"""Stage immutable, isolated drawer experiments through the shared zz queue."""
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run,run_python

job,kind=sys.argv[1:3]
assert kind in ('geometry','train') and job.startswith(tuple(
    f'drawer_fresh_{kind}_{date}_r' for date in ('20261127','20261129','20261130','20261201')
)) and job.rsplit('r',1)[1].isdigit()
path='/data-training/zz/claude_robot_rl/out/'+job
grasp_only='--grasp-only' in sys.argv
assert not grasp_only or kind=='train'
rounds=257 if grasp_only else (129 if '--through-129' in sys.argv else 2048)
recover='--recover-r3' in sys.argv
v44_front='--v44-front' in sys.argv
if v44_front:
    assert grasp_only and not recover
    rounds=640
if recover:
    assert grasp_only
    rounds-=62  # Keep the original total sampling budget including the failed rollout.
budget=128*160*rounds if kind=='train' else 0
files={'scene.py':HERE.parent/'Drawer_V44_soft_single_actor_20261126/scene.py',
       'geometry.py':HERE/'geometry.py','grasp_timing.py':HERE/'grasp_timing.py'}
if kind=='train':
    for name in ('fresh.py','curriculum.py'):
        files[name]=HERE/name
    evidence=PROJECT/'tmp/drawer_grasp_restore_20261114/p24_zz_source_readonly'
    files['bank_all_qualified.json']=evidence/'BANK_QUALIFIED.json'
    files['grip_executed_density.py']=evidence/'grip_executed_density.py'
    if grasp_only:
        files['grasp_only.py']=HERE/'grasp_only.py'
        files['grasp_practice.json']=HERE/'最终权重评估_20261129/drawer_grasp_handoff_20261130_r1/grasp_practice.json'
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as ar:
    for k,v in files.items():ar.add(v,arcname=k)
def remote(code):
    result=run_python('zz-drawer',code.encode(),timeout=180)
    print(result.stdout.decode(),result.stderr.decode(),flush=True)
    result.check_returncode()
if '--register-only' not in sys.argv:
    res=run('zz-drawer','mkdir '+path+' && tar xzf - -C '+path,data=buf.getvalue())
    print(res.stderr.decode());res.check_returncode()
    remote('from pathlib import Path\nr=Path('+repr(path)+')\nkind='+repr(kind)+'\nbudget='+repr(budget)+'\ngrasp_only='+repr(grasp_only)+'\nrecover='+repr(recover)+'\nv44_front='+repr(v44_front)+'\n'+'''
import os, json, shutil, hashlib, subprocess
parent=r.parent/'drawer_v44_home_pair_20261126_r1'
runtime=json.loads((parent/'RUNTIME_ENV.json').read_text())
runtime={k:v.replace(str(parent),str(r)) for k,v in runtime.items()}
(r/'tmp').mkdir();(r/'cache').mkdir()
(r/'RUNTIME_ENV.json').write_text(json.dumps(runtime,indent=2))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for n,h in json.loads((parent/'SOURCE_MANIFEST.json').read_text()).items():
    if n.startswith('drawer_') or n in ('env_config.json','bank.npz','physical.py','safe_entry.py','wrist_posture.py','posture_reward.py','strict_contact.py','GRIPPER_BOUNDS.json'):
        assert sha(parent/n)==h
        (r/n).parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(parent/n,r/n)
assert not list(r.glob('*.pt'))
contract=dict(kind=kind,training_cap_per_arm=budget,random_initialization=True,checkpoint=None,tcl_weight=0,
              absolute_gripper=True,cabinet_mass_kg=5,clean_open_m=.060,hold_controls=3,
              forbid_base_translation_m=.010,forbid_base_lift_m=.005,forbid_base_rotation_degrees=3)
if kind=='train':
    contract['approach_reward']='best_clean_arm_distance_signed_retreat_20261130'
if grasp_only:
    for key in ('clean_open_m','hold_controls','approach_reward'):
        del contract[key]
    contract.update(objective='stable_grasp',hold_controls=20,initial_jaw_drive_rad=.69,
                    natural_fraction=.5,ready_unheld_fraction=.25,held_fraction=.25,
                    holdout_source_ids=[54,66],natural_eval_only=True)
if v44_front:
    contract.update(approach_reward='v44_native_pregrasp',initial_jaw_drive_rad=None,
                    practice_controls=32,natural_controls=320)
if recover:
    previous=r.parent/'drawer_fresh_train_20261130_r3'
    manifest=json.loads((previous/'SOURCE_MANIFEST.json').read_text())
    assert sha(previous/'grasp_only.py')==manifest['grasp_only.py']
    shutil.copyfile(previous/'grasp_only.py',r/'grasp_only.py')
    health=[json.loads(line) for line in (previous/'health.jsonl').read_text().splitlines()]
    assert health[-1]['iteration']==62 and not health[-1]['healthy']
    checkpoint=previous/'latest.pt'
    digest=sha(checkpoint)
    assert digest=='3629919bc71f788d80c29a411c66d95d4f51c81f303753a10daf6da2f5a4295f'
    assert abs(checkpoint.stat().st_mtime-health[31]['time'])<2 and health[31]['iteration']==32
    assert all(sha(r/name)==sha(previous/name) for name in ('grasp_only.py','grasp_practice.json','curriculum.py','grasp_timing.py','bank.npz'))
    shutil.copyfile(checkpoint,r/'source_weights.pt')
    contract.update(random_initialization=False,checkpoint=str(r/'source_weights.pt'),checkpoint_sha256=digest,
                    resume_iteration=32,source_job=previous.name,previous_sampled_steps=health[-1]['training_steps'])
(r/'RUN_CONTRACT.json').write_text(json.dumps(contract,indent=2))
script='geometry.py' if kind=='geometry' else 'fresh.py'
pipeline="""from pathlib import Path
import json,sys,subprocess,time
r=Path(__file__).resolve().parent
(r/'STARTED.json').write_text(json.dumps({'time':time.time()}))
subprocess.run([sys.executable,'-B','-u','safe_entry.py',SCRIPT],cwd=r,check=True)
(r/'COMPLETED.json').write_text(json.dumps({'time':time.time()}))
""".replace('SCRIPT',repr(script))
(r/'pipeline.py').write_text(pipeline)
py=r.parent.parent/'envs/maniskill3/bin/python'
check='import fresh; fresh.install_native_ppo_hooks(); a=fresh.make_args(); assert a.checkpoint is None and a.net_type=="4"' if kind=='train' else 'import geometry'
if grasp_only:
    check+='; from grasp_only import StableGrasp; assert fresh.read("grasp_practice.json")["ready_unheld"]'
if recover:
    check=check.replace('a.checkpoint is None','a.checkpoint and fresh.Path(a.checkpoint).is_file()')
z=subprocess.run([str(py),'-B','-c',check],cwd=r,env={**os.environ,**runtime,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)
print(z.stderr[-1600:]);assert z.returncode==0
(r/'CPU_PREFLIGHT.json').write_text(json.dumps({'rc':0,'import':script}))
manifest={str(f.relative_to(r)):sha(f) for f in r.rglob('*') if f.is_file() and not set(f.relative_to(r).parts)&{'cache','tmp','__pycache__'}}
(r/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
''')
if '--stage-only' in sys.argv:sys.exit(0)
register=(HERE.parent/'Drawer_V44_HOME_AB_20261126/register_job.py').read_text(encoding='utf-8')
script=next(ast.literal_eval(n.value) for n in ast.parse(register).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='script')
changes={
    "contract['training_cap_per_arm']==3145728":"contract['training_cap_per_arm']=="+str(budget),
    'drawer_v44_frozen_front_home_pair':'drawer_fresh_clean_grasp_'+kind,
    'postrelease_action_ppo_absolute_vs_measured_delta':'random_ours_absolute' if budget else 'action_driven_reference',
    'training_budget=2*3145728':'training_budget='+str(budget),
    'adam_budget=2*768*48':'adam_budget='+str(rounds*4*32 if budget else 0),
    'evaluation_budget=350000':'evaluation_budget='+str(32*320*((rounds-1)//64+3) if budget else 6600),
    'max_runtime_seconds=14*3600':'max_runtime_seconds='+str((24*12 if budget else 1)*3600),
    '512*1024**2':str((2048 if budget else 180)*1024**2),
    "resume_checkpoint=str(root/'absolute.pt')":"resume_checkpoint=str(root/'latest.pt')" if budget else "resume_checkpoint=str(root/'geometry_results.json')",
    'status=\'authorized_drawer_home_comparison\'':"status='authorized_drawer_fresh_run'",
}
if not budget:changes["kind='authorized-ours-PPO'"]="kind='authorized-ours-evaluation'"
if recover:changes['postrelease_action_ppo_absolute_vs_measured_delta']='stable_grasp_ours_absolute_recovery'
if v44_front:
    changes['postrelease_action_ppo_absolute_vs_measured_delta']='stable_grasp_v44_reward_short_practice'
    changes['setup_budget=1600000']='setup_budget=4000000'
for a,b in changes.items():
    assert script.count(a)==1,a
    script=script.replace(a,b)
remote('ID='+repr(job)+'\n'+script)

