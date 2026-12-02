"""Register one read-only checkpoint evaluation with the existing shared dispatcher."""
from pathlib import Path
import ast
import sys

here=Path(__file__).resolve().parent
project=here.parents[2]
sys.path.insert(0,str(project/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run,run_python

motion='--motion-audit' in sys.argv
paired='--paired-front' in sys.argv
home_audit='--home-start-audit' in sys.argv
v68_audit='--v68-joints' in sys.argv
grasp_probe='--grasp-probe' in sys.argv
approach='--approach-ablation' in sys.argv
timing=motion or '--grasp-timing' in sys.argv
job='drawer_timing_final_eval_20261130_r1' if timing else 'drawer_fresh_final_eval_20261129_r1'
if motion:
    job='drawer_timing_motion_eval_20261130_r1'
training_job='drawer_fresh_train_20261129_r1' if timing else 'drawer_fresh_train_20261127_r4'
if paired:
    job='drawer_paired_front_20261130_r1'
    training_job='drawer_fresh_train_20261130_r1'
if home_audit:
    job='drawer_home_start_audit_20261130_r1'
    training_job='drawer_fresh_train_20261130_r2'
if v68_audit:
    job='drawer_v68b_joints_20261130_r1'
    training_job='drawer_fresh_train_20261130_r2'
if grasp_probe:
    job='drawer_grasp_handoff_20261130_r1'
    training_job='drawer_fresh_train_20261130_r2'
if approach:
    job='drawer_approach_ablation_20261201_r1'
    training_job='drawer_fresh_train_20261130_r2'
def remote(code):
    z=run_python('zz-drawer',code.encode(),timeout=180)
    print(z.stdout.decode(),z.stderr.decode(),flush=True)
    z.check_returncode()

if '--register-only' not in sys.argv:
    if v68_audit:
        import io,tarfile
        archive=project/'claude_runs_20261023/drawer/v69r6'
        buffer=io.BytesIO()
        with tarfile.open(fileobj=buffer,mode='w:gz') as tar:
            for f in [*archive.glob('drawer_*.py'),archive/'strict_contact.py',archive/'posture_reward.py',
                      archive/'wrist_posture.py',archive/'arm80_wrapper.py',
                      archive/'arm_action_limit.py',archive/'drawer_asset',archive/'std_camera_dr_v1.json',
                      archive/'std_env_config.json']:
                tar.add(f,arcname=f.name)
            tar.add(project/'claude_runs_20261023/drawer/candidates/v68b_gclip3_final.pt',arcname='final.pt')
        path='/data-training/zz/claude_robot_rl/out/'+job
        run('zz-drawer','mkdir '+path+' && tar xzf - -C '+path,data=buffer.getvalue()).check_returncode()
    code="""from pathlib import Path
import json,hashlib,shutil,subprocess,os
out=Path('/data-training/zz/claude_robot_rl/out')
parent=out/TRAINING_JOB; r=out/JOB
assert (parent/('STARTED.json' if PAIRED else 'COMPLETED.json')).is_file()
r.mkdir(exist_ok=V68);(r/'tmp').mkdir();(r/'cache').mkdir()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name,digest in json.loads((parent/'SOURCE_MANIFEST.json').read_text()).items():
    if V68 and name not in ('env_config.json','safe_entry.py'):continue
    if name in ('RUN_CONTRACT.json','RUNTIME_ENV.json','CPU_PREFLIGHT.json','pipeline.py','fresh.py','geometry.py'):continue
    f=parent/name
    assert sha(f)==digest
    dest=r/name;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(f,dest)
runtime={k:v.replace(str(parent),str(r)) for k,v in json.loads((parent/'RUNTIME_ENV.json').read_text()).items()}
(r/'RUNTIME_ENV.json').write_text(json.dumps(runtime,indent=2))
if V68:
    ckpt=r/'final.pt'
    assert sha(ckpt)=='d6d6a9d710f45c8fff8e35ebe006ba1ba905243f9ea9191d3344c1cbdabe5616'
    weights={}
elif APPROACH:
    weights={'current':out/'drawer_fresh_train_20261201_r1/source_weights.pt',
             'v44':out/'drawer_v44_home_pair_20261126_r1/legacy.pt'}
    assert sha(weights['current'])=='3629919bc71f788d80c29a411c66d95d4f51c81f303753a10daf6da2f5a4295f'
    assert sha(weights['v44'])=='1e6c12cf96facc1a2ac3f5ae700a2dd9fa3cbf29c0052638133ef19c4f3f780c'
elif PAIRED:
    name='runs/fresh_clean_drawer_714302/ckpt_129_success0.000.pt'
    weights={'record':parent/name,'previous':out/'drawer_fresh_train_20261129_r1'/name,
             'v44':out/'drawer_v44_home_pair_20261126_r1/legacy.pt'}
    assert sha(weights['v44'])=='1e6c12cf96facc1a2ac3f5ae700a2dd9fa3cbf29c0052638133ef19c4f3f780c'
else:
    weights={'final': parent/'runs/fresh_clean_drawer_714302/final_ckpt.pt'}
for tag,ckpt in weights.items():
    dest=r/(tag+'.pt')
    shutil.copyfile(ckpt,dest)
    assert sha(ckpt)==sha(dest)
if HOME_SOURCE:
    (r/'curriculum.py').write_text(HOME_SOURCE)
(r/'final_eval.py').write_text(PROGRAM)
(r/'pipeline.py').write_text((parent/'pipeline.py').read_text().replace("'fresh.py'","'final_eval.py'"))
contract=dict(training_cap_per_arm=0,checkpoint=str(ckpt),sha256=sha(ckpt),evaluation_steps=30720,seeds=[741913,741914,741915],motion_audit=MOTION)
if PAIRED or APPROACH:
    contract=dict(training_cap_per_arm=0,evaluation_steps=30720,seeds=[741913],
                  weights={k:dict(checkpoint=str(v),sha256=sha(v)) for k,v in weights.items()})
if HOME_SOURCE:
    contract.update(seeds=[741913,741914],observed_home='episode_initial_qpos',home_start_audit=True)
if V68:
    contract.update(seeds=[1,23],evaluation_steps=7680,archived_environment='V68',joint_audit=True)
if PROBE:
    contract.update(seeds=[741913]+list(range(741950,741960)),evaluation_steps=18432,
                    handoff_controls=32,grasp_probe=True)
(r/'RUN_CONTRACT.json').write_text(json.dumps(contract,indent=2))
z=subprocess.run([str(out.parent/'envs/maniskill3/bin/python'),'-B','-c','import final_eval'],cwd=r,env={**os.environ,**runtime,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)
print(z.stderr[-800:]);assert z.returncode==0
(r/'CPU_PREFLIGHT.json').write_text(json.dumps({'rc':0}))
manifest={str(f.relative_to(r)):sha(f) for f in r.rglob('*') if f.is_file() and not set(f.relative_to(r).parts)&{'cache','tmp','__pycache__'}}
(r/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
"""
    program=here/'final_eval.py'
    if paired:program=here/'paired_front.py'
    if home_audit:program=here/'home_start_audit.py'
    if v68_audit:program=here/'v68_joint_audit.py'
    if grasp_probe:program=here/'grasp_probe.py'
    if approach:program=here/'approach_ablation.py'
    home_source=(here.parent/'curriculum.py').read_text(encoding='utf-8') if home_audit else ''
    remote('JOB='+repr(job)+'\nTRAINING_JOB='+repr(training_job)+'\nMOTION='+repr(motion)+'\nPAIRED='+repr(paired)+'\nV68='+repr(v68_audit)+'\nPROBE='+repr(grasp_probe)+'\nAPPROACH='+repr(approach)+'\nHOME_SOURCE='+repr(home_source)+'\nPROGRAM='+repr(program.read_text(encoding='utf-8'))+'\n'+code)

archive=project/'outputs/Drawer_V44_HOME_AB_20261126/register_job.py'
source=next(ast.literal_eval(n.value) for n in ast.parse(archive.read_text(encoding='utf-8')).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='script')
edits={"contract['training_cap_per_arm']==3145728":"contract['training_cap_per_arm']==0",
       'drawer_v44_frozen_front_home_pair':'drawer_fresh_final_evaluation',
       'postrelease_action_ppo_absolute_vs_measured_delta':'deterministic_final_absolute',
       'authorized-ours-PPO':'authorized-ours-evaluation','adam_budget=2*768*48':'adam_budget=0',
       'training_budget=2*3145728':'training_budget=0','evaluation_budget=350000':'evaluation_budget=30720',
       'max_runtime_seconds=14*3600':'max_runtime_seconds=3600',"root/'absolute.pt'":"root/'record.pt'" if paired else "root/'final.pt'"}
if paired:
    edits['postrelease_action_ppo_absolute_vs_measured_delta']='two_absolute_129_vs_original_v44'
if approach:
    edits['postrelease_action_ppo_absolute_vs_measured_delta']='approach_arm_jaw_and_roi_ablation'
    edits["root/'absolute.pt'"]="root/'current.pt'"
if home_audit:
    edits['postrelease_action_ppo_absolute_vs_measured_delta']='return_starts_hold_reference_and_frozen_ours'
if v68_audit:
    edits['postrelease_action_ppo_absolute_vs_measured_delta']='archived_v68b_joint_replay'
    edits['evaluation_budget=350000']='evaluation_budget=7680'
if grasp_probe:
    edits['postrelease_action_ppo_absolute_vs_measured_delta']='absolute_grasp_handoff_components'
    edits['evaluation_budget=350000']='evaluation_budget=18432'
for old,new in edits.items():
    assert source.count(old)==1,old
    source=source.replace(old,new)
remote('ID='+repr(job)+'\n'+source)

