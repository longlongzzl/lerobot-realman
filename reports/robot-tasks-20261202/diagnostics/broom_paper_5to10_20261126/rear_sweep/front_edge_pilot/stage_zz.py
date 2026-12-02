"""Prepare and register the two matched, bounded PPO pilots on the zz scheduler."""
import ast
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
src=q.parent/'broom_rear_3d_510_zz_1130_r1'
trial=q.parent/'broom_front_edge_pair_1201'
sys.path.insert(0,str(q))
import unified_dispatcher as d
read=lambda p:json.loads(p.read_text())
def write(p,value):p.write_text(json.dumps(value,indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def edit(p,old,new):
    s=p.read_text()
    assert s.count(old)==1,(p,old,s.count(old))
    s=s.replace(old,new);ast.parse(s);p.write_text(s)
def rows():return list(map(json.loads,(q/'queue.jsonl').read_text().splitlines()))

worker=zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read()))
model=read(trial/'parent.json')
first=model['completed_iteration'];end=first+16;steps=16*8192
assert 754<=first<end<1974
assert sha(trial/'parent.pt')==model['sha256'] and sha(trial/'parent_model.pt')==model['model_sha256']
orig=next(j for j in rows() if j['id']==src.name)
pending=[]
for label,edge in [('edge',True),('control',False)]:
    r=q.parent/f'broom_front2cm_{label}_1201_r1'
    if any(x['id']==r.name for x in rows()):
        continue
    assert not (r/'NATIVE_START.json').is_file()
    r.mkdir(exist_ok=True)
    for n,h in orig['transfer_manifest'].items():
        if n in ('CPU_STAGE.json','RELEASE.json','ZZ_RUNTIME_ENV.json','BUDGET.json','PARTIAL_TARGET_INSTALL.json','RESET_BINDING_PREINSTALL.json','PARTIAL_TARGET_TRAINING_BINDING.json','HWM_TRAINING_CONFIGURATION.json','ASSET_PREFLIGHT.json'):continue
        p=r/n;a=src/n;p.parent.mkdir(parents=True,exist_ok=True)
        if n in ('reference/full.pt','reference/model.pt'):
            shutil.copyfile(trial/('parent.pt' if n.endswith('full.pt') else 'parent_model.pt'),p)
        elif p.parent==r and p.suffix=='.json':
            p.write_text(a.read_text().replace(str(src),str(r)).replace('"'+src.name+'"','"'+r.name+'"'))
        else:
            assert sha(a)==h,n
            shutil.copyfile(a,p)
    for n in ('tmp','checks','native_readbacks','learner','cache'):(r/n).mkdir(exist_ok=True)
    lib=Path('cache/.sapien/physx/105.1-physx-5.3.1.patch0/libPhysXGpu_64.so')
    p=r/lib;p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():p.symlink_to((src/lib).resolve(strict=True))
    for n in ['pilot_eval.py','rear_sweep_reward.py']:
        body=worker.read(n);compile(body,n,'exec');(r/n).write_bytes(body)
    plan=read(r/'TRAINING_PLAN.json')
    plan.update(parent_iteration=first,parent_training_steps=first*8192,parent_full_sha256=model['sha256'],parent_model_sha256=model['model_sha256'],
                start_iteration=first+1,end_iteration=end,edge_waypoint=edge,reward_repair='front_edge_2cm' if edge else 'fixed_3d_target_1cm',
                arm_training_cap=steps,recovery_segment_training_controls=steps,recovery_segment_policy_controls=steps,
                planned_max_main_adam_updates=16*128,recovery_segment_main_update_cap=16*128,parent_checkpoint_phase='post_update',
                max_wall_seconds=14400,output_ceiling_bytes=6*1024**3,scene_instances_precharged=2048,recovery_supplemental_scene_precharge=2048,cumulative_scene_cap=2048,
                user_authority='2026-12-01 same-start bristle front-edge waypoint pilot')
    write(r/'TRAINING_PLAN.json',plan)
    sch=read(r/'RECOVERY_SCENE_PRECHARGES.json')
    sch['jobs'][r.name].update(recovery_segment_cap=2048,supplemental_precharged=2048,cumulative_cap=2048)
    write(r/'RECOVERY_SCENE_PRECHARGES.json',sch)
    write(r/'BUDGET.json',dict(job=r.name,reserved=[],completed={},execution={},eval_reserved=[],eval_completed={},eval_execution={}))
    edit(r/'train.py',"approach_3d=PLAN['rear_approach_3d'])","approach_3d=PLAN['rear_approach_3d'], edge_waypoint=PLAN['edge_waypoint'])")
    edit(r/'near_highwater_training_integration.py',"plan['parent_iteration']==753 and plan['end_iteration']==1974",f"plan['parent_iteration']=={first} and plan['end_iteration']=={end}")
    edit(r/'near_highwater_training_integration.py',"plan['arm_training_cap']==10002432",f"plan['arm_training_cap']=={steps}")
    edit(r/'recovery_runtime.py',"assert saved['long_PPO_checkpoint_phase'] == 'post_evaluation'","assert saved['long_PPO_checkpoint_phase'] == plan['parent_checkpoint_phase']")
    edit(r/'recovery_runtime.py',"    for name, digest in plan['historical_input_sha256'].items():","    from pilot_eval import remember\n    remember(evaluation_env, args, get_infos)\n    for name, digest in plan['historical_input_sha256'].items():")
    edit(r/'recovery_runtime.py',"parent_evaluation_controls=32000","parent_evaluation_controls=0")
    edit(r/'tail_budget_adapter.py',"<= 1974, 'outside","<= plan['end_iteration'], 'outside")
    with (r/'runtime/resume17.py').open('a') as f:
        f.write("\n_native_save=save\ndef save(agent,opt,iteration,global_step,run_name,phase='post_update'):\n    result=_native_save(agent,opt,iteration,global_step,run_name,phase)\n    from pilot_eval import after_save\n    after_save(agent,iteration,run_name)\n    return result\n")
    sup=r/'trial_supervisor.py'
    source=sup.read_text().split("b=read(root/'BUDGET.json')")[0].replace("start=754,end=1974","start=plan['start_iteration'],end=plan['end_iteration']")
    source+="result=read(root/'PILOT_RESULT.json')\nassert result['steps']==plan['arm_training_cap'] and len(result['lanes'])==8\n"
    ast.parse(source);sup.write_text(source)
    env={k:v.replace(str(src),str(r)) for k,v in orig['env'].items() if k!='CUDA_VISIBLE_DEVICES'}
    env.update(BROOM_DR_CANONICAL_JOB=r.name,BROOM_START_ITER=str(first+1))
    checkenv=dict(os.environ);checkenv.update(env,CUDA_VISIBLE_DEVICES='',BROOM_DRY_CONFIG='1')
    run=subprocess.run([orig['command'][0],'-B','-u','train.py'],cwd=r,env=checkenv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
    (r/'pilot_dry.log').write_text(run.stdout)
    assert run.returncode==0 and 'TRAIN13_DRY_CONFIG_OK' in run.stdout,run.stdout[-1800:]
    write(r/'CPU_STAGE.json',dict(passed=True,actual_dry=True,geometry=json.loads(worker.read('geometry.json')),parent_iteration=first))
    write(r/'RELEASE.json',dict(joint_approved=True,start=first+1,end=end))
    files={n for n in orig['transfer_manifest'] if (r/n).is_file()}|{'pilot_eval.py','CPU_STAGE.json','RELEASE.json'}
    row={k:orig[k] for k in ('kind','task','dependencies','priority','priority_tier_requested','measured_peak_mib','validated_rebuilds','evaluation_peak_covered','method')}
    row.update(id=r.name,status='queued',method='front_edge_matched_pilot',workdir=str(r),command=[orig['command'][0],'-B','-u',str(sup)],env=env,
                 log=str(r/'train.log'),supervisor_log=str(r/'supervisor.log'),checkpoint=str(r/'reference/full.pt'),checkpoint_sha256=model['sha256'],
                 resume_checkpoint=str(r/'manual_only.pt'),training_steps=steps,optimizer_steps=16*128,optimizer_step_cap=16*128,evaluation_steps=4000,evaluation_budget=4000,
                 evaluation_episodes=8,max_runtime_seconds=14400,output_ceiling_bytes=plan['output_ceiling_bytes'],exclusive_card=False,require_empty_gpu=False,
                 shared_a800_authorized=True,automatic_retry=False,auto_extend=False,allowed_gpus=[i for i in orig['allowed_gpus'] if i!=orig.get('gpu')],
                 transfer_manifest={n:sha(r/n) for n in files})
    assert d.verified(row) and d.new_budget(row)
    pending.append(row)

with (q/'queue.lock').open('a') as lk,(Path(d.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as alloc:
    fcntl.flock(lk,fcntl.LOCK_EX);fcntl.flock(alloc,fcntl.LOCK_EX)
    jobs=rows();reserv=read(q/'output_reservations.json');prefs=set()
    assert d.zz_gate() and d.storage_ok()
    for row in pending:
        assert all(x['id']!=row['id'] for x in jobs)
        cards=[]
        for line in d.command(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits']).splitlines():
            i,u,t,f,v=map(str.strip,line.split(','));i=int(i)
            if i in row['allowed_gpus'] and d.admission(row,i,u,int(t),int(f),d.active_leases(i,u))[0]:cards.append((i in prefs,int(v),-int(f),i))
        row['preferred_gpu']=min(cards)[-1] if cards else row['allowed_gpus'][0]
        prefs.add(row['preferred_gpu']);jobs.append(row)
        reserv['jobs'][row['id']]=dict(workdir=row['workdir'],ceiling_bytes=row['output_ceiling_bytes'],status='matched_ppo_pilot')
    if pending:
        d.atomic(q/'output_reservations.json',reserv);d.save_queue(jobs)
print(json.dumps(dict(registered=[(j['id'],j['preferred_gpu']) for j in pending],parent=first,end=end,steps=steps)))
