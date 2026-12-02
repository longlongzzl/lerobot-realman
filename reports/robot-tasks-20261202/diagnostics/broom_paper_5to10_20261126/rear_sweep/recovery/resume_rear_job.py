"""Continue an interrupted rear-reward comparison from its last verified PPO update."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

BASE=Path('/data4/py')
GROUP=BASE/'broom_size_profile_5to10_20261126'
QUEUE=BASE/'claude_queue'
HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(path,old,new):
    text=path.read_text()
    assert text.count(old)==1,(path,old)
    text=text.replace(old,new)
    compile(text,str(path),'exec')
    path.write_text(text)


def queue():
    return list(map(json.loads,(QUEUE/'queue.jsonl').read_text().splitlines()))


def recover(arm):
    assert arm in ('control','stage')
    src=GROUP/f'broom_rear_{arm}_510_20261129_r1'
    arch=next(j for j in queue() if j['id']==src.name)
    assert arch['status']=='failed' and read(src/'TRAINING_GUARD.json')['child_exit_code']==1
    with (src/'train.log').open('rb') as f:
        f.seek(max(0,(src/'train.log').stat().st_size-10000)); crash=f.read().decode(errors='replace').strip()
    assert 'assert torch.allclose(rebuilt[fresh], old[fresh]' in crash and crash.splitlines()[-1].startswith('AssertionError:')
    original_budget=read(src/'BUDGET.json')
    completed=original_budget['completed']
    last=max(map(int,completed))
    assert set(map(int,completed))==set(range(754,last+1)) and last<1974
    ref=read(src/f'runtime/runs/broom_s2_paper_dr_ft_1023/resume_{last}.json')
    assert ref['completed_iteration']==last and digest(Path(ref['path']))==ref['sha256'] and digest(Path(ref['model']))==ref['model_sha256']
    r=GROUP/(src.name+f'_from_{last}')
    if any(j['id']==r.name for j in queue()):
        return dict(root=str(r),queued=True,parent=last,idempotent=True)
    r.mkdir(exist_ok=True)
    assert not (r/'NATIVE_START.json').exists()
    plan=read(src/'TRAINING_PLAN.json')
    assert plan['parent_iteration']==753 and plan['arm_training_cap']==10002432
    files=set(arch['transfer_manifest'])
    for name in sorted(files):
        p=src/name
        q=r/name
        q.parent.mkdir(parents=True,exist_ok=True)
        if name in ('reference/model.pt','reference/full.pt'):
            full=Path(ref['model'] if name.endswith('model.pt') else ref['path'])
            if not q.exists():os.link(full,q)
            assert os.path.samefile(q,full)
        elif p.is_file() and p.suffix in ('.py','.pt','.obj'):
            assert digest(p)==arch['transfer_manifest'][name],name
            if p.suffix=='.pt':
                if not q.exists():os.link(p,q)
            else:shutil.copyfile(p,q)
        elif p.suffix=='.json' and p.parent==src:
            q.write_text(p.read_text().replace(src.name,r.name))
        else:
            shutil.copyfile(p,q)
    for d in ('tmp','checks','learner','cache','native_readbacks'):(r/d).mkdir(exist_ok=True)
    for name in ('verify_height_ledger.py','brush_height_reward.py'):
        shutil.copyfile(HERE/name,r/name)
        files.add(name)
    # Nine platform training builds, one initial eval build, eight final eval builds.
    builds=[i for i in range(last+2,1975) if (i-240)%16==0]
    offset=sum((i-240)%16==0 for i in range(755,last+2))
    cap=128*(9+len(builds))+8*9
    prior_scene=read(src/'SCENE_BUDGET.json')
    remain=(1974-last)*8192
    plan.update(new_canonical_job=r.name,group_root=str(r),source_iteration=last,parent_iteration=last,
                parent_training_steps=last*8192,start_iteration=last+1,end_iteration=1974,
                parent_full_sha256=ref['sha256'],parent_model_sha256=ref['model_sha256'],
                parent_checkpoint_phase='post_update',prior_committed_controls=(last-753)*8192,
                prior_committed_updates=sum(completed.values()),recovery_segment_training_controls=remain,
                recovery_segment_policy_controls=remain,recovery_segment_main_update_cap=(1974-last)*128,
                prior_scene_precharge=prior_scene['precharged'],prior_cumulative_scene_issued=prior_scene['issued'],
                prior_cumulative_scene_completed=prior_scene['completed'],scene_instances_precharged=cap,
                recovery_supplemental_scene_precharge=cap,cumulative_scene_cap=prior_scene['precharged']+cap,
                schedule_reconfigure_iterations=builds,train_build_offset=offset,
                old_unresolved_iteration=last+1 if str(last+1) in original_budget['execution'] else None,
                resume_predecessor=str(src),new_phase_training_cap_semantics=f'resume through 1974 from {last}')
    write(r/'TRAINING_PLAN.json',plan)
    charge=dict(arm=plan['arm'],old_precharged=prior_scene['precharged'],old_issued=prior_scene['issued'],supplemental_precharged=cap,
                recovery_segment_cap=cap,cumulative_cap=plan['cumulative_scene_cap'],refund=0,automatic_retry=False)
    write(r/'RECOVERY_SCENE_PRECHARGES.json',dict(jobs={r.name:charge}))
    replace(r/'recovery_runtime.py',"saved['long_PPO_checkpoint_phase'] == 'post_evaluation'","saved['long_PPO_checkpoint_phase'] == plan['parent_checkpoint_phase']")
    replace(r/'recovery_runtime.py','parent_evaluation_controls=32000','parent_evaluation_controls=0')
    replace(r/'near_highwater_training_integration.py',"plan['parent_iteration']==753",f"plan['parent_iteration']=={last}")
    replace(r/'env.py',"        self._paper_build_index = -1\n        self._paper_light_index = 0",
            "        offset = "+str(offset)+" if kwargs.get('num_envs') == 128 else 0\n        self._paper_build_index = offset-1\n        self._paper_light_index = offset*128")
    sup=r/'trial_supervisor.py'
    replace(sup,'start=754,end=1974',"start=plan['start_iteration'],end=1974")
    replace(sup,'set(range(754,1975))',"set(range(plan['start_iteration'],1975))")
    replace(sup,'new_policy_controls=10002432,optimizer_updates=sum(b[\'completed\'].values())',
            "new_policy_controls=plan['prior_committed_controls']+8192*len(b['completed']),optimizer_updates=plan['prior_committed_updates']+sum(b['completed'].values())")
    env={k:v.replace(src.name,r.name) for k,v in arch['env'].items() if k!='CUDA_VISIBLE_DEVICES'}
    write(r/'NATIVE_2222_ENV.json',env)
    write(r/'BUDGET.json',dict(job=r.name,reserved=[],execution={},completed={},eval_reserved=[],eval_execution={},eval_completed={}))
    py=arch['command'][0]
    cpu={**os.environ,**env,'CUDA_VISIBLE_DEVICES':'','BROOM_DRY_CONFIG':'1','OMP_NUM_THREADS':'1'}
    proof={}
    for name,args in [('reproduce',['verify_height_ledger.py',str(src)]),('config',['train.py'])]:
        p=subprocess.run([py,'-B','-u',*args],cwd=r,env=cpu,text=True,capture_output=True,timeout=120)
        (r/(name+'_cpu.log')).write_text(p.stdout+p.stderr)
        if p.returncode:raise RuntimeError((p.stdout+p.stderr)[-3000:])
        if name=='reproduce':proof= json.loads(p.stdout.strip().splitlines()[-1])
        else:assert 'TRAIN13_DRY_CONFIG_OK' in p.stdout
    assert proof.get('fixed_passed')
    proof.update(root=str(r),parent=last,passed=True,actual_dry=True,full_sha256=ref['sha256'],
                 roi_adam_states=ref['roi_adam_states'],main_adam_states=ref['adam_states'],
                 train_build_offset=offset,remaining_policy_controls=remain,uncommitted_round=plan['old_unresolved_iteration'])
    write(r/'CPU_STAGE.json',proof)
    write(r/'RELEASE.json',dict(joint_approved=True,scope='finish the remaining approved comparison from its committed checkpoint',start=last+1,end=1974))
    keys=['dependencies','peak_mib','measured_peak_mib','validated_rebuilds','evaluation_peak_covered','measurement_provenance','priority','priority_tier_requested','ops14c_peak_budget','guard_retry','automatic_retry','max_runtime_seconds','evaluation_steps','task','method']
    j={k:arch[k] for k in keys}
    j.update(id=r.name,status='queued',workdir=str(r),exclusive_card=True,command=[py,'-B','-u',str(sup)],env=env,log=str(r/'train.log'),
             supervisor_log=str(r/'supervisor.log'),checkpoint=str(r/'reference/full.pt'),resume_checkpoint=str(r/'manual_resume_only.pt'),
             checkpoint_sha256=ref['sha256'],training_steps=remain,optimizer_steps=(1974-last)*128,
             budget=dict(new_policy_controls=remain,new_eval_controls=32000,scene_cap=cap),transfer_manifest={f:digest(r/f) for f in sorted(files)})
    sys.path.insert(0,str(QUEUE))
    import ops14c_dispatcher as dispatch
    with (QUEUE/'queue.lock').open('a') as lock,(BASE/'claude_gpu_leases/.unified_queue_allocation.lock').open('a') as alloc:
        fcntl.flock(lock,fcntl.LOCK_EX);fcntl.flock(alloc,fcntl.LOCK_EX)
        current=queue()
        assert not any(row['id']==r.name for row in current)
        valid=[]
        for line in dispatch.command(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free','--format=csv,noheader,nounits']).splitlines():
            idx,uuid,total,free=[x.strip() for x in line.split(',')]
            idx=int(idx)
            if uuid in json.loads(env['BROOM_DR_ALLOWED_GPU_UUIDS']) and dispatch.admission(j,idx,uuid,int(total),int(free),dispatch.active_leases(idx,uuid))[0]:
                valid.append(idx)
        j['preferred_gpu']=arch['gpu'] if arch['gpu'] in valid or not valid else valid[0]
        assert dispatch.verified(j)
        dispatch.save_queue(current+[j])
    return dict(**proof,queued=True,preferred=j['preferred_gpu'],free=valid)

if __name__=='__main__':
    print(json.dumps(recover(sys.argv[1])))
