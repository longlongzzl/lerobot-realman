from pathlib import Path
import ast, fcntl, hashlib, json, os, shutil, subprocess, sys, time
base=Path('/myhome/lpy/claude_exp_queue_20261027')
queue=base/'claude_queue'
sys.path.insert(0,str(queue))
import unified_dispatcher as scheduler
def read_rows():
    return [json.loads(line) for line in (queue/'queue.jsonl').read_text().splitlines() if line.strip()]
def job(name):
    return next(row for row in read_rows() if row['id']==name)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def replace_once(source, old, new):
    if source.count(old)!=1: raise ValueError('Cannot identify unique source: '+old[:140])
    return source.replace(old,new)
def write_py(name,source):
    ast.parse(source)
    (root/name).write_text(source,encoding='utf-8')
def copy_files(names):
    for name in names: shutil.copyfile(lift/name,root/name)
def setup(name):
    global root,ident
    root=base/name
    ident='ours_'+name
    present=next((r for r in read_rows() if r['id']==ident),None)
    if present:
        assert Path(present['workdir'])==root
        print(json.dumps(dict(id=ident,status=present['status'],steps=present['model_training_cap'],existing=True)))
        sys.exit(0)
    root.mkdir(exist_ok=True)
    owner=root/'STAGE_OWNER'
    if owner.exists():
        assert owner.read_text()==ident and not (root/'train.log').exists()
    else:
        assert not any(root.iterdir())
        owner.write_text(ident)
    for name in ('tmp','cache','manifest'): (root/name).mkdir(exist_ok=True)
def runtime_copy(src):
    if not (root/'runtime').exists(): shutil.copytree(src/'runtime',root/'runtime',symlinks=True)
    files=[p.relative_to(src) for p in (src/'runtime').rglob('*.py') if p.is_file()]
    assert len(files)>500 and all(sha(src/p)==sha(root/p) for p in files)
def arguments(template,steps,freq,phase):
    command=[v.replace(template['workdir'],str(root)).replace(template['id'],ident) for v in template['command']]
    args={'--ppo.total_timesteps':str(steps),'--ppo.eval-freq':str(freq),'--ppo.exp-name':ident}
    for k,v in args.items():
        idx=[i for i,s in enumerate(command) if s.startswith(k+'=')]
        assert len(idx)==1
        command[idx[0]]=k+'='+v
    env={k:v.replace(template['workdir'],str(root)) for k,v in template['env'].items()}
    env.update(FLEET_PHASE=phase,FLEET_EVAL_FREQ=str(freq),PYTHONDONTWRITEBYTECODE='1')
    return command,env
def cpu_preflight(code):
    rs=subprocess.run([command[0],'-B','-c',code],cwd=str(root),env=dict(list(os.environ.items())+list(env.items())+[('CUDA_VISIBLE_DEVICES',''),('OMP_NUM_THREADS','1')]),stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=120)
    (root/'CPU_PREFLIGHT.json').write_text(json.dumps(dict(rc=rs.returncode,out=rs.stdout[-2500:],stderr=rs.stderr[-2300:]),indent=2))
    if rs.returncode:raise ValueError(rs.stderr[-2500:])
    return rs.stdout.splitlines()[-1]
def register(template,steps,freq,heldout,scratch,note,checks):
    evidence='ours_pick_reflong_full_hold_7009_20261125_r1' if scratch else liftjob['id']
    evidence_job=job(evidence)
    peak=evidence_job.get('observed_peak_mib') or evidence_job['measured_peak_mib']
    roll=128*320
    assert steps%roll==0 and '--ppo.total_timesteps='+str(steps) in command and '--ppo.num_envs=128' in command
    iters=steps//roll
    eval_n=((iters-1)//freq+1+heldout)*32*320
    keys=('host','owner','method','seed','priority','priority_tier_requested','reference_only','validated_rebuilds','evaluation_peak_covered','parallel_envs','num_steps','num_minibatches','guard_retry','automatic_retry')
    pinned={str(p.relative_to(root)):sha(p) for p in list(root.iterdir())+list((root/'runtime').rglob('*.py')) if p.is_file()}
    row={k:template[k] for k in keys}
    row.update(id=ident,status='queued',task=note,task_version=root.name,dependencies=[],allowed_gpus=[0,1],preferred_gpu=0 if scratch else 1,
        require_empty_gpu=True,command=command,env=env,workdir=str(root),log=str(root/'train.log'),supervisor_log=str(root/'supervisor.log'),transfer_manifest=pinned,
        resume_checkpoint=str(root/'unused.pt'),released_at=time.time(),measured_peak_mib=peak,reference_peak_evidence=evidence,
        no_resume_from_foreign_checkpoint=scratch,continuous_single_task=True,original_budget_steps=steps,model_training_cap=steps,segment_training_steps=steps,model_total_iterations=iters,
        short_total_evaluation_lane_controls=eval_n,output_ceiling_bytes=3*1024**3,max_runtime_seconds=72*3600 if scratch else 12*3600,current_training_peak_pending=True)
    assert scheduler.verified(row) and scheduler.new_budget(row)
    with (queue/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        records=read_rows()
        assert not any(r['id']==ident for r in records)
        scheduler.save_queue(records+[row])
    print(json.dumps(dict(id=ident,status='queued',workdir=str(root),segment_steps=steps,training_iterations=iters,eval_controls=eval_n,command=command,checks=checks,recipe=json.loads((root/'LONG_PLAN.json').read_text())),ensure_ascii=True))
liftjob=job('ours_pick_home_liftshare_7009_20261201_r1')
lift=Path(liftjob['workdir'])
native=job('ours_pick_episode_home_step_progress_7009_20261130_r1')
native_root=Path(native['workdir'])
common_files=['task.py','train.py','grasp_only.py','parent_v35.py','env_config.json','benchmark_trace.py','reflong_retry_tracker.py','reflong_grasp_reward.py','pick_carry_home_reward.py','dense_episode_home.py','home_budget_reward.py']
assert sha(lift/'task.py')=='392ea479b3f94cfbbf65c16a270e5d144bd7243a786ee6171485e3f26ab6b0f6'
assert sha(lift/'home_budget_reward.py')=='e61930108788b411005ee5f34f05ca6678adb342da488da032d4920fa8fa4841'

CHECK="import torch\nfrom types import SimpleNamespace as NS\nfrom task import PickCubeFleet8 as Task\nfrom pick_carry_home_reward import CarryHomeTracker\nfrom reflong_grasp_reward import grasp_reward\nn=8\nq=torch.zeros((n,7)); q[:,0]=.87\nrobot=NS(get_qpos=lambda:q,get_qvel=lambda:torch.zeros_like(q))\ncenters=torch.zeros((n,3));centers[:,2]=.072;centers[6,2]=.022\nrot=torch.zeros((n,4)); rot[:,0]=1;rot[6]=torch.tensor([.9238795,.3826834,0.,0.])\npose=NS(p=centers,q=rot)\nforce=torch.zeros((n,3));force[4,2]=.06\nt=NS(_home_tracker=CarryHomeTracker(n,'cpu'),_q_home=torch.zeros_like(q),_pending_home=torch.ones(n,dtype=torch.bool),cube_a=NS(pose=pose),cube_half_sizes=torch.full((n,),.02),scene=NS(get_pairwise_contact_forces=lambda cube,table:force),table_scene=NS(table=1),agent=NS(robot=robot,tcp=NS(pose=NS(p=centers))),_ensure_episode_home=lambda:None)\nt.compute_dense_reward=lambda obs,action,info:Task.compute_dense_reward(t,obs,action,info)\ndef observe(tick):\n    pair=torch.tensor([1,1,1,1,1,0,1,0],dtype=torch.bool)\n    t._elapsed_steps=torch.full((n,),tick)\n    info=dict(grasp_bilateral_contact=pair,grasp_hold_steps=pair.long()*14,touching_table=torch.zeros(n,dtype=torch.bool),grasp_lift_hold_steps=pair.long()*14,grasp_ever=torch.tensor([1,1,1,1,1,1,1,0],dtype=torch.bool),grasp_event=torch.zeros(n,dtype=torch.bool),lift_event=torch.zeros(n,dtype=torch.bool))\n    Task._evaluate_episode_home(t,info)\n    v=Task.compute_normalized_dense_reward(t,None,None,info)\n    assert torch.isfinite(v).all()\n    return info,v\nobserve(0)\nassert torch.allclose(t._q_home[:,0],torch.full((n,),.87))\nq[:,0]+=torch.tensor([2.68,1.68,.68,.10,1.68,1.68,1.68,1.68])\n# Start count at first motion rather than retaining the synthetic reset hold.\nt._home_tracker.reset(slice(None))\ni,v=observe(1)\nassert v[0]<v[1]<v[2]<v[3] and not i['home_current'].any()\nassert i['home_airborne'].tolist()==[True,True,True,True,False,False,False,False]\nassert (i['home_reward'][4:]==0).all()\nassert abs(float(i['home_proximity_raw'][0])-6*(3-2.68)/2.8)<1e-4\nassert torch.allclose(i['home_dense_raw'][:4],6*torch.exp(-i['home_error_l2'][:4]))\nraw=grasp_reward(i,torch.zeros(n),centers[:,2]-t.cube_half_sizes)\nassert torch.allclose(v,(raw+i['holding_delta_raw']+i['home_reward'])/6)\nassert v[7]==raw[7]/6 and v[1]>v[4] and v[1]>v[5]\nfor k in range(2,11): i,v=observe(k)\nassert i['home_current'].tolist()==[False,False,False,True,False,False,False,False]\nassert abs(float(i['home_reward'][3]-i['home_proximity_raw'][3]-i['home_dense_raw'][3])-9)<.0001\ni,_=observe(11)\nassert abs(float(i['home_reward'][3]-i['home_proximity_raw'][3]-i['home_dense_raw'][3])-1)<.0001\nforce[3,2]=1.\ni,_=observe(12)\nassert i['home_reward'][3]==0 and not i['home_current'][3]\nforce[3,2]=0.\nfor k in range(13,23): i,_=observe(k)\nassert i['home_current'][3] and abs(float(i['home_reward'][3]-i['home_proximity_raw'][3]-i['home_dense_raw'][3])-1)<.0001\nassert not torch.cuda.is_initialized()\nprint('PASS production reward: reset q_home, far/middle/near ordering, capture, support, rotated clearance, loss, reacquisition, ten-step strict, one-shot, division by six')"
setup('pick_liftshare_physical_home_scratch_7009_20261201_r1')
copy_files(common_files)
runtime_copy(native_root)
for n in ('benchmark_trace.py','grasp_only.py','parent_v35.py','env_config.json','reflong_retry_tracker.py','reflong_grasp_reward.py'):
    assert sha(root/n)==sha(native_root/n)
wrapper=(root/'train.py').read_text()
old=wrapper[wrapper.index('parent_args ='):wrapper.index('from mani_skill.vector.wrappers')]
source_guard=(native_root/'train.py').read_text()
guard=source_guard[source_guard.index("assert not any('checkpoint'"):source_guard.index('from mani_skill.vector.wrappers')]
wrapper=replace_once(wrapper,old,guard)
wrapper=replace_once(wrapper,"assert PHASE == 'finetune_dense_home'","assert PHASE == 'formal_scratch'")
wrapper=replace_once(wrapper,"'home_dense_raw': info['home_dense_raw'],","'home_dense_raw': info['home_dense_raw'],\n                'physical_carry_fraction': info['home_airborne'].float(),\n                'physical_proximity_raw': info['home_proximity_raw'],")
write_py('train.py',wrapper)
helper=(root/'home_budget_reward.py').read_text()
helper=replace_once(helper,'    if alpha == 0.0:\n        return torch.zeros_like(nominal_height), bottom\n','')
helper=replace_once(helper,'    return torch.where(info["grasp_ever"], delta, 0.0), bottom','    airborne = current_air & (bottom > .001)\n    return torch.where(info["grasp_ever"], delta, 0.0), bottom, airborne, air_credit')
write_py('home_budget_reward.py',helper)
task=(root/'task.py').read_text()
task=replace_once(task,'        carry_reward = dense_held_home(stable, height, error_l2)','''        info.update(home_error_l2=error_l2, home_stable_grasp=stable)
        delta, bottom, airborne, air_credit = holding_adjustment(self, info, height, alpha=0.5)
        proximity = torch.where(airborne, 6. * air_credit, 0.)
        carry_reward = dense_held_home(airborne, bottom, error_l2)
        info.update(holding_delta_raw=delta, physical_cube_bottom=bottom,
                    home_airborne=airborne, home_proximity_raw=proximity)''')
task=replace_once(task,'settled = (stable & (height > .04)','settled = (airborne & (bottom > .04)')
task=replace_once(task,'reward = carry_reward + current.float()', 'reward = carry_reward + proximity + current.float()')
task=replace_once(task,"            delta, bottom = holding_adjustment(self, info, height, alpha=0.5)\n            info['holding_delta_raw'] = delta\n            info['physical_cube_bottom'] = bottom\n            return raw + delta", "            return raw + info['holding_delta_raw']")
write_py('task.py',task)
steps=(3072+245)*40960
command,env=arguments(native,steps,50,'formal_scratch')
assert not any('checkpoint' in a.lower() for a in command) and not list(root.rglob('*.pt'))
assert '--ppo.learning-rate=0.0001' in command and sha(root/'runtime/lerobot_sim2real/rl/ppo_rgb.py')=='1b69574f4733190a4c577cebe7157632d67393b40adfdfbc5f6e04ae8a72ccb9'
plan=dict(initial_weights=None,seed=1,grasp_training_reference=125829120,first_verified_regrasp_and_lift_step=83968000,extra_steps=245*40960,total_steps=steps,single_task=True,
        early='original grasp and liftshare alpha=0.5',carry='current bilateral 3+ controls, gripper clear, actual box bottom >1mm and cube table support force <0.05N; no episode switching bonus',distance='measured seven joints vs each original reset, Euclidean rad',home_raw='6exp(-d) plus 6 * clamp(bottom/.04,0,1) * clamp((3-d)/2.8,0,1) while physically carrying; +1 strict and +8 once, all /6',strict='physical bottom>4cm, stable, d<0.20 and max abs qvel<0.20 for ten controls',lr='0.0001 to 40.96M, linear to 0.00002 by 90.112M, then constant',reward_hash=sha(root/'task.py'),ppo_hash=sha(root/'runtime/lerobot_sim2real/rl/ppo_rgb.py'))
(root/'LONG_PLAN.json').write_text(json.dumps(plan,indent=2))
checks=cpu_preflight(CHECK)
register(native,steps,50,16,True,'PickCube single-task scratch liftshare and physically held HOME',checks)